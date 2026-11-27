"""
FastAPI v1 REST API Endpoints for AgriPredict AI.
"""

from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from advisory.rules.rule_engine import FarmAdvisoryInput
from backend.app.core.security import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from backend.app.db.session import get_db
from backend.app.models.entities import (
    ActualHarvest,
    Advisory,
    Crop,
    Farm,
    Location,
    Prediction,
    SoilRecord,
    User,
    WeatherRecord,
)
from backend.app.repositories.agri_repository import (
    get_active_model_version,
    get_crop_by_name,
    get_or_create_location,
    get_season_by_name,
    get_user_farm_or_none,
    get_user_prediction_or_none,
    list_user_advisories,
    list_user_farms,
    list_user_predictions,
)
from backend.app.schemas.api_schemas import (
    AdvisoryGenerateRequest,
    AssistantChatRequest,
    CropRecommendationRequest,
    CropResponse,
    FarmCreateRequest,
    FarmResponse,
    FarmUpdateRequest,
    HarvestCreateRequest,
    LocationResponse,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
    YieldPredictionRequest,
)
from backend.app.services.ml_service import (
    get_advisory_service,
    get_crop_recommender,
    get_weather_service,
    get_yield_predictor,
)
from backend.app.services.report_service import generate_prediction_pdf_bytes
from ml.explainability.shap_explainer import explain_prediction


router = APIRouter(prefix="/api/v1")


# =========================================================================
# Authentication
# =========================================================================
@router.post("/auth/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register_user(payload: UserRegisterRequest, db: Session = Depends(get_db)):
    existing = db.scalar(select(User).where(User.email == payload.email.lower()))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = User(
        full_name=payload.full_name.strip(),
        email=payload.email.lower(),
        hashed_password=hash_password(payload.password),
        preferred_language=payload.preferred_language,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(subject=str(user.id))
    return TokenResponse(access_token=token, user=UserResponse.model_validate(user))


@router.post("/auth/login", response_model=TokenResponse)
def login_user(payload: UserLoginRequest, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == payload.email.lower()))
    if user is None or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    token = create_access_token(subject=str(user.id))
    return TokenResponse(access_token=token, user=UserResponse.model_validate(user))


@router.get("/auth/me", response_model=UserResponse)
def read_current_user(current_user: User = Depends(get_current_user)):
    return current_user


# =========================================================================
# Farms & Reference Lookups
# =========================================================================
@router.post("/farms", response_model=FarmResponse, status_code=status.HTTP_201_CREATED)
def create_farm(
    payload: FarmCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    location = get_or_create_location(db, payload.state, payload.district)
    farm = Farm(
        user_id=current_user.id,
        location_id=location.id,
        name=payload.name.strip(),
        area_hectares=payload.area_hectares,
        irrigation_type=payload.irrigation_type,
        soil_type=payload.soil_type,
    )
    db.add(farm)
    db.flush()

    if any(
        x is not None
        for x in [payload.soil_n_status, payload.soil_p_status, payload.soil_k_status, payload.soil_ph]
    ):
        db.add(
            SoilRecord(
                farm_id=farm.id,
                n_status=payload.soil_n_status,
                p_status=payload.soil_p_status,
                k_status=payload.soil_k_status,
                ph=payload.soil_ph,
                lab_verified=payload.lab_verified,
            )
        )

    db.commit()
    db.refresh(farm)
    return get_user_farm_or_none(db, farm.id, current_user.id)


@router.get("/farms", response_model=List[FarmResponse])
def get_farms(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return list_user_farms(db, current_user.id)


@router.get("/farms/{farm_id}", response_model=FarmResponse)
def get_farm(
    farm_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    farm = get_user_farm_or_none(db, farm_id, current_user.id)
    if farm is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Farm not found.")
    return farm


@router.put("/farms/{farm_id}", response_model=FarmResponse)
def update_farm(
    farm_id: uuid.UUID,
    payload: FarmUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    farm = get_user_farm_or_none(db, farm_id, current_user.id)
    if farm is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Farm not found.")

    if payload.name is not None:
        farm.name = payload.name.strip()
    if payload.area_hectares is not None:
        farm.area_hectares = payload.area_hectares
    if payload.irrigation_type is not None:
        farm.irrigation_type = payload.irrigation_type
    if payload.soil_type is not None:
        farm.soil_type = payload.soil_type

    db.commit()
    return get_user_farm_or_none(db, farm.id, current_user.id)


@router.get("/crops", response_model=List[CropResponse])
def list_crops(db: Session = Depends(get_db)):
    return list(db.scalars(select(Crop).order_by(Crop.name)).all())


@router.get("/locations", response_model=List[LocationResponse])
def list_locations(
    state: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    stmt = select(Location).order_by(Location.state, Location.district)
    if state:
        stmt = stmt.where(Location.state.ilike(state.strip()))
    return list(db.scalars(stmt).all())


# =========================================================================
# Yield Prediction & History (Engine A + SHAP)
# =========================================================================
@router.post("/predictions/yield")
def predict_yield(
    payload: YieldPredictionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if payload.farm_id is not None:
        farm = get_user_farm_or_none(db, payload.farm_id, current_user.id)
        if farm is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Farm not found.")

    predictor = get_yield_predictor()
    try:
        y_res = predictor.predict(
            state=payload.state,
            district=payload.district,
            crop=payload.crop,
            season=payload.season,
            area_hectares=payload.area_hectares,
            prediction_year=payload.prediction_year,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))

    shap_res = explain_prediction(
        {
            "state": payload.state,
            "district": payload.district,
            "crop": payload.crop,
            "season": payload.season,
            "area_hectares": payload.area_hectares,
            "prediction_year": payload.prediction_year,
        }
    )

    crop_row = get_crop_by_name(db, y_res.crop)
    season_row = get_season_by_name(db, y_res.season)
    mv_row = get_active_model_version(db, "yield_regression")

    pred_record = Prediction(
        user_id=current_user.id,
        farm_id=payload.farm_id,
        crop_id=crop_row.id if crop_row else None,
        season_id=season_row.id if season_row else None,
        model_version_id=mv_row.id if mv_row else None,
        prediction_type="yield",
        input_payload=payload.model_dump(mode="json"),
        predicted_yield_t_ha=y_res.predicted_yield_t_ha,
        estimated_production_tonnes=y_res.estimated_production_tonnes,
        shap_explanation_json=shap_res,
        uncertainty_json={
            "mae_t_ha": y_res.uncertainty_mae_t_ha,
            "rmse_t_ha": y_res.uncertainty_rmse_t_ha,
            "interval_t_ha": y_res.prediction_interval_t_ha,
        },
        model_version_tag=y_res.model_version,
    )
    db.add(pred_record)
    db.commit()
    db.refresh(pred_record)

    return {
        "prediction_id": str(pred_record.id),
        "created_at": pred_record.created_at.isoformat(),
        "yield_prediction": asdict(y_res),
        "shap_explanation": shap_res,
    }


@router.get("/predictions/history")
def get_prediction_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = list_user_predictions(db, current_user.id)
    return [
        {
            "id": str(p.id),
            "farm_id": str(p.farm_id) if p.farm_id else None,
            "prediction_type": p.prediction_type,
            "input_payload": p.input_payload,
            "predicted_yield_t_ha": p.predicted_yield_t_ha,
            "estimated_production_tonnes": p.estimated_production_tonnes,
            "model_version_tag": p.model_version_tag,
            "created_at": p.created_at.isoformat(),
        }
        for p in rows
    ]


@router.get("/predictions/{prediction_id}")
def get_prediction_detail(
    prediction_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    pred = get_user_prediction_or_none(db, prediction_id, current_user.id)
    if pred is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prediction not found.")
    return {
        "id": str(pred.id),
        "farm_id": str(pred.farm_id) if pred.farm_id else None,
        "prediction_type": pred.prediction_type,
        "input_payload": pred.input_payload,
        "predicted_yield_t_ha": pred.predicted_yield_t_ha,
        "estimated_production_tonnes": pred.estimated_production_tonnes,
        "shap_explanation": pred.shap_explanation_json,
        "crop_recommendation": pred.crop_recommendation_json,
        "uncertainty": pred.uncertainty_json,
        "model_version_tag": pred.model_version_tag,
        "created_at": pred.created_at.isoformat(),
    }


# =========================================================================
# Crop Recommendation (Engine B)
# =========================================================================
@router.post("/recommendations/crop")
def recommend_crop(
    payload: CropRecommendationRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if payload.farm_id is not None:
        if get_user_farm_or_none(db, payload.farm_id, current_user.id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Farm not found.")

    recommender = get_crop_recommender()
    try:
        rec = recommender.recommend(
            n=payload.n,
            p=payload.p,
            k=payload.k,
            temperature=payload.temperature,
            humidity=payload.humidity,
            ph=payload.ph,
            rainfall=payload.rainfall,
            state=payload.state,
            season=payload.season,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))

    rec_dict = {
        "top_3_crops": [asdict(s) for s in rec.top_3_crops],
        "confidence_status": rec.confidence_status,
        "uncertainty_warnings": rec.uncertainty_warnings,
        "out_of_range_features": rec.out_of_range_features,
        "location_season_disclaimer": rec.location_season_disclaimer,
        "limitations": rec.limitations,
        "model_version": rec.model_version,
    }

    mv_row = get_active_model_version(db, "crop_recommendation")
    pred_record = Prediction(
        user_id=current_user.id,
        farm_id=payload.farm_id,
        model_version_id=mv_row.id if mv_row else None,
        prediction_type="crop_recommendation",
        input_payload=payload.model_dump(mode="json"),
        crop_recommendation_json=rec_dict,
        model_version_tag=rec.model_version,
    )
    db.add(pred_record)
    db.commit()
    db.refresh(pred_record)

    return {"prediction_id": str(pred_record.id), **rec_dict}


# =========================================================================
# Hybrid Farm Advisory & AI Assistant
# =========================================================================
@router.post("/advisories/generate")
def generate_advisory_endpoint(
    payload: AdvisoryGenerateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if payload.farm_id is not None:
        if get_user_farm_or_none(db, payload.farm_id, current_user.id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Farm not found.")

    adv_service = get_advisory_service()
    weather_svc = get_weather_service()

    farm_inp = FarmAdvisoryInput(
        state=payload.state,
        district=payload.district,
        crop=payload.crop,
        season=payload.season,
        area_hectares=payload.area_hectares,
        growth_stage=payload.growth_stage,
        soil_n_status=payload.soil_n_status,
        soil_p_status=payload.soil_p_status,
        soil_k_status=payload.soil_k_status,
        soil_ph=payload.soil_ph,
        soil_ec_ds_m=payload.soil_ec_ds_m,
        soil_test_verified=payload.soil_test_verified,
        temp_max_c=payload.temp_max_c,
        temp_min_c=payload.temp_min_c,
        rainfall_mm_24h=payload.rainfall_mm_24h,
        rainfall_mm_7d=payload.rainfall_mm_7d,
        humidity_pct=payload.humidity_pct,
        weather_source_type=payload.weather_source_type,
    )

    result = adv_service.generate_advisory(
        farm_input=farm_inp,
        farmer_profile={"name": current_user.full_name, "language": current_user.preferred_language},
        include_yield_prediction=payload.include_yield_prediction,
    )

    weather_alerts: List[Dict[str, Any]] = []
    if payload.temp_max_c is not None:
        obs = weather_svc.build_manual_observation(
            location_label=f"{payload.district}, {payload.state}",
            temp_c=payload.temp_max_c,
            temp_min_c=payload.temp_min_c,
            temp_max_c=payload.temp_max_c,
            humidity_pct=payload.humidity_pct if payload.humidity_pct is not None else 60.0,
            rainfall_mm_24h=payload.rainfall_mm_24h if payload.rainfall_mm_24h is not None else 0.0,
            rainfall_mm_7d_est=payload.rainfall_mm_7d,
        )
        weather_alerts = [asdict(a) for a in weather_svc.evaluate_weather_risks(obs, payload.crop)]

    adv_record = Advisory(
        user_id=current_user.id,
        farm_id=payload.farm_id,
        prediction_id=payload.prediction_id,
        crop_name=payload.crop.strip().title(),
        season_name=payload.season.strip().title(),
        advisory_json=result["advisory"],
        rules_triggered_json=result["rules_triggered"],
        rag_citations_json=result["rag_citations"],
        weather_alerts_json=weather_alerts,
    )
    db.add(adv_record)
    db.commit()
    db.refresh(adv_record)

    return {
        "advisory_id": str(adv_record.id),
        "created_at": adv_record.created_at.isoformat(),
        "weather_alerts": weather_alerts,
        **result,
    }


@router.get("/advisories/history")
def get_advisory_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = list_user_advisories(db, current_user.id)
    return [
        {
            "id": str(a.id),
            "farm_id": str(a.farm_id) if a.farm_id else None,
            "crop_name": a.crop_name,
            "season_name": a.season_name,
            "advisory": a.advisory_json,
            "rag_citations": a.rag_citations_json,
            "weather_alerts": a.weather_alerts_json,
            "created_at": a.created_at.isoformat(),
        }
        for a in rows
    ]


@router.post("/assistant/chat")
def assistant_chat(
    payload: AssistantChatRequest,
    current_user: User = Depends(get_current_user),
):
    adv_service = get_advisory_service()
    return adv_service.answer_farmer_question(
        question=payload.question,
        crop=payload.crop,
        season=payload.season,
        top_k=payload.top_k,
    )


# =========================================================================
# Weather, Actual Harvest, and PDF Report
# =========================================================================
@router.get("/weather/{district_id}")
def get_weather_for_district(
    district_id: str,
    crop: Optional[str] = Query(default="Wheat"),
    temp_c: Optional[float] = Query(default=None),
    humidity_pct: Optional[float] = Query(default=None),
    rainfall_mm_24h: Optional[float] = Query(default=0.0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Fetch weather for a district (accepts Location UUID or district name).
    Falls back cleanly to manual parameters or unavailable status when API key is missing.
    """
    loc: Optional[Location] = None
    try:
        loc_uuid = uuid.UUID(district_id)
        loc = db.get(Location, loc_uuid)
    except ValueError:
        loc = db.scalar(select(Location).where(Location.district.ilike(district_id.strip())))

    district_name = loc.district if loc else district_id.strip().title()
    state_name = loc.state if loc else None

    weather_svc = get_weather_service()
    manual_fb = (
        {
            "temp_c": temp_c,
            "humidity_pct": humidity_pct if humidity_pct is not None else 60.0,
            "rainfall_mm_24h": rainfall_mm_24h if rainfall_mm_24h is not None else 0.0,
        }
        if temp_c is not None
        else None
    )

    try:
        obs = weather_svc.get_current_weather(
            city_or_district=district_name,
            state=state_name,
            latitude=loc.latitude if loc else None,
            longitude=loc.longitude if loc else None,
            manual_fallback=manual_fb,
        )
    except RuntimeError as exc:
        return {
            "location": district_name,
            "status": "WEATHER_API_UNAVAILABLE",
            "data_nature": "unavailable",
            "message": str(exc),
            "observation": None,
            "forecast": weather_svc.get_forecast(city_or_district=district_name, state=state_name),
            "alerts": [],
        }

    if loc is not None:
        db.add(
            WeatherRecord(
                location_id=loc.id,
                data_nature=obs.data_nature,
                temp_c=obs.temp_c,
                temp_min_c=obs.temp_min_c,
                temp_max_c=obs.temp_max_c,
                humidity_pct=obs.humidity_pct,
                rainfall_mm_24h=obs.rainfall_mm_24h,
                source_provider=obs.source_provider,
            )
        )
        db.commit()

    alerts = [asdict(a) for a in weather_svc.evaluate_weather_risks(obs, crop or "Wheat")]
    forecast = weather_svc.get_forecast(city_or_district=district_name, state=state_name)
    return {
        "location": district_name,
        "status": "OK",
        "data_nature": obs.data_nature,
        "observation": asdict(obs),
        "forecast": forecast,
        "alerts": alerts,
    }


@router.post("/harvests", status_code=status.HTTP_201_CREATED)
def record_actual_harvest(
    payload: HarvestCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    farm = get_user_farm_or_none(db, payload.farm_id, current_user.id)
    if farm is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Farm not found.")

    if payload.prediction_id is not None:
        if get_user_prediction_or_none(db, payload.prediction_id, current_user.id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prediction not found.")

    actual_yield = round(payload.actual_production_tonnes / payload.actual_area_hectares, 4)
    crop_row = get_crop_by_name(db, payload.crop)
    season_row = get_season_by_name(db, payload.season)

    harvest = ActualHarvest(
        user_id=current_user.id,
        farm_id=farm.id,
        prediction_id=payload.prediction_id,
        crop_id=crop_row.id if crop_row else None,
        season_id=season_row.id if season_row else None,
        harvest_year=payload.harvest_year,
        actual_area_hectares=payload.actual_area_hectares,
        actual_production_tonnes=payload.actual_production_tonnes,
        actual_yield_t_ha=actual_yield,
        notes=payload.notes,
    )
    db.add(harvest)
    db.commit()
    db.refresh(harvest)

    return {
        "id": str(harvest.id),
        "farm_id": str(harvest.farm_id),
        "prediction_id": str(harvest.prediction_id) if harvest.prediction_id else None,
        "actual_yield_t_ha": harvest.actual_yield_t_ha,
        "retraining_triggered": False,
        "note": "Actual harvest logged for evaluation only; models are never automatically retrained without validation.",
    }


@router.get("/reports/{prediction_id}")
def download_prediction_report(
    prediction_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    pred = get_user_prediction_or_none(db, prediction_id, current_user.id)
    if pred is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prediction not found.")

    inp = pred.input_payload or {}
    shap_exp = pred.shap_explanation_json or {}
    shap_top3 = shap_exp.get("top_3_contributors", [])
    unc = pred.uncertainty_json or {}

    farm = db.get(Farm, pred.farm_id) if pred.farm_id else None
    soil_rec = None
    weather_rec = None
    if farm is not None:
        soil_rec = db.scalar(
            select(SoilRecord)
            .where(SoilRecord.farm_id == farm.id)
            .order_by(SoilRecord.created_at.desc())
        )
        weather_rec = db.scalar(
            select(WeatherRecord)
            .where(WeatherRecord.location_id == farm.location_id)
            .order_by(WeatherRecord.created_at.desc())
        )

    linked_adv = db.scalar(
        select(Advisory).where(
            Advisory.prediction_id == pred.id,
            Advisory.user_id == current_user.id,
        )
    )
    if linked_adv is None:
        linked_adv = db.scalar(
            select(Advisory)
            .where(Advisory.user_id == current_user.id)
            .order_by(Advisory.created_at.desc())
        )

    latest_rec_pred = db.scalar(
        select(Prediction)
        .where(
            Prediction.user_id == current_user.id,
            Prediction.prediction_type == "crop_recommendation",
        )
        .order_by(Prediction.created_at.desc())
    )

    regional_avg = "N/A"
    national_avg = "N/A"
    limitations: List[str] = []
    try:
        yp = get_yield_predictor()
        y_ctx = yp.predict(
            state=str(inp.get("state", "Punjab")),
            district=str(inp.get("district", "Ludhiana")),
            crop=str(inp.get("crop", "Wheat")),
            season=str(inp.get("season", "Rabi")),
            area_hectares=float(inp.get("area_hectares", 1.0)),
            prediction_year=int(inp.get("prediction_year", 2020)),
        )
        if y_ctx.regional_crop_average_t_ha is not None:
            regional_avg = y_ctx.regional_crop_average_t_ha
        if y_ctx.national_crop_average_t_ha is not None:
            national_avg = y_ctx.national_crop_average_t_ha
        limitations.extend(y_ctx.limitations)
    except Exception:
        pass
    if shap_exp.get("disclaimer"):
        limitations.append(str(shap_exp["disclaimer"]))

    pdf_bytes = generate_prediction_pdf_bytes(
        {
            "prediction_id": str(pred.id),
            "model_version": pred.model_version_tag,
            "prediction_date": pred.created_at.strftime("%Y-%m-%d %H:%M UTC"),
            "farmer_name": current_user.full_name,
            "farm_name": farm.name if farm else "Custom Farm Query",
            "irrigation_type": farm.irrigation_type if farm else "Unspecified",
            "state": inp.get("state", "N/A"),
            "district": inp.get("district", "N/A"),
            "crop": inp.get("crop", "N/A"),
            "season": inp.get("season", "N/A"),
            "area_hectares": inp.get("area_hectares", "N/A"),
            "predicted_yield_t_ha": pred.predicted_yield_t_ha,
            "estimated_production_tonnes": pred.estimated_production_tonnes,
            "prediction_interval_t_ha": unc.get("interval_t_ha"),
            "regional_crop_average_t_ha": regional_avg,
            "national_crop_average_t_ha": national_avg,
            "soil": (
                {
                    "n_status": soil_rec.n_status,
                    "p_status": soil_rec.p_status,
                    "k_status": soil_rec.k_status,
                    "ph": soil_rec.ph,
                    "lab_verified": soil_rec.lab_verified,
                }
                if soil_rec
                else {}
            ),
            "weather": (
                {
                    "data_nature": weather_rec.data_nature,
                    "temp_c": weather_rec.temp_c,
                    "humidity_pct": weather_rec.humidity_pct,
                    "rainfall_mm_24h": weather_rec.rainfall_mm_24h,
                }
                if weather_rec
                else {}
            ),
            "weather_alerts": linked_adv.weather_alerts_json if linked_adv else [],
            "crop_recommendation_top3": (
                (latest_rec_pred.crop_recommendation_json or {}).get("top_3_crops", [])
                if latest_rec_pred
                else []
            ),
            "shap_top_3": shap_top3,
            "advisory": linked_adv.advisory_json if linked_adv else {},
            "rag_citations": linked_adv.rag_citations_json if linked_adv else [],
            "limitations": limitations,
        }
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="agripredict_report_{pred.id}.pdf"'
        },
    )
