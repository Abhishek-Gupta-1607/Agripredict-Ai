"""
Phase 9 Integration Tests for FastAPI Backend, PostgreSQL/SQLAlchemy ORM,
JWT Auth, Authorization Isolation, ML Models, RAG Chat, Weather, Harvest & PDF Report.
"""

from pathlib import Path
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.db.seed import seed_reference_data
from backend.app.db.session import Base, get_db
from backend.app.main import create_app


@pytest.fixture(scope="module")
def client():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        seed_reference_data(db)
    finally:
        db.close()

    app = create_app()

    def override_get_db():
        s = TestingSessionLocal()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()


def test_health_and_reference_lookups(client: TestClient):
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"

    r_crops = client.get("/api/v1/crops")
    assert r_crops.status_code == 200
    assert len(r_crops.json()) == 10

    r_locs = client.get("/api/v1/locations?state=Punjab")
    assert r_locs.status_code == 200
    assert any(loc["district"] == "Ludhiana" for loc in r_locs.json())


def test_full_authenticated_workflow_and_user_isolation(client: TestClient):
    # 1. Unauthorized access blocked
    assert client.get("/api/v1/farms").status_code == 401

    # 2. Register Farmer A & Farmer B
    r_reg_a = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Harpreet Singh",
            "email": "harpreet@example.com",
            "password": "password123",
            "preferred_language": "en",
        },
    )
    assert r_reg_a.status_code == 201
    token_a = r_reg_a.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    # Login works too
    r_login_a = client.post(
        "/api/v1/auth/login",
        json={"email": "harpreet@example.com", "password": "password123"},
    )
    assert r_login_a.status_code == 200

    r_reg_b = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Another Farmer",
            "email": "other@example.com",
            "password": "password123",
        },
    )
    assert r_reg_b.status_code == 201
    headers_b = {"Authorization": f"Bearer {r_reg_b.json()['access_token']}"}

    # 3. Create & Update Farm for Farmer A
    r_farm = client.post(
        "/api/v1/farms",
        headers=headers_a,
        json={
            "name": "Ludhiana Wheat Plot",
            "state": "Punjab",
            "district": "Ludhiana",
            "area_hectares": 4.5,
            "irrigation_type": "tubewell",
            "soil_n_status": "low",
            "soil_ph": 7.4,
        },
    )
    assert r_farm.status_code == 201
    farm_id = r_farm.json()["id"]

    # Farmer B MUST NOT see Farmer A's farm
    assert client.get(f"/api/v1/farms/{farm_id}", headers=headers_b).status_code == 404

    r_upd = client.put(
        f"/api/v1/farms/{farm_id}",
        headers=headers_a,
        json={"area_hectares": 5.0},
    )
    assert r_upd.status_code == 200
    assert r_upd.json()["area_hectares"] == 5.0

    # 4. Yield Prediction + SHAP + History + Isolation
    r_pred = client.post(
        "/api/v1/predictions/yield",
        headers=headers_a,
        json={
            "farm_id": farm_id,
            "state": "Punjab",
            "district": "Ludhiana",
            "crop": "Wheat",
            "season": "Rabi",
            "area_hectares": 5.0,
            "prediction_year": 2020,
        },
    )
    assert r_pred.status_code == 200
    pred_data = r_pred.json()
    pred_id = pred_data["prediction_id"]
    assert pred_data["yield_prediction"]["predicted_yield_t_ha"] > 2.0
    assert len(pred_data["shap_explanation"]["top_3_contributors"]) == 3

    # Farmer B cannot access Farmer A's prediction
    assert client.get(f"/api/v1/predictions/{pred_id}", headers=headers_b).status_code == 404
    assert len(client.get("/api/v1/predictions/history", headers=headers_a).json()) == 1

    # 5. Crop Recommendation
    r_rec = client.post(
        "/api/v1/recommendations/crop",
        headers=headers_a,
        json={
            "farm_id": farm_id,
            "n": 85,
            "p": 45,
            "k": 40,
            "temperature": 23.5,
            "humidity": 82.0,
            "ph": 6.5,
            "rainfall": 230.0,
            "state": "Punjab",
            "season": "Kharif",
        },
    )
    assert r_rec.status_code == 200
    assert len(r_rec.json()["top_3_crops"]) == 3
    assert r_rec.json()["top_3_crops"][0]["crop"] == "rice"

    # 6. Hybrid Advisory & History
    r_adv = client.post(
        "/api/v1/advisories/generate",
        headers=headers_a,
        json={
            "farm_id": farm_id,
            "prediction_id": pred_id,
            "state": "Punjab",
            "district": "Ludhiana",
            "crop": "Wheat",
            "season": "Rabi",
            "area_hectares": 5.0,
            "growth_stage": "Vegetative",
            "soil_n_status": "low",
            "soil_ph": 7.4,
            "temp_max_c": 36.0,
        },
    )
    assert r_adv.status_code == 200
    adv_json = r_adv.json()
    assert len(adv_json["rag_citations"]) >= 1
    assert any(a["alert_type"] == "HEAT_STRESS" for a in adv_json["weather_alerts"])
    assert len(client.get("/api/v1/advisories/history", headers=headers_a).json()) == 1

    # 7. Assistant Chat (RAG Q&A)
    r_chat = client.post(
        "/api/v1/assistant/chat",
        headers=headers_a,
        json={
            "question": "How should urea be split in wheat at first and second irrigation?",
            "crop": "Wheat",
            "season": "Rabi",
        },
    )
    assert r_chat.status_code == 200
    assert r_chat.json()["evidence_status"] == "GROUNDED_IN_RETRIEVED_DOCUMENTS"

    # 8. Weather Endpoint (Manual Fallback when no live API key)
    r_wx = client.get(
        "/api/v1/weather/Ludhiana?crop=Wheat&temp_c=37.0&humidity_pct=45",
        headers=headers_a,
    )
    assert r_wx.status_code == 200
    assert r_wx.json()["data_nature"] == "manual"
    assert any(a["alert_type"] == "HEAT_STRESS" for a in r_wx.json()["alerts"])

    # 9. Actual Harvest Logging (no auto-retraining)
    r_harv = client.post(
        "/api/v1/harvests",
        headers=headers_a,
        json={
            "farm_id": farm_id,
            "prediction_id": pred_id,
            "crop": "Wheat",
            "season": "Rabi",
            "harvest_year": 2020,
            "actual_area_hectares": 5.0,
            "actual_production_tonnes": 24.0,
        },
    )
    assert r_harv.status_code == 201
    assert r_harv.json()["actual_yield_t_ha"] == pytest.approx(4.8)
    assert r_harv.json()["retraining_triggered"] is False

    # 10. Download PDF Report
    r_pdf = client.get(f"/api/v1/reports/{pred_id}", headers=headers_a)
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"] == "application/pdf"
    assert r_pdf.content.startswith(b"%PDF")
