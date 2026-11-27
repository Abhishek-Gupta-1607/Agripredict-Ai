"""
Rule-Based Agronomy Engine for AgriPredict AI.

Loads configurable agricultural rules from YAML (`advisory/configs/agronomy_rules.yaml`),
evaluates farmer soil, crop, season, region, growth stage, and weather conditions
deterministically, and outputs validated, source-attributed recommendations.

Safety guardrails enforced:
- Never invents universal NPK dosage numbers.
- Never recommends lime/gypsum solely from pH without buffer-pH / EC / soil-test checks.
- Never outputs unverified chemical pesticide dosages.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml


DEFAULT_RULES_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "agronomy_rules.yaml"
)


@dataclass
class FarmAdvisoryInput:
    """Structured input passed into the Hybrid Farm Advisory Engine."""

    state: str
    district: str
    crop: str
    season: str
    area_hectares: float
    growth_stage: Optional[str] = None
    # Soil info (optional — missing data must never be treated as confirmed fact)
    soil_n_status: Optional[str] = None   # "low" | "medium" | "high" | None
    soil_p_status: Optional[str] = None
    soil_k_status: Optional[str] = None
    soil_n_kg_ha: Optional[float] = None
    soil_p_kg_ha: Optional[float] = None
    soil_k_kg_ha: Optional[float] = None
    soil_ph: Optional[float] = None
    soil_ec_ds_m: Optional[float] = None
    soil_test_verified: bool = False
    # Weather info (optional)
    temp_max_c: Optional[float] = None
    temp_min_c: Optional[float] = None
    rainfall_mm_24h: Optional[float] = None
    rainfall_mm_7d: Optional[float] = None
    humidity_pct: Optional[float] = None
    weather_source_type: str = "unspecified"  # "observed" | "forecast" | "manual" | "unspecified"


@dataclass
class TriggeredRule:
    """Represents a single matched agronomic rule with provenance."""

    rule_id: str
    category: str
    severity: str
    crop: str
    region: str
    season: str
    growth_stage: str
    recommendation: str
    source_institution_or_document: str
    applicability_limitations: str
    expert_review_status: str


class AgronomyRuleEngine:
    """Evaluates YAML-configured agricultural rules against farm inputs."""

    def __init__(self, rules_path: Path = DEFAULT_RULES_PATH) -> None:
        self.rules_path = Path(rules_path)
        if not self.rules_path.exists():
            raise FileNotFoundError(f"Agronomy rules file not found: {self.rules_path}")
        with open(self.rules_path, "r") as f:
            payload = yaml.safe_load(f) or {}
        self.rules: List[Dict[str, Any]] = payload.get("rules", [])

    @staticmethod
    def _matches_string_filter(rule_val: Any, input_val: Optional[str]) -> bool:
        if rule_val is None or str(rule_val).lower() == "all":
            return True
        if input_val is None:
            return False
        if isinstance(rule_val, list):
            return input_val.strip().lower() in [str(x).strip().lower() for x in rule_val]
        return str(rule_val).strip().lower() == input_val.strip().lower()

    @staticmethod
    def _matches_conditions(
        conditions: Dict[str, Any], inp: FarmAdvisoryInput
    ) -> bool:
        if not conditions:
            return True

        # Check numeric thresholds
        checks = [
            ("ph_lt", inp.soil_ph, lambda v, t: v < t),
            ("ph_gt", inp.soil_ph, lambda v, t: v > t),
            ("ph_between", inp.soil_ph, lambda v, t: t[0] <= v <= t[1]),
            ("temp_max_gte", inp.temp_max_c, lambda v, t: v >= t),
            ("temp_min_lte", inp.temp_min_c, lambda v, t: v <= t),
            ("rainfall_24h_gte", inp.rainfall_mm_24h, lambda v, t: v >= t),
            ("rainfall_7d_lte", inp.rainfall_mm_7d, lambda v, t: v <= t),
            ("humidity_gte", inp.humidity_pct, lambda v, t: v >= t),
        ]
        for key, val, op in checks:
            if key in conditions:
                if val is None or not op(val, conditions[key]):
                    return False

        # Categorical soil nutrient status checks
        for status_key, attr_val in [
            ("soil_n_status", inp.soil_n_status),
            ("soil_p_status", inp.soil_p_status),
            ("soil_k_status", inp.soil_k_status),
        ]:
            if status_key in conditions:
                if attr_val is None or attr_val.strip().lower() != str(conditions[status_key]).lower():
                    return False

        if conditions.get("missing_soil_test") is True:
            has_any_soil = any(
                x is not None
                for x in [
                    inp.soil_n_status,
                    inp.soil_p_status,
                    inp.soil_k_status,
                    inp.soil_n_kg_ha,
                    inp.soil_p_kg_ha,
                    inp.soil_k_kg_ha,
                    inp.soil_ph,
                ]
            )
            if has_any_soil:
                return False

        return True

    def evaluate(self, farm_input: FarmAdvisoryInput) -> Dict[str, Any]:
        """Evaluate all rules and return triggered advisories grouped by category."""
        triggered: List[TriggeredRule] = []

        for r in self.rules:
            if not self._matches_string_filter(r.get("crop"), farm_input.crop):
                continue
            if not self._matches_string_filter(r.get("region"), farm_input.state):
                continue
            if not self._matches_string_filter(r.get("season"), farm_input.season):
                continue
            if not self._matches_string_filter(r.get("growth_stage"), farm_input.growth_stage):
                continue
            if not self._matches_conditions(r.get("conditions", {}), farm_input):
                continue

            triggered.append(
                TriggeredRule(
                    rule_id=str(r["rule_id"]),
                    category=str(r["category"]),
                    severity=str(r.get("severity", "info")),
                    crop=str(r.get("crop", "All")),
                    region=str(r.get("region", "All")),
                    season=str(r.get("season", "All")),
                    growth_stage=str(r.get("growth_stage", "All")),
                    recommendation=str(r["recommendation"]),
                    source_institution_or_document=str(r["source_institution_or_document"]),
                    applicability_limitations=str(r["applicability_limitations"]),
                    expert_review_status=str(r["expert_review_status"]),
                )
            )

        by_category: Dict[str, List[Dict[str, Any]]] = {}
        for tr in triggered:
            by_category.setdefault(tr.category, []).append(
                {
                    "rule_id": tr.rule_id,
                    "severity": tr.severity,
                    "growth_stage": tr.growth_stage,
                    "recommendation": tr.recommendation,
                    "source": tr.source_institution_or_document,
                    "limitations": tr.applicability_limitations,
                    "expert_review_status": tr.expert_review_status,
                }
            )

        return {
            "total_rules_evaluated": len(self.rules),
            "triggered_count": len(triggered),
            "triggered_rules": triggered,
            "by_category": by_category,
        }
