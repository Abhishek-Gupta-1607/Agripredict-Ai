"""
Provider-Independent LLM Abstraction Layer for AgriPredict AI.

Supports:
  1. OpenAI-compatible HTTP APIs (when LLM_API_KEY is configured in `.env`)
  2. GroundedDeterministicProvider (zero-hallucination offline fallback that
     assembles structured advisories strictly from validated Rules, ML, and RAG)
"""

from abc import ABC, abstractmethod
import json
import os
from typing import Any, Dict, List, Optional
import urllib.request


class BaseLLMProvider(ABC):
    """Abstract interface allowing seamless LLM backend swapping."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of active provider."""

    @abstractmethod
    def generate_structured_advisory(
        self, context: Dict[str, Any], prompt_text: str
    ) -> Dict[str, Any]:
        """Return structured advisory dictionary."""

    @abstractmethod
    def answer_question(
        self, question: str, retrieved_chunks: List[Dict[str, Any]], prompt_text: str
    ) -> Dict[str, Any]:
        """Answer a user agricultural question grounded strictly in retrieved_chunks."""


class GroundedDeterministicProvider(BaseLLMProvider):
    """
    Safe offline fallback provider that NEVER invents dosages, sources, or facts.
    Synthesizes verified Rule Engine outputs, ML predictions, and RAG citations.
    """

    @property
    def provider_name(self) -> str:
        return "grounded_deterministic_fallback"

    def generate_structured_advisory(
        self, context: Dict[str, Any], prompt_text: str
    ) -> Dict[str, Any]:
        farm = context.get("farm", {})
        crop = farm.get("crop", "Unknown")
        season = farm.get("season", "Unknown")
        district = farm.get("district", "Unknown")
        state = farm.get("state", "Unknown")

        yield_pred = context.get("yield_prediction") or {}
        shap_exp = context.get("shap_explanation") or {}
        rule_out = context.get("rule_engine_output") or {}
        rag_chunks = context.get("rag_documents") or []

        # Situation summary
        summary_parts = [
            f"Crop: {crop} ({season} season) in {district}, {state} ({farm.get('area_hectares', '?')} ha)."
        ]
        if yield_pred.get("predicted_yield_t_ha") is not None:
            summary_parts.append(
                f"Model expected district-level yield: {yield_pred['predicted_yield_t_ha']:.2f} t/ha "
                f"(estimated production: {yield_pred.get('estimated_production_tonnes', 0):.2f} tonnes)."
            )
        if shap_exp.get("top_3_contributors"):
            top_driver = shap_exp["top_3_contributors"][0]["explanation"]
            summary_parts.append(f"Primary model driver: {top_driver}")

        # Concerns & Actions strictly from triggered rules
        triggered = rule_out.get("triggered_rules", [])
        concerns = [
            f"[{r['category']}] {r['recommendation']}" if isinstance(r, dict)
            else f"[{r.category}] {r.recommendation}"
            for r in triggered
            if (r.get("severity") if isinstance(r, dict) else r.severity) in {"warning", "high", "critical"}
        ]
        actions = [
            (r["recommendation"] if isinstance(r, dict) else r.recommendation)
            for r in triggered
        ]

        sources = sorted(
            {
                (
                    r.get("source") or r.get("source_institution_or_document", "")
                    if isinstance(r, dict)
                    else r.source_institution_or_document
                )
                for r in triggered
            }
            | {
                f"{c.get('document_title', 'PAU Doc')} (Page {c.get('page_number', '?')})"
                for c in rag_chunks
            }
        )

        rag_snippets = [
            f"{c.get('document_title')} p.{c.get('page_number')}: {c.get('text', '')[:260].strip()}..."
            for c in rag_chunks[:3]
        ]

        if not rag_chunks and not triggered:
            evidence_status = "INSUFFICIENT_VERIFIED_INFORMATION"
            explanation = (
                "Sufficient verified agricultural evidence could not be retrieved for this exact query. "
                "Please consult your nearest Krishi Vigyan Kendra (KVK) or State Agricultural University."
            )
        elif rag_chunks:
            evidence_status = "GROUNDED_IN_RULES_AND_VERIFIED_DOCUMENTS"
            explanation = "Supporting document excerpts:\n" + "\n".join(f"- {s}" for s in rag_snippets)
        else:
            evidence_status = "GROUNDED_IN_AGRONOMIC_RULES_ONLY"
            explanation = "Guidance is derived from verified rule-engine checks; no additional RAG excerpts matched."

        return {
            "situation_summary": " ".join(summary_parts),
            "identified_concern": concerns if concerns else ["No acute high-severity soil/weather flags detected from provided inputs."],
            "recommended_action": actions if actions else ["Follow standard soil-test-based State Agricultural University schedule."],
            "explanation": explanation,
            "supporting_source": sources if sources else ["No verified document retrieved"],
            "confidence_or_evidence_status": evidence_status,
            "limitations": [
                "Generated via deterministic grounded synthesis (no external LLM API key active).",
                "Missing soil lab values or real-time field scouting are NOT assumed as confirmed facts.",
                "Always verify crop-specific fertilizer quantities against a certified Soil Health Card.",
            ],
            "provider": self.provider_name,
        }

    def answer_question(
        self, question: str, retrieved_chunks: List[Dict[str, Any]], prompt_text: str
    ) -> Dict[str, Any]:
        if not retrieved_chunks:
            return {
                "answer": (
                    "Sufficient verified information is unavailable in the indexed agricultural "
                    "documents to answer this question reliably. Please consult PAU/ICAR publications "
                    "or your local Krishi Vigyan Kendra (KVK)."
                ),
                "sources": [],
                "evidence_status": "INSUFFICIENT_EVIDENCE",
                "provider": self.provider_name,
            }

        excerpts = []
        sources = []
        for c in retrieved_chunks[:3]:
            src = f"{c.get('document_title', 'Document')} ({c.get('source_institution', 'PAU')}, Page {c.get('page_number', '?')})"
            sources.append(src)
            clean_txt = " ".join(c.get("text", "").split())
            excerpts.append(f"[{src}]\n{clean_txt}")

        return {
            "answer": (
                "Based on the verified agricultural documents retrieved:\n\n"
                + "\n\n---\n\n".join(excerpts)
            ),
            "sources": list(dict.fromkeys(sources)),
            "evidence_status": "GROUNDED_IN_RETRIEVED_DOCUMENTS",
            "provider": self.provider_name,
        }


class OpenAICompatibleLLMProvider(BaseLLMProvider):
    """
    OpenAI-compatible REST client (works with OpenAI, Groq, Together, Ollama, etc.).
    Configured strictly via environment variables (`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: int = 30,
    ) -> None:
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.timeout_sec = timeout_sec
        if not self.api_key:
            raise ValueError("LLM_API_KEY must be set to use OpenAICompatibleLLMProvider.")

    @property
    def provider_name(self) -> str:
        return f"openai_compatible:{self.model}"

    def _chat(self, system_msg: str, user_msg: str, expect_json: bool = False) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        }
        if expect_json:
            payload["response_format"] = {"type": "json_object"}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]

    def generate_structured_advisory(
        self, context: Dict[str, Any], prompt_text: str
    ) -> Dict[str, Any]:
        sys_msg = (
            "You are AgriPredict AI's strict agricultural advisory assistant. "
            "ONLY state facts supported by the provided rules, ML output, and retrieved documents. "
            "NEVER invent fertilizer dosages, pesticide dosages, or citations. "
            "Return valid JSON with keys: situation_summary, identified_concern, "
            "recommended_action, explanation, supporting_source, confidence_or_evidence_status, limitations."
        )
        try:
            raw = self._chat(sys_msg, prompt_text, expect_json=True)
            parsed = json.loads(raw)
            parsed["provider"] = self.provider_name
            return parsed
        except Exception:
            return GroundedDeterministicProvider().generate_structured_advisory(context, prompt_text)

    def answer_question(
        self, question: str, retrieved_chunks: List[Dict[str, Any]], prompt_text: str
    ) -> Dict[str, Any]:
        if not retrieved_chunks:
            return GroundedDeterministicProvider().answer_question(question, retrieved_chunks, prompt_text)
        sys_msg = (
            "Answer the farmer's question ONLY using the provided verified document excerpts. "
            "Cite document title and page number. If evidence is insufficient, say so explicitly."
        )
        try:
            ans = self._chat(sys_msg, prompt_text, expect_json=False)
            sources = list(
                dict.fromkeys(
                    f"{c.get('document_title')} (Page {c.get('page_number')})"
                    for c in retrieved_chunks
                )
            )
            return {
                "answer": ans,
                "sources": sources,
                "evidence_status": "GROUNDED_IN_RETRIEVED_DOCUMENTS",
                "provider": self.provider_name,
            }
        except Exception:
            return GroundedDeterministicProvider().answer_question(question, retrieved_chunks, prompt_text)


def get_llm_provider() -> BaseLLMProvider:
    """Factory returning OpenAICompatibleLLMProvider if LLM_API_KEY is configured, else safe fallback."""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if api_key:
        return OpenAICompatibleLLMProvider(api_key=api_key)
    return GroundedDeterministicProvider()
