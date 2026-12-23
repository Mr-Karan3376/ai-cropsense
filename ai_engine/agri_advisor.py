"""Hybrid Multilingual AI Agriculture Advisor: Google Gemini 2.5 Flash + Grounded Offline Fallback."""
import os
import re
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args, **_kwargs):
        return False

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DEFAULT_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
LANG_NAMES = {"en": "English", "te": "Telugu", "hi": "Hindi"}
GREETING_RE = re.compile(r"^\s*(hi+|hello+|hey+|namaste|what'?s\s*up|good\s*(morning|afternoon|evening))(\s+\w+){0,2}[!.?]*\s*$", re.IGNORECASE)


class CropSenseAdvisor:
    """Conversational satellite-grounded farming advisor supporting English, Telugu, and Hindi."""

    def __init__(self) -> None:
        self.api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
        self.model_name: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        self.last_error: str | None = None

    def configure(self, api_key: str | None = None, model_name: str | None = None) -> dict[str, Any]:
        if api_key is not None:
            self.api_key = api_key.strip()
        if model_name:
            self.model_name = model_name.strip()
        self.last_error = None
        return self.get_status()

    def get_status(self) -> dict[str, Any]:
        gemini_ready = bool(self.api_key and genai is not None)
        return {
            "active_mode": "gemini" if gemini_ready else "offline_advisor",
            "gemini_configured": gemini_ready,
            "gemini_model": self.model_name,
            "sdk_installed": genai is not None,
            "last_error": self.last_error,
        }

    def reply(
        self,
        question: str,
        language: str = "en",
        field_context: dict[str, Any] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        q = question.strip()
        low = q.lower()
        lang_code = language if language in LANG_NAMES else "en"

        if any(p in low for p in ("is ai working", "ai working", "which model", "offline mode", "api key")):
            st = self.get_status()
            if st["gemini_configured"]:
                note = f" Last API note: {st['last_error']}" if st["last_error"] else " Gemini API key is active."
                return {
                    "reply": f"AI Status: Live Gemini mode ({st['gemini_model']}).{note} Update keys anytime via 'AI Mode' in the navbar.",
                    "provider": "system_status",
                    "language": lang_code,
                }
            return {
                "reply": (
                    "AI Status: Running in Offline Precision Agriculture Advisor (no Gemini API key configured yet).\n"
                    "- Offline mode explains NDVI/NDWI/EVI satellite readings, irrigation timing, and stress recovery actions for your scanned field.\n"
                    "- Click 'AI Mode' in the top-right navbar to add a free Google AI Studio key for live Gemini 2.5 Flash advice in English, Telugu, or Hindi."
                ),
                "provider": "system_status",
                "language": lang_code,
            }

        if self.api_key and genai is not None:
            ctx = ""
            if field_context:
                ctx = (
                    f"Latest Scanned Field: {field_context.get('field_name')} | Crop={field_context.get('crop')} ({field_context.get('stage')}) | "
                    f"Health={field_context.get('health_class')} (Score {field_context.get('health_score')}/100) | "
                    f"NDVI={field_context.get('ndvi')}, NDWI={field_context.get('ndwi')}, SoilMoisture={field_context.get('soil_moisture_pct')}%, "
                    f"Recommended Water={field_context.get('total_liters')} L.\n"
                )
            hist_str = "\n".join(f"{m.get('role', 'user').upper()}: {str(m.get('text', ''))[:240]}" for m in (history or [])[-4:])
            prompt = f"{ctx}{hist_str}\n\nFarmer Question (answer concisely in simple {LANG_NAMES[lang_code]}): {q}"

            client = genai.Client(api_key=self.api_key)
            candidates = [self.model_name] + [m for m in DEFAULT_MODELS if m != self.model_name]
            for model in candidates:
                try:
                    resp = client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=(
                                "You are CropSense AI, a farmer-friendly precision agriculture and remote sensing advisor. "
                                "Explain satellite NDVI/NDWI readings in plain language without heavy jargon and give practical irrigation and crop-care advice. "
                                "Remind farmers to consult local Krishi Vigyan Kendra (KVK) officers for severe pest/chemical dosing."
                            ),
                            temperature=0.3,
                        ),
                    )
                    if resp.text and resp.text.strip():
                        self.model_name = model
                        self.last_error = None
                        return {"reply": resp.text.strip(), "provider": f"gemini ({model})", "language": lang_code}
                except Exception as exc:
                    self.last_error = str(exc)[:220]
                    if "API_KEY_INVALID" in self.last_error or "401" in self.last_error:
                        break

        return {
            "reply": self._offline_reply(q, field_context, lang_code),
            "provider": "offline_advisor",
            "language": lang_code,
        }

    @staticmethod
    def _offline_reply(query: str, field_ctx: dict[str, Any] | None, lang_code: str) -> str:
        low = query.lower()
        if GREETING_RE.match(low):
            f_note = f" Your latest scanned field is {field_ctx['field_name']} ({field_ctx['health_class']}, score {field_ctx['health_score']}/100)." if field_ctx else ""
            return (
                f"Namaste! I'm CropSense AI (Offline Advisor).{f_note}\n"
                "Ask me:\n"
                "- 'What does my NDVI and NDWI score mean?'\n"
                "- 'How much water should I irrigate today?'\n"
                "- 'How to recover water-stressed cotton or chilli?'"
            )

        if any(w in low for w in ("ndvi", "ndwi", "evi", "satellite", "index", "green")):
            return (
                "Satellite Index Guide:\n"
                "- NDVI (Vegetation Greenness, -1 to +1): >0.65 = lush healthy crop; 0.45-0.65 = moderate watch; <0.30 = severe stress or bare soil.\n"
                "- NDWI (Crop Water Content): >0.15 = well hydrated; below 0.0 = moisture deficit / drought stress.\n"
                "- EVI (Enhanced Vegetation Index): stays accurate even in dense paddy/turmeric canopies."
            )

        if any(w in low for w in ("water", "irrigat", "moisture", "drip", "dry", "drought")):
            if field_ctx:
                return (
                    f"Smart Irrigation Plan for {field_ctx['field_name']} ({field_ctx['crop']}):\n"
                    f"- Current Soil Moisture: {field_ctx['soil_moisture_pct']}% | Status: {field_ctx['health_class']}\n"
                    f"- Recommended Volume: {field_ctx['total_liters']:,} liters total ({field_ctx['liters_per_acre']:,} L/acre).\n"
                    "- Best timing: 05:30-07:30 AM or after 05:30 PM to minimize evaporation."
                )
            return "Irrigate early morning (05:30-07:30 AM) or evening to cut evaporation loss by ~30%. Run a field scan first to get exact liters/acre!"

        if any(w in low for w in ("pest", "disease", "yellow", "stress", "chilli", "cotton", "paddy", "fertilizer", "urea")):
            return (
                "Stress Recovery Checklist:\n"
                "1. If NDVI dropped rapidly over 2 weeks while soil moisture is normal, inspect undersides of leaves for sucking pests (thrips/aphids) or fungal spots.\n"
                "2. Avoid broadcasting dry urea during high heat (>38 C); irrigate first or use balanced foliar spray after confirming with your local KVK officer."
            )

        return (
            "I'm specialized in satellite crop health (NDVI/NDWI/EVI), smart irrigation scheduling, and crop stress recovery.\n"
            "Try asking about 'NDVI meaning', 'irrigation schedule for my field', or 'pest/heat stress recovery'—or add a Gemini API key via 'AI Mode' for open-ended multilingual chat!"
        )
