"""Clients du modèle vision-langage à poids ouverts (Qwen2.5-VL).

Backends :
  * ``ollama``       – Qwen2.5-VL servi localement par Ollama (``qwen2.5vl:7b``) ;
  * ``openai``       – serveur compatible OpenAI (vLLM) hébergé sur Colab/Kaggle avec GPU ;
  * ``transformers`` – chargement direct via Transformers (machine GPU) ;
  * ``extractive``   – repli SANS modèle : réponse extractive à partir des meilleurs extraits,
                       explicitement signalée (tests, démonstration hors ligne).

Toutes les sorties sont demandées au format JSON puis validées par Pydantic.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
from typing import Any, Protocol

import httpx
from PIL import Image
from pydantic import BaseModel, ValidationError

from ..config import get_settings

log = logging.getLogger(__name__)


class VLMError(RuntimeError):
    pass


class VLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str, images: list[bytes] | None = None,
                 schema: type[BaseModel] | None = None) -> str: ...


def prepare_image(data: bytes, max_side: int | None = None) -> bytes:
    """Réduit l'image (budget de contexte) et la ré-encode en JPEG (supprime les métadonnées EXIF)."""
    max_side = max_side or get_settings().max_image_side
    image = Image.open(io.BytesIO(data)).convert("RGB")
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return buffer.getvalue()


def parse_json(text: str, schema: type[BaseModel]) -> BaseModel:
    """Valide une sortie JSON ; tolère un bloc ```json``` ou du texte autour de l'objet."""
    candidates = [text]
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        candidates.append(match.group(0))
    last_error: Exception | None = None
    for candidate in candidates:
        try:
            return schema.model_validate_json(candidate)
        except ValidationError as error:
            last_error = error
    raise VLMError(f"Sortie non conforme au schéma {schema.__name__} : {last_error}")


class OllamaVLM:
    def __init__(self) -> None:
        settings = get_settings()
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model
        self.name = f"ollama:{self.model}"

    def available(self) -> bool:
        try:
            tags = httpx.get(f"{self.base_url}/api/tags", timeout=3).json().get("models", [])
        except httpx.HTTPError:
            return False
        return any(m.get("name") == self.model or m.get("model") == self.model for m in tags)

    def complete(self, system: str, user: str, images: list[bytes] | None = None,
                 schema: type[BaseModel] | None = None) -> str:
        settings = get_settings()
        message: dict[str, Any] = {"role": "user", "content": user}
        if images:
            message["images"] = [base64.b64encode(prepare_image(img)).decode() for img in images]
        body: dict[str, Any] = {
            "model": self.model, "stream": False,
            "messages": [{"role": "system", "content": system}, message],
            "options": {"temperature": settings.vlm_temperature, "num_predict": settings.max_new_tokens,
                        "num_ctx": 8192},
        }
        if schema is not None:
            body["format"] = schema.model_json_schema()
        try:
            response = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=settings.vlm_timeout_s)
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise VLMError(f"Ollama indisponible : {error}") from error
        return response.json()["message"]["content"]


class OpenAICompatibleVLM:
    """vLLM (`vllm serve Qwen/Qwen2.5-VL-7B-Instruct`) exposé depuis Colab/Kaggle."""

    def __init__(self) -> None:
        settings = get_settings()
        if not settings.openai_base_url:
            raise VLMError("MAINTIDOC_OPENAI_BASE_URL non configuré.")
        self.base_url = settings.openai_base_url.rstrip("/")
        self.model = settings.openai_model
        self.api_key = settings.openai_api_key
        self.name = f"openai:{self.model}"

    def available(self) -> bool:
        try:
            return httpx.get(f"{self.base_url}/models", timeout=5,
                             headers={"Authorization": f"Bearer {self.api_key}"}).status_code == 200
        except httpx.HTTPError:
            return False

    def complete(self, system: str, user: str, images: list[bytes] | None = None,
                 schema: type[BaseModel] | None = None) -> str:
        settings = get_settings()
        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        for img in images or []:
            data = base64.b64encode(prepare_image(img)).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
        body: dict[str, Any] = {
            "model": self.model, "temperature": settings.vlm_temperature, "max_tokens": settings.max_new_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        }
        if schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}}
        try:
            response = httpx.post(f"{self.base_url}/chat/completions", json=body, timeout=settings.vlm_timeout_s,
                                  headers={"Authorization": f"Bearer {self.api_key}"})
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise VLMError(f"Serveur VLM distant indisponible : {error}") from error
        return response.json()["choices"][0]["message"]["content"]


class TransformersVLM:
    """Chargement direct de Qwen2.5-VL (nécessite un GPU, cible 24 Go avec quantification)."""

    def __init__(self) -> None:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        settings = get_settings()
        self.name = f"transformers:{settings.transformers_model}"
        self.processor = AutoProcessor.from_pretrained(settings.transformers_model)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            settings.transformers_model, torch_dtype="auto", device_map="auto")

    def available(self) -> bool:
        return True

    def complete(self, system: str, user: str, images: list[bytes] | None = None,
                 schema: type[BaseModel] | None = None) -> str:
        pil = [Image.open(io.BytesIO(prepare_image(img))) for img in images or []]
        content = [*({"type": "image"} for _ in pil), {"type": "text", "text": user}]
        messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": content}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=pil or None, return_tensors="pt").to(self.model.device)
        output = self.model.generate(**inputs, max_new_tokens=get_settings().max_new_tokens, do_sample=False)
        return self.processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


class ExtractiveFallback:
    """Repli déterministe sans VLM. Ne fait AUCUNE interprétation d'image : il cite les extraits."""

    name = "extractive-fallback"

    def available(self) -> bool:
        return True

    def complete(self, system: str, user: str, images: list[bytes] | None = None,
                 schema: type[BaseModel] | None = None) -> str:
        name = schema.__name__ if schema else ""
        if name == "VisualAnalysis":
            return json.dumps({"image_quality": "partielle", "equipment_guess": None,
                               "equipment_evidence": "", "readable_text": [], "indicators": [],
                               "observations": ["Analyse visuelle indisponible : aucun VLM configuré."]})
        if name == "EvidenceCheck":
            return json.dumps({"verdicts": []})
        if name == "TicketDraft":
            equipment = re.search(r"Équipement : (\S+)", user)
            question = re.search(r"Demande du technicien : (.+)", user)
            return json.dumps({"equipment_id": equipment.group(1) if equipment else "INCONNU",
                               "title": f"Demande de maintenance – {equipment.group(1) if equipment else ''}"[:100],
                               "description": f"Demande : {question.group(1) if question else ''}\n"
                                              "Brouillon généré sans VLM : à compléter par le technicien.",
                               "priority": "normale"})
        blocks = re.findall(r'<document id="(E\d+)"[^>]*>\n?(.*?)\n?</document>', user, re.DOTALL)
        if not blocks:
            return json.dumps({"status": "abstained", "answer": "Aucune source autorisée pertinente n'a été trouvée.",
                               "claims": [], "uncertainties": ["Aucun extrait disponible."],
                               "clarification_question": None})
        claims, lines = [], []
        for eid, text in blocks[:3]:
            excerpt = " ".join(text.split())[:350]
            lines.append(f"- {excerpt} [{eid}]")
            claims.append({"text": excerpt, "kind": "source", "evidence": [eid]})
        return json.dumps({
            "status": "answered",
            "answer": "Mode extractif (aucun modèle de génération disponible) – extraits les plus pertinents :\n"
                      + "\n".join(lines),
            "claims": claims,
            "uncertainties": ["Réponse extractive non synthétisée : vérifier les extraits cités."],
            "clarification_question": None,
        })


def get_vlm(backend: str | None = None) -> VLMClient:
    backend = backend or get_settings().vlm_backend
    if backend == "ollama":
        client = OllamaVLM()
        if client.available():
            return client
        log.warning("Modèle Ollama %s indisponible : repli extractif.", client.model)
        return ExtractiveFallback()
    if backend == "openai":
        return OpenAICompatibleVLM()
    if backend == "transformers":
        return TransformersVLM()
    return ExtractiveFallback()
