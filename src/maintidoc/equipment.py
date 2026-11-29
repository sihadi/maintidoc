"""Référentiel des équipements couverts et détection dans une question (désambiguïsation)."""

from __future__ import annotations

import re

EQUIPMENTS: dict[str, dict] = {
    "ASTRAL-100-150-01": {"label": "ResMed Astral 100/150", "famille": "ventilation",
                          "aliases": [r"astral", r"resmed"]},
    "TRILOGY-EVO-01": {"label": "Philips Trilogy Evo", "famille": "ventilation",
                       "aliases": [r"trilogy", r"\bev\s?300\b", r"respironics"]},
    "LUISA-01": {"label": "Löwenstein LUISA", "famille": "ventilation", "aliases": [r"\bluisa\b"]},
    "RADICAL7-01": {"label": "Masimo Radical-7", "famille": "monitoring",
                    "aliases": [r"radical[\s-]?7", r"\brad[\s-]?7\b", r"masimo"]},
    "SENTEC-SDM-01": {"label": "SenTec Digital Monitor (SDM)", "famille": "monitoring",
                      "aliases": [r"sentec", r"\bsdms?n?\b", r"\btcom\+?", r"\bptcco2\b"]},  # SDMSN = réf. plaque
    "CAPNOSTAT5-01": {"label": "Capteur CO2 CapnoStat 5", "famille": "monitoring",
                      "aliases": [r"capnostat"]},
}
_COMPILED = {eid: [re.compile(a, re.IGNORECASE) for a in info["aliases"]] for eid, info in EQUIPMENTS.items()}
_ID_PATTERN = re.compile(r"\b(" + "|".join(re.escape(e) for e in EQUIPMENTS) + r")\b", re.IGNORECASE)


def detect_equipment(text: str | None) -> list[str]:
    """Équipements mentionnés explicitement (identifiant ou nom commercial)."""
    if not text:
        return []
    found = [m.upper() for m in _ID_PATTERN.findall(text)]
    for eid, patterns in _COMPILED.items():
        if eid not in found and any(p.search(text) for p in patterns):
            found.append(eid)
    return found


def label(equipment_id: str) -> str:
    return EQUIPMENTS.get(equipment_id, {}).get("label", equipment_id)


def extract_codes(text: str) -> list[str]:
    """Codes d'alarme / d'erreur / références : utilisés par la recherche lexicale."""
    codes = re.findall(r"\b(?:[A-Z]{1,4}[-\s]?\d{2,4}|\d{3,4})\b", text or "")
    quoted = re.findall(r"[«\"“]([^»\"”]{3,40})[»\"”]", text or "")
    return list(dict.fromkeys([*codes, *quoted]))[:6]
