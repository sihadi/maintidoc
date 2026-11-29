"""Chargement des prompts versionnés (prompts/<id>_<version>.yaml, suivis dans Git)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache

import yaml

from ..config import get_settings


@dataclass(frozen=True)
class Prompt:
    id: str
    version: str
    system: str
    user: str
    sha: str

    @property
    def tag(self) -> str:
        return f"{self.id}_{self.version}@{self.sha}"

    def render(self, **values: object) -> tuple[str, str]:
        return self.system, self.user.format(**values)


@lru_cache
def load_prompt(prompt_id: str, version: str = "v1") -> Prompt:
    path = get_settings().prompts_dir / f"{prompt_id}_{version}.yaml"
    raw = path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    return Prompt(id=data["id"], version=data["version"], system=data["system"], user=data["user"],
                  sha=hashlib.sha256(raw.encode()).hexdigest()[:8])


def prompt_versions() -> dict[str, str]:
    return {pid: load_prompt(pid).tag for pid in ("answer", "visual_analysis", "evidence_check", "ticket_draft")}
