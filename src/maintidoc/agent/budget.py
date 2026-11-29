"""Budgets du prototype (§9) appliqués par le code : appels MCP, appels modèle, temps automatique."""

from __future__ import annotations

from ..config import get_settings


class BudgetExceeded(RuntimeError):
    pass


def check_model_budget(state: dict, needed: int = 1) -> bool:
    return state.get("model_calls", 0) + needed <= get_settings().max_model_calls


def check_mcp_budget(state: dict, needed: int = 1) -> bool:
    return state.get("mcp_calls", 0) + needed <= get_settings().max_mcp_calls


def time_left(state: dict) -> float:
    """Temps de traitement automatique restant (l'attente humaine n'est pas comptée)."""
    return get_settings().max_processing_s - state.get("elapsed_s", 0.0)
