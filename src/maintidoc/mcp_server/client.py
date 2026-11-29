"""Client MCP utilisé par le workflow LangGraph.

Par défaut le serveur est connecté en processus (aucun service à lancer) ; avec
``MAINTIDOC_MCP_SERVER_URL`` (ex. ``http://mcp:8765/mcp``) le client passe par HTTP streamable.
Les réponses d'outils sont des DONNÉES : elles ne sont jamais réinjectées comme instructions.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from mcp import Client

from ..config import get_settings


class MCPToolError(RuntimeError):
    pass


def _target():
    url = get_settings().mcp_server_url
    if url:
        return url
    from .server import build_server

    return build_server()


async def _call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async with Client(_target(), read_timeout_seconds=30) as client:
        result = await client.call_tool(name, arguments)
    text = "\n".join(getattr(block, "text", "") for block in result.content or [])
    if result.is_error:
        raise MCPToolError(text or f"Échec de l'outil {name}")
    if result.structured_content:
        content = result.structured_content
        return content.get("result", content) if isinstance(content, dict) and len(content) == 1 \
            and "result" in content else content
    return json.loads(text) if text else {}


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Appel synchrone (utilisable depuis un nœud LangGraph ou un endpoint FastAPI synchrone)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_call(name, arguments))
    # Déjà dans une boucle (ex. notebook) : exécution dans un thread dédié.
    box: dict[str, Any] = {}

    def runner() -> None:
        try:
            box["value"] = asyncio.run(_call(name, arguments))
        except BaseException as error:  # noqa: BLE001
            box["error"] = error

    thread = threading.Thread(target=runner)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["value"]
