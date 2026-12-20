"""Exercise Rovo discovery and errors without a local CLI or credentials."""

import sys
from importlib.metadata import entry_points
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from acp.exceptions import RequestError
from jupyter_ai_persona_manager import PersonaRequirementsUnmet

from jupyter_ai_acp_client.base_acp_persona import BaseAcpPersona


def _load_rovo(binary):
    """Load the installed entry point with a controlled CLI lookup."""
    (entry,) = entry_points(group="jupyter_ai.personas", name="rovo-acp")
    with patch.dict(sys.modules), patch("shutil.which", return_value=binary) as which:
        sys.modules.pop(entry.module, None)
        persona = entry.load()
        which.assert_called_once_with("rovo")
        return persona


def test_missing_cli_skips_persona():
    with pytest.raises(PersonaRequirementsUnmet, match="Rovo CLI"):
        _load_rovo(None)


@pytest.fixture
def rovo():
    persona = _load_rovo("/bin/rovo")(chat=MagicMock())
    persona.send_message = MagicMock()
    yield persona
    persona.auth.stop()


def test_rovo_uses_builtin_acp(rovo):
    assert rovo._executable == ["rovo", "acp"]
    assert rovo.defaults.name == "Rovo"
    assert Path(rovo.defaults.avatar_path).is_file()


async def test_auth_required_gives_login_instructions(rovo):
    await rovo.handle_uncaught_exception(RequestError(-32000, "Auth required"))
    rovo.send_message.assert_called_once()
    assert "Run `rovo`" in rovo.send_message.call_args.args[0]


async def test_other_errors_use_default_handler(rovo):
    exc = RequestError(-32603, "Internal error")
    with patch.object(
        BaseAcpPersona, "handle_uncaught_exception", new_callable=AsyncMock
    ) as handler:
        await rovo.handle_uncaught_exception(exc)
    handler.assert_awaited_once_with(exc)
    rovo.send_message.assert_not_called()
