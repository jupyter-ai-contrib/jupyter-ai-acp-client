"""
Tests for the Pi ACP persona and its `pi-acp` client.
"""

import asyncio
import logging
import subprocess
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    NewSessionResponse,
    SessionMode,
    SessionModeState,
    TextContentBlock,
)
from jupyter_ai_persona_manager import PersonaRequirementsUnmet

# `pi.py` checks for `pi-acp` and `pi` at import time. Satisfy the check so
# that the tests run without the binaries.
with (
    patch("shutil.which", return_value="/usr/bin/pi"),
    patch(
        "subprocess.run",
        return_value=MagicMock(returncode=0, stdout="1.8.0\n", stderr=""),
    ),
):
    from jupyter_ai_acp_client.acp_personas.pi import PiAcpPersona, _check_pi
from jupyter_ai_acp_client.base_acp_persona import BaseAcpPersona
from jupyter_ai_acp_client.default_acp_client import JaiAcpClient
from jupyter_ai_acp_client.pi_client import PiAcpClient

SESSION_ID = "sess-1"
BANNER = "pi v1.8.0\n---\n\n## Context\n- AGENTS.md"


def _pi_persona() -> PiAcpPersona:
    """
    Return a `PiAcpPersona` built without `__init__`, so no subprocess starts.
    """
    persona = PiAcpPersona.__new__(PiAcpPersona)
    persona.log = logging.getLogger("test")
    persona.send_message = MagicMock()
    persona._acp_modes = []
    persona._acp_current_mode_id = None
    return persona


def _pi_client() -> PiAcpClient:
    """
    Return a `PiAcpClient` with only the state that the Pi overrides use.
    """
    client = object.__new__(PiAcpClient)
    client._startup_info_by_session = {}
    client._activity = asyncio.Condition()
    client._prompts_in_progress = 0
    client._session_change_in_progress = False
    return client


def _chunk(text: str) -> AgentMessageChunk:
    return AgentMessageChunk(
        content=TextContentBlock(text=text, type="text"),
        session_update="agent_message_chunk",
    )


def _version_result(stdout: str = "1.8.0\n", returncode: int = 0, stderr: str = ""):
    return MagicMock(stdout=stdout, returncode=returncode, stderr=stderr)


def _check_pi_with(result=None, side_effect=None) -> None:
    """
    Run `_check_pi()` with both binaries on the `PATH` and a `pi --version` result.
    """
    with (
        patch("shutil.which", return_value="/usr/bin/pi"),
        patch("subprocess.run", return_value=result, side_effect=side_effect),
    ):
        _check_pi()


class TestCheckPi:
    def test_adapter_not_installed(self):
        which = lambda name: None if name == "pi-acp" else "/usr/bin/pi"
        with (
            patch("shutil.which", side_effect=which),
            pytest.raises(PersonaRequirementsUnmet, match="npm install -g pi-acp"),
        ):
            _check_pi()

    def test_pi_not_installed(self):
        which = lambda name: None if name == "pi" else "/usr/bin/pi-acp"
        with (
            patch("shutil.which", side_effect=which),
            pytest.raises(
                PersonaRequirementsUnmet, match="@earendil-works/pi-coding-agent"
            ),
        ):
            _check_pi()

    @pytest.mark.parametrize("stdout", ["1.0.0\n", "1.8.0\n", "v2.0.0\n", "10.2.3\n"])
    def test_supported_version(self, stdout):
        _check_pi_with(_version_result(stdout))

    @pytest.mark.parametrize("stdout", ["0.99.2\n", "0.81.0\n"])
    def test_old_version(self, stdout):
        with pytest.raises(PersonaRequirementsUnmet, match=">=1.0.0"):
            _check_pi_with(_version_result(stdout))

    def test_version_on_stderr(self):
        _check_pi_with(_version_result(stdout="", stderr="1.8.0\n"))

    def test_no_version_in_output(self):
        with pytest.raises(PersonaRequirementsUnmet, match="Could not extract"):
            _check_pi_with(_version_result("pi\n"))

    def test_non_zero_exit_code(self):
        with pytest.raises(PersonaRequirementsUnmet, match="exit code 1"):
            _check_pi_with(_version_result("", returncode=1, stderr="boom"))

    def test_timeout(self):
        timeout = subprocess.TimeoutExpired(cmd="pi", timeout=5)
        with pytest.raises(PersonaRequirementsUnmet, match="timed out"):
            _check_pi_with(side_effect=timeout)


class TestPiPersona:
    def test_uses_pi_client(self):
        assert PiAcpPersona.acp_client_class is PiAcpClient

    def test_modes_are_ignored(self):
        persona = _pi_persona()
        modes = SessionModeState(
            available_modes=[SessionMode(id="medium", name="Thinking: medium")],
            current_mode_id="medium",
        )
        persona._set_acp_mode_state(modes)
        assert persona._acp_modes == []
        assert persona._acp_current_mode_id is None

    async def test_auth_error_from_prepare_shows_setup_message(self):
        persona = _pi_persona()
        await persona.handle_uncaught_exception(
            RequestError(-32000, "Authentication required")
        )
        persona.send_message.assert_called_once()
        assert "Pi isn't configured yet" in persona.send_message.call_args.args[0]

    async def test_other_errors_use_the_base_handler(self):
        persona = _pi_persona()
        error = RequestError(-32603, "Internal error")
        with patch.object(
            BaseAcpPersona, "handle_uncaught_exception", new=AsyncMock()
        ) as base_handler:
            await persona.handle_uncaught_exception(error)
        base_handler.assert_awaited_once_with(error)
        persona.send_message.assert_not_called()

    async def test_auth_error_from_prompt_shows_setup_message(self):
        persona = _pi_persona()
        error = RequestError(-32000, "Authentication required")
        with patch.object(
            BaseAcpPersona, "process_message", new=AsyncMock(side_effect=error)
        ):
            await persona.process_message(MagicMock())
        persona.send_message.assert_called_once()

    async def test_other_errors_from_prompt_propagate(self):
        persona = _pi_persona()
        error = RequestError(-32603, "Internal error")
        with (
            patch.object(
                BaseAcpPersona, "process_message", new=AsyncMock(side_effect=error)
            ),
            pytest.raises(RequestError),
        ):
            await persona.process_message(MagicMock())
        persona.send_message.assert_not_called()

    async def test_setup_message_does_not_arm_the_resume_step(self):
        persona = _pi_persona()
        persona._was_initially_unauthenticated = False
        await persona.handle_message_no_auth(None)
        assert persona._was_initially_unauthenticated is False


class TestPiClientBanner:
    async def _create_session(self, client: PiAcpClient, meta: dict | None):
        session = NewSessionResponse(session_id=SESSION_ID, field_meta=meta)
        with patch.object(
            JaiAcpClient, "create_session", new=AsyncMock(return_value=session)
        ):
            return await client.create_session(MagicMock())

    async def test_banner_is_dropped(self):
        client = _pi_client()
        await self._create_session(client, {"piAcp": {"startupInfo": BANNER}})
        with patch.object(JaiAcpClient, "_handle_agent_message_chunk") as base_handler:
            client._handle_agent_message_chunk(SESSION_ID, _chunk(BANNER))
            base_handler.assert_not_called()
            client._handle_agent_message_chunk(SESSION_ID, _chunk("Hello"))
            base_handler.assert_called_once()

    async def test_first_chunk_is_kept_if_not_the_banner(self):
        client = _pi_client()
        await self._create_session(client, {"piAcp": {"startupInfo": BANNER}})
        with patch.object(JaiAcpClient, "_handle_agent_message_chunk") as base_handler:
            client._handle_agent_message_chunk(SESSION_ID, _chunk("Hello"))
            # A later message with the banner text is a usual message.
            client._handle_agent_message_chunk(SESSION_ID, _chunk(BANNER))
            assert base_handler.call_count == 2

    @pytest.mark.parametrize("meta", [None, {}, {"piAcp": None}, {"piAcp": {}}])
    async def test_no_startup_info(self, meta):
        client = _pi_client()
        await self._create_session(client, meta)
        assert client._startup_info_by_session == {}
        with patch.object(JaiAcpClient, "_handle_agent_message_chunk") as base_handler:
            client._handle_agent_message_chunk(SESSION_ID, _chunk(BANNER))
            base_handler.assert_called_once()


class TestPiClientSessionChange:
    async def test_session_change_waits_for_prompt(self):
        client = _pi_client()
        release_prompt = asyncio.Event()
        events: list[str] = []

        async def prompt(self, *args, **kwargs):
            events.append("prompt started")
            await release_prompt.wait()
            events.append("prompt done")

        async def create(self, persona):
            events.append("session created")
            return NewSessionResponse(session_id="sess-2")

        with (
            patch.object(JaiAcpClient, "prompt_and_reply", new=prompt),
            patch.object(JaiAcpClient, "create_session", new=create),
        ):
            prompt_task = asyncio.create_task(client.prompt_and_reply(SESSION_ID, "hi"))
            await asyncio.sleep(0)
            create_task = asyncio.create_task(client.create_session(MagicMock()))
            await asyncio.sleep(0.01)
            assert events == ["prompt started"]

            release_prompt.set()
            await asyncio.gather(prompt_task, create_task)

        assert events == ["prompt started", "prompt done", "session created"]

    async def test_prompt_waits_for_session_load(self):
        client = _pi_client()
        release_load = asyncio.Event()
        events: list[str] = []

        async def load(self, persona, session_id):
            events.append("load started")
            await release_load.wait()
            events.append("load done")

        async def prompt(self, *args, **kwargs):
            events.append("prompt started")

        with (
            patch.object(JaiAcpClient, "_load_session_rpc", new=load),
            patch.object(JaiAcpClient, "prompt_and_reply", new=prompt),
        ):
            load_task = asyncio.create_task(
                client._load_session_rpc(MagicMock(), SESSION_ID)
            )
            await asyncio.sleep(0)
            prompt_task = asyncio.create_task(client.prompt_and_reply("sess-2", "hi"))
            await asyncio.sleep(0.01)
            assert events == ["load started"]

            release_load.set()
            await asyncio.gather(load_task, prompt_task)

        assert events == ["load started", "load done", "prompt started"]

    async def test_prompts_run_at_the_same_time(self):
        client = _pi_client()
        release = asyncio.Event()
        started: list[str] = []

        async def prompt(self, session_id, *args, **kwargs):
            started.append(session_id)
            await release.wait()

        with patch.object(JaiAcpClient, "prompt_and_reply", new=prompt):
            tasks = [
                asyncio.create_task(client.prompt_and_reply(session_id, "hi"))
                for session_id in ("sess-1", "sess-2")
            ]
            await asyncio.sleep(0.01)
            assert started == ["sess-1", "sess-2"]
            release.set()
            await asyncio.gather(*tasks)

    async def test_failed_prompt_releases_the_session_change(self):
        client = _pi_client()
        with (
            patch.object(
                JaiAcpClient,
                "prompt_and_reply",
                new=AsyncMock(side_effect=RuntimeError("boom")),
            ),
            pytest.raises(RuntimeError),
        ):
            await client.prompt_and_reply(SESSION_ID, "hi")

        session = NewSessionResponse(session_id="sess-2")
        with patch.object(
            JaiAcpClient, "create_session", new=AsyncMock(return_value=session)
        ):
            await asyncio.wait_for(client.create_session(MagicMock()), timeout=1)
