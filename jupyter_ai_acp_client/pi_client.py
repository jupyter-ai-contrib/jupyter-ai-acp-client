"""
Pi-specific ACP client.

It handles two behaviors of `pi-acp` that do not fit Jupyter AI:

1. **Startup banner.** `pi-acp` sends a banner (the Pi version and the loaded
   context files) as an agent message when a session starts. Jupyter AI creates
   the session when the user selects the persona, and a selection must not post
   to the chat, so this client drops the banner.

2. **One live session.** `pi-acp` stops the Pi process of all the other
   sessions when it creates or loads a session. An idle session starts again on
   its next prompt, but a session with a prompt in progress never completes it.
   So this client creates or loads a session only when no prompt is in progress,
   and holds the new prompts during that time.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from acp.schema import (
    AgentMessageChunk,
    LoadSessionResponse,
    NewSessionResponse,
    PromptResponse,
    TextContentBlock,
)
from jupyter_ai_persona_manager import BasePersona

from .default_acp_client import JaiAcpClient


class PiAcpClient(JaiAcpClient):
    """
    ACP client for `pi-acp`. See the module docstring.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._startup_info_by_session: dict[str, str] = {}
        self._activity = asyncio.Condition()
        self._prompts_in_progress = 0
        self._session_change_in_progress = False

    @asynccontextmanager
    async def _session_change(self) -> AsyncIterator[None]:
        """
        Wait for the prompts in progress, then hold the new ones.
        """
        async with self._activity:
            await self._activity.wait_for(
                lambda: (
                    self._prompts_in_progress == 0
                    and not self._session_change_in_progress
                )
            )
            self._session_change_in_progress = True
        try:
            yield
        finally:
            async with self._activity:
                self._session_change_in_progress = False
                self._activity.notify_all()

    async def prompt_and_reply(self, *args, **kwargs) -> PromptResponse:
        async with self._activity:
            await self._activity.wait_for(lambda: not self._session_change_in_progress)
            self._prompts_in_progress += 1
        try:
            return await super().prompt_and_reply(*args, **kwargs)
        finally:
            async with self._activity:
                self._prompts_in_progress -= 1
                self._activity.notify_all()

    async def create_session(self, persona: BasePersona) -> NewSessionResponse:
        async with self._session_change():
            session = await super().create_session(persona)
        # `pi-acp` repeats the banner text in the response metadata.
        pi_meta = (session.field_meta or {}).get("piAcp") or {}
        startup_info = pi_meta.get("startupInfo")
        if isinstance(startup_info, str) and startup_info:
            self._startup_info_by_session[session.session_id] = startup_info
        return session

    async def _load_session_rpc(
        self, persona: BasePersona, session_id: str
    ) -> LoadSessionResponse:
        async with self._session_change():
            return await super()._load_session_rpc(persona, session_id)

    def _handle_agent_message_chunk(
        self, session_id: str, update: AgentMessageChunk
    ) -> None:
        # The banner is the first message chunk of a new session.
        startup_info = self._startup_info_by_session.pop(session_id, None)
        content = update.content
        if (
            startup_info is not None
            and isinstance(content, TextContentBlock)
            and content.text == startup_info
        ):
            return
        super()._handle_agent_message_chunk(session_id, update)
