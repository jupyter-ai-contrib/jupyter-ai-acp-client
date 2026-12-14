"""
Fixture persona for E2E tests: an ACP persona backed by `hello_agent.py` whose
turns all end with the `max_tokens` stop reason. Used by stop-reason.spec.ts to
verify that the chat tells the user why the response stopped early.

Not part of the shipped package. A suite that requests the `max-tokens` fixture
installs it at runtime: its `beforeAll` calls `installPersonas` (see
`tests/test-helpers.ts`), which uploads this file to the suite's
`<dir>/.jupyter/personas/`, where the PersonaManager auto-loads any
`*persona*.py`. Because the loader only keeps classes defined in this module
(`obj.__module__ == module stem`), the persona class must be declared here
rather than imported.
"""

import os
import sys

from jupyter_ai_persona_manager import PersonaDefaults
from jupyterlab_chat.models import Message

import jupyter_ai_acp_client
from jupyter_ai_acp_client.base_acp_persona import BaseAcpPersona

_AGENTS_DIR = os.environ["JAI_TEST_AGENTS_DIR"]
_AGENT_SCRIPT = os.path.join(_AGENTS_DIR, "hello_agent.py")
_AVATAR_PATH = os.path.join(
    os.path.dirname(jupyter_ai_acp_client.__file__), "static", "goose.svg"
)


class MaxTokensTestPersona(BaseAcpPersona):
    """Test-only ACP persona whose turns stop on the token limit."""

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args,
            executable=[sys.executable, _AGENT_SCRIPT, "--stop-reason", "max_tokens"],
            **kwargs,
        )

    @property
    def defaults(self) -> PersonaDefaults:
        return PersonaDefaults(
            name="Max Tokens Agent",
            description="Test-only ACP persona whose turns stop on the token limit.",
            avatar_path=_AVATAR_PATH,
            system_prompt="unused",
        )

    async def process_message(self, message: Message) -> None:
        await super().process_message(message)
