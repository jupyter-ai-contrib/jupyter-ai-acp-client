"""
Fixture persona for E2E tests: the echo-config agent behind a persona whose
`effort_level` option is hidden by `jupyter_server_test_config.py`. See
echo-config_persona.py for how the fixtures are installed and loaded.
"""

import os
import sys

from jupyter_ai_persona_manager import PersonaDefaults
from jupyterlab_chat.models import Message

import jupyter_ai_acp_client
from jupyter_ai_acp_client.base_acp_persona import BaseAcpPersona

_AGENTS_DIR = os.environ["JAI_TEST_AGENTS_DIR"]
_AGENT_SCRIPT = os.path.join(_AGENTS_DIR, "echo_config_agent.py")
_AVATAR_PATH = os.path.join(
    os.path.dirname(jupyter_ai_acp_client.__file__), "static", "goose.svg"
)


class HiddenOptionsTestPersona(BaseAcpPersona):
    """
    Test-only ACP persona with a config option hidden by the server config.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, executable=[sys.executable, _AGENT_SCRIPT], **kwargs)

    @property
    def defaults(self) -> PersonaDefaults:
        return PersonaDefaults(
            name="Hidden Options Agent",
            description="Test-only ACP persona with a hidden config option.",
            avatar_path=_AVATAR_PATH,
            system_prompt="unused",
        )

    async def process_message(self, message: Message) -> None:
        await super().process_message(message)
