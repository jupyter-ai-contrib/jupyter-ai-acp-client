"""ACP persona for the standalone Rovo CLI."""

import shutil
from pathlib import Path

from acp.exceptions import RequestError
from jupyter_ai_persona_manager import PersonaDefaults, PersonaRequirementsUnmet

from ..base_acp_persona import BaseAcpPersona

if shutil.which("rovo") is None:
    raise PersonaRequirementsUnmet(
        "This persona requires the standalone Rovo CLI."
        " Install it on the Jupyter server and restart JupyterLab."
    )


class RovoAcpPersona(BaseAcpPersona):
    """Run Rovo CLI using its built-in ACP server."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, executable=["rovo", "acp"], **kwargs)

    @property
    def defaults(self) -> PersonaDefaults:
        return PersonaDefaults(
            name="Rovo",
            description="Atlassian Rovo CLI as an ACP agent persona.",
            avatar_path=str(
                Path(__file__).resolve().parents[1] / "static" / "rovo.svg"
            ),
            system_prompt="unused",
        )

    async def handle_uncaught_exception(self, exc: Exception) -> None:
        """Handle ACP AuthRequired during session creation or prompting."""
        if isinstance(exc, RequestError) and exc.code == -32000:
            self.send_message(
                "Rovo requires authentication. Run `rovo` in a terminal on the"
                " Jupyter server to sign in, then restart JupyterLab and try again."
            )
            return
        await super().handle_uncaught_exception(exc)
