import os
import re
import shutil
import subprocess
from typing import ClassVar

from acp.exceptions import RequestError
from acp.schema import SessionModeState
from jupyter_ai_persona_manager import PersonaDefaults, PersonaRequirementsUnmet
from jupyterlab_chat.models import Message

from ..base_acp_persona import BaseAcpPersona
from ..default_acp_client import JaiAcpClient
from ..pi_client import PiAcpClient

# ACP "Authentication required" error code. `pi-acp` sends it when Pi has no
# model available, i.e. no provider is configured.
_AUTH_REQUIRED = -32000

_MIN_PI_VERSION = (1, 0, 0)


def _check_pi() -> None:
    """
    Raise `PersonaRequirementsUnmet` if Pi or its ACP adapter is missing, or if
    Pi is too old. `pi-acp` has no option that gives its version.
    """
    if shutil.which("pi-acp") is None:
        raise PersonaRequirementsUnmet(
            "This persona requires `pi-acp`, the ACP adapter for Pi."
            " Install it via `npm install -g pi-acp` then restart."
        )

    if shutil.which("pi") is None:
        raise PersonaRequirementsUnmet(
            "This persona requires the Pi coding agent."
            " Install it via `npm install -g @earendil-works/pi-coding-agent`"
            " then restart."
        )

    try:
        result = subprocess.run(
            ["pi", "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        raise PersonaRequirementsUnmet(
            "pi --version command timed out. Please ensure pi is properly installed."
        )
    except FileNotFoundError:
        raise PersonaRequirementsUnmet(
            "pi command not found. Please ensure pi is properly installed."
        )

    if result.returncode != 0:
        error_msg = (
            f"pi --version returned non-zero exit code {result.returncode}."
            " Please ensure pi is properly installed."
        )
        stderr = result.stderr.strip()
        if stderr:
            error_msg += f"\nStderr output: {stderr}"
        raise PersonaRequirementsUnmet(error_msg)

    output = result.stdout.strip() or result.stderr.strip()
    version_match = re.search(r"(\d+)\.(\d+)\.(\d+)", output)
    if not version_match:
        raise PersonaRequirementsUnmet(
            f"Could not extract version number from pi --version output. Got: {output}"
        )

    if tuple(int(part) for part in version_match.groups()) < _MIN_PI_VERSION:
        raise PersonaRequirementsUnmet(
            f"Pi version {version_match.group(0)} is installed,"
            " but version >=1.0.0 is required. Update it via"
            " `npm install -g @earendil-works/pi-coding-agent` then restart."
        )


_check_pi()


class PiAcpPersona(BaseAcpPersona):
    acp_client_class: ClassVar[type[JaiAcpClient]] = PiAcpClient

    def __init__(self, *args, **kwargs):
        executable = ["pi-acp"]
        super().__init__(*args, executable=executable, **kwargs)

    @property
    def defaults(self) -> PersonaDefaults:
        avatar_path = str(
            os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "static", "pi.svg")
            )
        )

        return PersonaDefaults(
            name="Pi",
            description="Pi coding agent as an ACP agent persona.",
            avatar_path=avatar_path,
            system_prompt="unused",
        )

    def _set_acp_mode_state(self, modes: SessionModeState | None) -> None:
        # `pi-acp` gives the thinking levels as ACP modes and also as the
        # `thought_level` config option. Keep only the config option, so that
        # the chat shows one control.
        super()._set_acp_mode_state(None)

    async def process_message(self, message: Message) -> None:
        try:
            await super().process_message(message)
        except RequestError as error:
            if error.code != _AUTH_REQUIRED:
                raise

            self.log.info("[Pi] Authentication required: %s", error)
            await self.handle_message_no_auth(message)

    async def handle_uncaught_exception(self, exc: Exception) -> None:
        # `pi-acp` reports a missing provider when the session is created, so
        # the error comes from `prepare()` and not from `process_message()`.
        if isinstance(exc, RequestError) and exc.code == _AUTH_REQUIRED:
            self.log.info("[Pi] Authentication required: %s", exc)
            await self.handle_message_no_auth(None)
            return

        await super().handle_uncaught_exception(exc)

    async def handle_message_no_auth(self, message: Message | None = None) -> None:
        # The base method is not called: its resume step makes Pi reply twice
        # when the user sends the message again after the setup.
        self.send_message(
            "Pi isn't configured yet."
            "\n\n- Run `pi` in a terminal, then use `/login` to sign in to a"
            " provider or to save an API key."
            "\n\n- Or set the API key of your provider, for example"
            " `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`, before starting"
            " JupyterLab."
            "\n\nSee the [Pi documentation](https://pi.dev/docs/latest/providers)"
            " for all the providers, then send your message again."
        )
