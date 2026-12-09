"""
Tests that `BaseAcpPersona` wires its `is_authed()` check into the persona's
`PersonaAuthManager`, using the `PersonaAuthSpec` API of
jupyter_ai_persona_manager >= 0.4.

These personas are built through the real `__init__` (not `__new__` or a
MagicMock), so they catch the auth check being silently dropped at construction.
"""

import warnings
from unittest.mock import MagicMock

import pytest
from jupyter_ai_persona_manager import PersonaDefaults, PersonaNotAuthenticated

from jupyter_ai_acp_client.base_acp_persona import BaseAcpPersona


class _AuthPersona(BaseAcpPersona):
    """A minimal ACP persona whose sign-in state the test controls."""

    def __init__(self, *args, authed: bool, **kwargs):
        self.authed_value = authed
        self.is_authed_calls = 0
        super().__init__(*args, executable=["unused-agent"], **kwargs)

    @property
    def defaults(self) -> PersonaDefaults:
        return PersonaDefaults(
            name="Auth Test", description="", avatar_path="", system_prompt=""
        )

    async def is_authed(self) -> bool:
        self.is_authed_calls += 1
        return self.authed_value


def _make_persona(authed: bool) -> _AuthPersona:
    return _AuthPersona(chat=MagicMock(), authed=authed)


def test_construction_passes_no_unknown_arguments():
    """The auth manager is built without arguments it doesn't accept, which
    traitlets would otherwise drop with a DeprecationWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        persona = _make_persona(authed=True)
    persona.auth.stop()


def test_auth_manager_is_not_inert():
    """With an auth check wired in, the persona is not treated as signed in
    until that check has run."""
    persona = _make_persona(authed=True)
    try:
        assert persona.auth.authed is False
    finally:
        persona.auth.stop()


async def test_check_auth_calls_is_authed():
    persona = _make_persona(authed=False)
    try:
        assert await persona.auth.check_auth() is False
        assert persona.is_authed_calls == 1

        persona.authed_value = True
        assert await persona.auth.check_auth() is True
        assert persona.auth.authed is True
    finally:
        persona.auth.stop()


async def test_assert_auth_raises_when_signed_out():
    """`prepare()` calls `assert_auth()`, so this is what stops a signed-out
    persona from starting its agent."""
    persona = _make_persona(authed=False)
    try:
        with pytest.raises(PersonaNotAuthenticated):
            await persona.auth.assert_auth()
    finally:
        persona.auth.stop()


async def test_handle_message_no_auth_starts_a_poll():
    """The resume-after-sign-in poll from #211 actually starts."""
    persona = _make_persona(authed=False)
    try:
        await persona.handle_message_no_auth()
        assert persona.auth._auth_poll_task is not None
        assert not persona.auth._auth_poll_task.done()
    finally:
        persona.auth.stop()
