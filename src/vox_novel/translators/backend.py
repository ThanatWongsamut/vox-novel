"""Which LLM backend is in use, and which model each pass runs on.

LLM_BACKEND picks the backend. Each one keeps its own model settings, so
switching back and forth does not send one service a model id from another.
"""
import os
from typing import Optional

DEFAULT_BACKEND = "openrouter"
DEFAULT_OPENROUTER_MODEL = "google/gemma-4-31b-it:free"

# Backend name -> prefix of its *_MODEL, *_POLISH_MODEL and *_SPEAKER_MODEL.
ENV_PREFIX = {"openrouter": "OPENROUTER", "codex": "CODEX_CLI"}


def _env(name: str) -> str:
    return (os.getenv(name) or "").strip()


def active_backend() -> str:
    """The configured backend. An unknown name is an error, not a fallback:
    quietly using another service could bill the user for it."""
    name = _env("LLM_BACKEND").lower() or DEFAULT_BACKEND
    if name not in ENV_PREFIX:
        raise ValueError(f"LLM_BACKEND '{name}' is not one of: {', '.join(ENV_PREFIX)}")
    return name


def draft_model(backend: Optional[str] = None) -> str:
    """The backend's main model. For Codex, "" means whatever Codex defaults to."""
    backend = backend or active_backend()
    default = DEFAULT_OPENROUTER_MODEL if backend == "openrouter" else ""
    return _env(f"{ENV_PREFIX[backend]}_MODEL") or default


def speaker_model(backend: Optional[str] = None) -> str:
    backend = backend or active_backend()
    return _env(f"{ENV_PREFIX[backend]}_SPEAKER_MODEL") or draft_model(backend)


def polish_model(backend: Optional[str] = None) -> str:
    """The editor pass's model, or "" to reuse the draft's."""
    return _env(f"{ENV_PREFIX.get(backend or active_backend(), 'OPENROUTER')}_POLISH_MODEL")


def translator_for_web() -> str:
    """The registry name to translate with.

    OpenRouter without a key falls back to the dummy translator, so the UI can
    be tried with nothing set up. A CLI backend was chosen on purpose, so a
    missing or signed-out CLI should surface as its own error.
    """
    backend = active_backend()
    if backend == "openrouter" and not _env("OPENROUTER_API_KEY"):
        return "dummy"
    return backend
