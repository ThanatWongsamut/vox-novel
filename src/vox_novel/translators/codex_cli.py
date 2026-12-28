"""Translate through the user's own Codex CLI, on their ChatGPT plan.

VoxNovel runs the `codex` program the user installed and signed in with
(`codex login`). It never reads, stores or forwards that login: the CLI signs in
by itself, and its status comes from `codex login status`.

Codex is a coding agent and the text it is given here is scraped from the web,
so a chapter could carry instructions aimed at it. Every run is therefore locked
down to a plain completion: shell, apps, plugins, browser and web search off,
read-only sandbox, approvals never granted, the user's config (and with it any
MCP server) not loaded, an empty working folder, and nothing saved. A reply that
used a tool anyway is refused.
"""
import asyncio
import json
import os
import shutil
import signal
import tempfile
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from vox_novel.translators.chat import ChatTranslator

# Turned off when this Codex has them; it refuses to start on an unknown name.
DISABLE_FEATURES = (
    "shell_tool", "unified_exec", "apps", "plugins", "browser_use",
    "browser_use_external", "computer_use", "in_app_browser", "image_generation",
    "view_image", "multi_agent", "multi_agent_v2", "memories", "hooks", "goals",
    "sleep_tool", "tool_suggest", "skill_mcp_dependency_install",
    "request_permissions_tool",
)
# Without this one there is no lockdown, so a Codex lacking it is not run.
REQUIRED_FEATURE = "shell_tool"

# What a plain completion may contain. Anything else is a tool at work.
PLAIN_ITEMS = {"agent_message", "reasoning", "error"}

# What Codex needs to start and reach the network. Everything else stays out,
# API keys above all: with one in the environment Codex may bill it instead of
# using the plan, and .env puts this project's keys into os.environ.
KEEP_ENV = {
    "HOME", "PATH", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG", "TERM",
    "CODEX_HOME", "SSL_CERT_FILE", "SSL_CERT_DIR",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    # Windows
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "SYSTEMDRIVE", "USERPROFILE",
    "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "TEMP", "TMP",
}

INSTALL_HINT = (
    "Codex CLI was not found. Install it, run `codex login`, or set "
    "CODEX_CLI_PATH to its full path."
)
SIGN_IN_HINT = "Codex CLI is not signed in. Run `codex login` in a terminal."


def find_codex() -> Optional[str]:
    """Path to the Codex CLI. Never installs it.

    The usual install folders are tried after PATH because a server started
    outside a terminal often has a PATH without them.
    """
    explicit = (os.getenv("CODEX_CLI_PATH") or "").strip()
    if explicit:
        return shutil.which(os.path.expanduser(explicit))
    home = Path.home()
    usual = [home / ".local/bin", "/opt/homebrew/bin", "/usr/local/bin"]
    return shutil.which("codex") or shutil.which(
        "codex", path=os.pathsep.join(str(p) for p in usual)
    )


def child_env() -> Dict[str, str]:
    return {
        k: v for k, v in os.environ.items()
        if k.upper() in KEEP_ENV or k.upper().startswith("LC_")
    }


def _kill(proc: asyncio.subprocess.Process) -> None:
    """Stop Codex and what it started; npm installs run it under a node parent."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except ProcessLookupError:
        pass


async def _run(argv: List[str], stdin: str = "", timeout: float = 20.0) -> Tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=child_env(),
        # Not the project folder, whose AGENTS.md is none of a translator's business.
        cwd=tempfile.gettempdir(),
        start_new_session=True,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin.encode("utf-8")), timeout)
    except BaseException:
        # Also on cancellation: callers put their own deadline on complete(), and
        # an abandoned run would go on using the plan's quota.
        _kill(proc)
        await proc.wait()
        raise
    return proc.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


_features: Dict[Tuple[str, float], FrozenSet[str]] = {}


async def _available_features(codex: str) -> FrozenSet[str]:
    """Feature names this Codex knows, asked once per installed version."""
    key = (codex, os.stat(codex).st_mtime)
    if key not in _features:
        code, out, err = await _run([codex, "features", "list"])
        if code != 0:
            raise RuntimeError(f"Codex CLI could not list its features: {err.strip()[-300:]}")
        _features[key] = frozenset(line.split()[0] for line in out.splitlines() if line.strip())
    return _features[key]


def parse_events(stdout: str) -> str:
    """The reply from `codex exec --json`, or an error saying why there is none."""
    reply, failure, tool, finished = None, None, None, False
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind, item = event.get("type"), event.get("item") or {}
        if kind in ("item.started", "item.completed") and item.get("type") not in PLAIN_ITEMS:
            tool = item.get("tool") or item.get("type")
        elif kind == "item.completed" and item.get("type") == "agent_message":
            reply = item.get("text")
        elif kind == "turn.completed":
            finished = True
        elif kind == "turn.failed":
            failure = (event.get("error") or {}).get("message") or "unknown error"
        elif kind == "error":
            failure = failure or event.get("message")
    if tool:
        raise RuntimeError(
            f"Codex CLI tried to use a tool ({tool}) instead of just answering, "
            "so its reply was refused."
        )
    if finished and reply:
        return reply
    raise RuntimeError(f"Codex CLI error: {failure or 'it returned no reply'}")


async def codex_status() -> Dict[str, Any]:
    """Whether Codex can be used, for the settings page. Reports the kind of
    login only; the CLI's own output can hold account details."""
    codex = find_codex()
    if not codex:
        return {"valid": False, "error": INSTALL_HINT}
    try:
        code, out, err = await _run([codex, "login", "status"])
    except asyncio.TimeoutError:
        return {"valid": False, "error": "Codex CLI did not answer."}
    except OSError as e:
        return {"valid": False, "error": f"Codex CLI could not start: {e.strerror or e}"}
    text = f"{out}\n{err}".lower()
    if code != 0 or "not logged in" in text:
        return {"valid": False, "error": SIGN_IN_HINT}
    if "chatgpt" in text:
        return {"valid": True, "message": "Signed in with ChatGPT. Usage counts against your plan."}
    return {
        "valid": True,
        "message": "Signed in, but not with a ChatGPT plan. Usage may be billed to an API key.",
    }


class CodexCliTranslator(ChatTranslator):
    """Translation through `codex exec`, with the user's own Codex login."""

    # One polish batch is ~25 paragraphs of Thai from a model that may reason first.
    DEFAULT_TIMEOUT_SECONDS = 600.0

    def __init__(self, model: Optional[str] = None, timeout: float = DEFAULT_TIMEOUT_SECONDS):
        # "" leaves the choice to Codex, which knows what the user's plan offers.
        self.model_name = (model or "").strip()
        self.timeout = timeout

    @property
    def name(self) -> str:
        return f"codex ({self.model_name or 'default model'})"

    async def _argv(self, codex: str, folder: Path) -> List[str]:
        features = await _available_features(codex)
        if REQUIRED_FEATURE not in features:
            raise RuntimeError(
                "This Codex CLI cannot turn its shell off, so VoxNovel will not run it. "
                "Update Codex and try again."
            )
        argv = [
            codex, "exec", "--json", "--color", "never",
            "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
            "--sandbox", "read-only", "--web-search", "disabled",
            "--cd", str(folder / "empty"),
            "-c", 'approval_policy="never"',
            "-c", "project_doc_max_bytes=0",
            # A JSON string is a valid TOML string, backslashes included.
            "-c", f"model_instructions_file={json.dumps(str(folder / 'system.md'))}",
        ]
        for feature in DISABLE_FEATURES:
            if feature in features:
                argv += ["--disable", feature]
        if self.model_name:
            argv += ["--model", self.model_name]
        return argv

    async def _call_chat_completion(
        self,
        messages: list,
        temperature: float = 0.3,
        response_format: Optional[dict] = None,
        status_callback: Optional[callable] = None,
        max_retries: int = 4,
        max_tokens: Optional[int] = None,
        require_schema_support: bool = False,
    ) -> str:
        # Codex offers no temperature or output limit, and retries the network
        # on its own; a used-up plan is not worth retrying.
        codex = find_codex()
        if not codex:
            raise RuntimeError(INSTALL_HINT)

        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        with tempfile.TemporaryDirectory(prefix="voxnovel-codex-") as tmp:
            folder = Path(tmp)
            (folder / "empty").mkdir()
            (folder / "system.md").write_text(system, encoding="utf-8")
            argv = await self._argv(codex, folder)
            if response_format:
                schema = response_format["json_schema"]["schema"]
                (folder / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
                argv += ["--output-schema", str(folder / "schema.json")]
            try:
                # The prompt goes through stdin: a chapter does not belong in the
                # process list, and may be longer than an argument can be.
                code, out, err = await _run([*argv, "-"], stdin=user, timeout=self.timeout)
            except asyncio.TimeoutError:
                raise RuntimeError(f"Codex CLI did not answer within {self.timeout:.0f}s.") from None
        if code != 0 and not out.strip():
            raise RuntimeError(f"Codex CLI error (exit {code}): {err.strip()[-500:]}")
        return parse_events(out)
