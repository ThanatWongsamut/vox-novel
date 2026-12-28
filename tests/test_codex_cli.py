"""The Codex CLI backend, against a stand-in `codex` program.

The stand-in records how it was run and answers from a file, so these cover the
whole path -- argv, stdin, environment, output parsing -- without a login, the
network, or anyone's quota.
"""
import asyncio
import json
import os
import shutil
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from pydantic import BaseModel

from vox_novel import settings
from vox_novel.models.domain import Paragraph
from vox_novel.pipeline.manager import NovelPipeline
from vox_novel.translators import backend, codex_cli
from vox_novel.translators.codex_cli import CodexCliTranslator, codex_status, parse_events
from vox_novel.translators.openrouter import OpenRouterTranslator
from vox_novel.web import app as web

STUB = '''#!{python}
import json, os, pathlib, sys, time
here = pathlib.Path({here!r})
args = sys.argv[1:]
if args[:2] == ["features", "list"]:
    print((here / "features").read_text()); sys.exit(0)
if args[:2] == ["login", "status"]:
    print((here / "login").read_text(), file=sys.stderr)
    sys.exit(int((here / "login_code").read_text()))
(here / "pid").write_text(str(os.getpid()))
seen = {{"args": args, "stdin": sys.stdin.read(), "env": dict(os.environ)}}
for a in args:
    if a.startswith("model_instructions_file="):
        seen["system"] = pathlib.Path(json.loads(a.split("=", 1)[1])).read_text()
if "--output-schema" in args:
    seen["schema"] = json.loads(pathlib.Path(args[args.index("--output-schema") + 1]).read_text())
seen["cwd_files"] = os.listdir(args[args.index("--cd") + 1])
(here / "seen").write_text(json.dumps(seen))
if (here / "hang").exists():
    time.sleep(60)
print((here / "events").read_text())
sys.exit(int((here / "code").read_text()))
'''


def events(*items, end=None):
    lines = [{"type": "thread.started"}, {"type": "turn.started"}]
    lines += [{"type": "item.completed", "item": i} for i in items]
    lines.append(end or {"type": "turn.completed", "usage": {}})
    return "\n".join(json.dumps(line, ensure_ascii=False) for line in lines)


def says(text):
    return {"type": "agent_message", "text": text}


class CodexTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # One program per class: macOS checks each new executable on its first
        # run, which made a fresh one per test cost seconds.
        cls.dir = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.dir, True)
        cls.codex = cls.dir / "codex"
        cls.codex.write_text(STUB.format(python=sys.executable, here=str(cls.dir)))
        cls.codex.chmod(cls.codex.stat().st_mode | stat.S_IXUSR)

    def setUp(self):
        for leftover in self.dir.iterdir():
            if leftover != self.codex:
                leftover.unlink()
        codex_cli._features.clear()
        self.put(features="shell_tool stable true\napps stable true", login="Logged in using ChatGPT",
                 login_code="0", events=events(says("สวัสดี")), code="0")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("CODEX_CLI", "OPENROUTER", "LLM_"))}
        env.update(CODEX_CLI_PATH=str(self.codex), LLM_BACKEND="codex")
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def put(self, **files):
        for name, text in files.items():
            (self.dir / name).write_text(text, encoding="utf-8")

    def seen(self):
        return json.loads((self.dir / "seen").read_text())

    def complete(self, **kw):
        return asyncio.run(CodexCliTranslator(**kw).complete("Be brief.", "Hello"))


class TestACompletion(CodexTestCase):
    def test_the_reply_comes_back_and_prompts_go_in_by_stdin_and_file(self):
        self.assertEqual(self.complete(), "สวัสดี")
        seen = self.seen()
        self.assertEqual(seen["stdin"], "Hello")
        self.assertEqual(seen["system"], "Be brief.")
        self.assertNotIn("Hello", seen["args"])

    def test_the_model_is_named_only_when_one_is_set(self):
        self.complete()
        self.assertNotIn("--model", self.seen()["args"])
        self.complete(model="some-model")
        args = self.seen()["args"]
        self.assertEqual(args[args.index("--model") + 1], "some-model")

    def test_structured_output_sends_the_schema_and_validates(self):
        class Out(BaseModel):
            thai: str
            note: str = ""

        self.put(events=events(says('{"thai": "สวัสดี", "note": "x"}')))
        got = asyncio.run(CodexCliTranslator().structured("s", "u", Out))
        self.assertEqual(got.thai, "สวัสดี")
        # Strict: Codex refuses a schema with optional properties.
        self.assertEqual(self.seen()["schema"]["required"], ["thai", "note"])

    def test_paragraphs_are_translated_through_the_shared_prompts(self):
        self.put(events=events(says("[1] หนึ่ง\n[3] สาม")))
        paragraphs = [Paragraph(index=1, text="One"), Paragraph(index=2, text="..."),
                      Paragraph(index=3, text="Three")]
        asyncio.run(CodexCliTranslator().translate_paragraphs(paragraphs, "th"))
        self.assertEqual([p.translated_text for p in paragraphs], ["หนึ่ง", "...", "สาม"])


class TestTheLockdown(CodexTestCase):
    """The text is scraped from the web and Codex is an agent."""

    def test_it_runs_read_only_with_no_config_in_an_empty_folder(self):
        self.complete()
        seen = self.seen()
        for flag in ("--ephemeral", "--ignore-user-config", "--ignore-rules"):
            self.assertIn(flag, seen["args"])
        self.assertEqual(seen["args"][seen["args"].index("--sandbox") + 1], "read-only")
        self.assertEqual(seen["args"][seen["args"].index("--web-search") + 1], "disabled")
        self.assertIn('approval_policy="never"', seen["args"])
        self.assertEqual(seen["cwd_files"], [])

    def test_only_features_this_codex_knows_are_disabled(self):
        self.complete()
        args = self.seen()["args"]
        off = [args[i + 1] for i, a in enumerate(args) if a == "--disable"]
        self.assertEqual(sorted(off), ["apps", "shell_tool"])

    def test_a_codex_whose_shell_cannot_be_turned_off_is_not_run(self):
        self.put(features="apps stable true")
        with self.assertRaisesRegex(RuntimeError, "cannot turn its shell off"):
            self.complete()
        self.assertFalse((self.dir / "seen").exists())

    def test_a_reply_that_used_a_tool_is_refused(self):
        self.put(events=events({"type": "tool_call", "tool": "exec"}, says("done")))
        with self.assertRaisesRegex(RuntimeError, r"use a tool \(exec\)"):
            self.complete()

    def test_api_keys_do_not_reach_codex(self):
        keys = {"OPENAI_API_KEY": "k1", "CODEX_API_KEY": "k2", "OPENROUTER_API_KEY": "k3"}
        with mock.patch.dict(os.environ, keys):
            self.complete()
        env = self.seen()["env"]
        self.assertFalse(set(keys) & set(env))
        self.assertIn("HOME", env)


class TestFailures(CodexTestCase):
    def test_codex_says_why_a_turn_failed(self):
        self.put(code="1", events=events(end={
            "type": "turn.failed", "error": {"message": "The 'x' model is not supported"}}))
        with self.assertRaisesRegex(RuntimeError, "'x' model is not supported"):
            self.complete()

    def test_a_turn_that_never_finished_is_not_a_reply(self):
        with self.assertRaises(RuntimeError):
            parse_events(events(says("half"), end={"type": "turn.started"}))

    def test_no_codex_installed(self):
        with mock.patch.dict(os.environ, {"CODEX_CLI_PATH": str(self.dir / "missing")}):
            with self.assertRaisesRegex(RuntimeError, "codex login"):
                self.complete()

    def assert_stopped(self):
        pid = int((self.dir / "pid").read_text())
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.02)
        self.fail("codex is still running")

    def test_a_timeout_stops_the_process(self):
        self.put(hang="")
        with self.assertRaisesRegex(RuntimeError, "did not answer"):
            self.complete(timeout=1.0)
        self.assert_stopped()

    def test_a_caller_giving_up_stops_the_process(self):
        # Voice prompts put their own deadline on complete().
        self.put(hang="")

        async def give_up():
            await asyncio.wait_for(CodexCliTranslator().complete("s", "u"), 1.0)

        with self.assertRaises(asyncio.TimeoutError):
            asyncio.run(give_up())
        self.assert_stopped()


class TestStatus(CodexTestCase):
    def status(self):
        return TestClient(web.web_app).get("/api/settings/codex-status").json()

    def test_a_chatgpt_login(self):
        self.assertTrue(self.status()["valid"])
        self.assertIn("plan", self.status()["message"])

    def test_an_api_key_login_warns_about_billing(self):
        self.put(login="Logged in using an API key - sk-secret")
        got = self.status()
        self.assertIn("billed", got["message"])
        self.assertNotIn("sk-secret", json.dumps(got))

    def test_signed_out(self):
        self.put(login="Not logged in", login_code="1")
        self.assertEqual(self.status(), {"valid": False, "error": codex_cli.SIGN_IN_HINT})

    def test_not_installed(self):
        with mock.patch.dict(os.environ, {"CODEX_CLI_PATH": str(self.dir / "missing")}):
            self.assertFalse(asyncio.run(codex_status())["valid"])


class TestChoosingTheBackend(CodexTestCase):
    def test_every_llm_job_goes_to_codex(self):
        self.assertEqual(backend.translator_for_web(), "codex")
        for translator in (NovelPipeline.speaker_translator(), NovelPipeline.voice_prompt_translator()):
            self.assertIsInstance(translator, CodexCliTranslator)

    def test_codex_never_gets_an_openrouter_model(self):
        with mock.patch.dict(os.environ, {
            "OPENROUTER_MODEL": "a/b", "OPENROUTER_POLISH_MODEL": "c/d", "OPENROUTER_SPEAKER_MODEL": "e/f",
        }):
            self.assertEqual(NovelPipeline.speaker_translator().model_name, "")
            draft = CodexCliTranslator()
            self.assertIs(NovelPipeline._polish_translator(draft, "codex", {"model": ""}), draft)

    def test_codex_has_its_own_model_per_pass(self):
        with mock.patch.dict(os.environ, {
            "CODEX_CLI_MODEL": "m", "CODEX_CLI_POLISH_MODEL": "p", "CODEX_CLI_SPEAKER_MODEL": "s",
        }):
            draft = CodexCliTranslator(model=backend.draft_model())
            polish = NovelPipeline._polish_translator(draft, "codex", {"model": "m"})
            self.assertEqual(
                (draft.model_name, polish.model_name, NovelPipeline.speaker_translator().model_name),
                ("m", "p", "s"),
            )

    def test_openrouter_stays_the_default(self):
        with mock.patch.dict(os.environ, {"LLM_BACKEND": "", "OPENROUTER_API_KEY": "k"}):
            self.assertEqual(backend.translator_for_web(), "openrouter")
            self.assertIsInstance(NovelPipeline.speaker_translator(), OpenRouterTranslator)
        with mock.patch.dict(os.environ, {"LLM_BACKEND": ""}):
            self.assertEqual(backend.translator_for_web(), "dummy")

    def test_an_unknown_backend_is_an_error_not_a_fallback(self):
        with mock.patch.dict(os.environ, {"LLM_BACKEND": "codx"}):
            with self.assertRaisesRegex(ValueError, "codx"):
                backend.active_backend()


class TestSettings(CodexTestCase):
    def setUp(self):
        super().setUp()
        self.env_file = self.dir / ".env"
        patcher = mock.patch.object(settings, "get_env_path", lambda: self.env_file)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(web.web_app)

    def test_the_choice_is_saved_and_read_back(self):
        res = self.client.post("/api/settings", json={"llm_backend": "codex", "codex_model": "m"})
        self.assertEqual(res.status_code, 200, res.text)
        self.assertIn('LLM_BACKEND="codex"', self.env_file.read_text())
        got = self.client.get("/api/settings").json()
        self.assertEqual((got["llm_backend"], got["codex_model"]), ("codex", "m"))

    def test_clearing_the_model_returns_to_the_default(self):
        self.client.post("/api/settings", json={"codex_model": "m"})
        self.client.post("/api/settings", json={"codex_model": ""})
        self.assertEqual(backend.draft_model("codex"), "")

    def test_an_unknown_backend_is_refused_and_nothing_is_written(self):
        res = self.client.post("/api/settings", json={"llm_backend": "nope", "codex_model": "m"})
        self.assertEqual(res.status_code, 400)
        self.assertFalse(self.env_file.exists())

    def test_the_web_cannot_choose_which_program_runs(self):
        self.client.post("/api/settings", json={"codex_cli_path": "/bin/sh", "CODEX_CLI_PATH": "/bin/sh"})
        self.assertEqual(os.environ["CODEX_CLI_PATH"], str(self.codex))
        self.assertNotIn("/bin/sh", self.env_file.read_text())


if __name__ == "__main__":
    unittest.main()
