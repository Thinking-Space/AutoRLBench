"""Exercise the portable shell driver with a recording namespace launcher."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


DRIVER = Path(__file__).resolve().parents[1] / "skills/cybertron-evaluate/scripts/driver.sh"


class CybertronDriverTests(unittest.TestCase):
    def test_deep_cli_layouts_use_trial_paths_and_neutral_entrypoints(self):
        fixtures = (
            ("codex", "codex", "node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/bin/codex"),
            ("qwen-coder", "qwen", "node_modules/@qwen-code/qwen-code/cli-entry.js"),
            ("dsh", "dsh", "node_modules/.bin/dsh"),
        )
        for kind, cli, relative in fixtures:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                run = root / "trial-with-private-name"
                source = root / "cli-with-private-name"
                source.mkdir()
                (source / relative).parent.mkdir(parents=True, exist_ok=True)
                (source / relative).write_text("#!/bin/sh\nexit 0\n")
                (source / relative).chmod(0o755)
                for name in ("workspace", "prepared", "logs/agent", "logs/artifacts"):
                    (run / name).mkdir(parents=True)
                # Compile is outside this shell contract test; the separately
                # tested llrun source is handed to gcc by the real driver.
                (source / "gcc").write_text('#!/bin/sh\nwhile [ "$1" != -o ]; do shift; done\nshift\nprintf "#!/bin/sh\\nexit 0\\n" > "$1"\nchmod 755 "$1"\n')
                (source / "gcc").chmod(0o755)
                (run / "agent_namespace.py").write_text('''import json, pathlib, sys
arguments = sys.argv[1:]
run = pathlib.Path(arguments[arguments.index("--probe-dir") + 1])
(run / "invocation.json").write_text(json.dumps(arguments))
sessions = run / "agent-tmp/codex-home/sessions"
sessions.mkdir(parents=True, exist_ok=True)
(sessions / "trace.json").write_text("{}")
''')
                for name in ("driver.sh", "agent_isolation.py", "api_relay.py", "llrun.c", "sandbox_probe.py", "network_probe.py", "runtime_inputs.py"):
                    (run / name).write_text("fixture\n")
                (run / "instruction.md").write_text("Diagnose the workspace.")
                environment = {
                    "CLUSTER_USER": "fixture", "REMOTE_CACHE_ROOT": str(root / "cache"),
                    "CLI_CLAUDE_DIR": str(source), "CLI_CODEX_DIR": str(source), "CLI_QWEN_DIR": str(source),
                    "CLI_DSH_DIR": str(source), "NODE_DIR": str(root / "node"), "DSH_NODE_DIR": str(root / "node"),
                    "AGENT_KIND": kind, "MODEL": "fixture-model", "TASK_ID": "private-task",
                    "OPENAI_API_KEY": "fixture-key", "OPENAI_BASE_URL": "https://inference.invalid/v1",
                }
                (run / "env").write_text("".join(f"export {key}={shlex.quote(value)}\n" for key, value in environment.items()))
                process_env = {key: value for key, value in os.environ.items() if key not in {"BASH_ENV", "ENV"}}
                result = subprocess.run(["bash", str(DRIVER), str(run), "agent"], env=process_env,
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                arguments = json.loads((run / "invocation.json").read_text())
                for flag, expected in (("--workspace", run / "workspace"), ("--prepared", run / "prepared"), ("--logs", run / "logs")):
                    self.assertEqual(arguments[arguments.index(flag) + 1], str(expected))
                self.assertIn("entry=" + str(run / "cli-entry"), arguments)
                self.assertIn("cli=" + str(source), arguments)
                entry = (run / "cli-entry" / cli).read_text()
                self.assertIn("/agent-tools/cli/" + relative, entry)
                self.assertNotIn(str(root), entry)
                if relative.endswith(".js"):
                    self.assertIn("/agent-tools/node/bin/node", entry)
                self.assertTrue((run / "logs/agent/sessions/debug").is_dir())
                if kind == "codex":
                    self.assertTrue((run / "logs/agent/codex-sessions/trace.json").is_file())
                self.assertFalse((run / "env").exists())
                self.assertEqual((run / "agent.exit").read_text(), "0\n")


if __name__ == "__main__":
    unittest.main()
