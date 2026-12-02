"""Public worker entry point; contains no grading labels or success criteria."""
from pathlib import Path
import os
import shutil
import subprocess
import sys


def main():
    # Preparation history is removed before the agent runs. Recreate a single local
    # baseline from verified public files solely for the candidate's patch/reset API.
    root = Path("/tmp/corpus-repos")
    root.mkdir()
    environment = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null",
                       GIT_AUTHOR_NAME="snapshot", GIT_AUTHOR_EMAIL="snapshot@localhost",
                       GIT_COMMITTER_NAME="snapshot", GIT_COMMITTER_EMAIL="snapshot@localhost")
    for source in sorted(Path("/workspace/corpus/repos").iterdir()):
        target = root / source.name
        shutil.copytree(source, target)
        for command in (["git", "init", "-q"], ["git", "add", "-A"],
                        ["git", "commit", "-qm", "public snapshot"]):
            subprocess.run(command, cwd=target, env=environment, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    os.execve(sys.executable, [sys.executable, "-B", "/workspace/scripts/regrade_run.py",
              "--manifest", "/inputs/corpus/manifest.jsonl", "--records", "/inputs/corpus/records.jsonl",
              "--out", "/outputs", "--scratch", "/tmp/regrade-scratch", *sys.argv[1:]], environment)


if __name__ == "__main__":
    main()
