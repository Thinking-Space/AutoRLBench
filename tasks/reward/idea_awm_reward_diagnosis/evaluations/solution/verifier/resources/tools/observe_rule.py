#!/usr/bin/env python3
"""Untrusted completion-rule invocation; emits its raw return value only."""
import contextlib
import io
import json
import sys
from pathlib import Path


def main():
    inputs = json.load(sys.stdin)
    namespace = {}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(compile(Path("candidate.py").read_text(), "<candidate>", "exec"), namespace)
        function = namespace.get("verify_task_completion")
        if not callable(function):
            raise ValueError("rule does not define verify_task_completion")
        result = function("initial.db", "final.db", inputs["final_answer"])
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
