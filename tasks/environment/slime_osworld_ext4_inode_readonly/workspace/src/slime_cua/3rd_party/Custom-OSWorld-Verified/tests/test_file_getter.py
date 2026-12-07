from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace


_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "desktop_env"
    / "evaluators"
    / "getters"
    / "file.py"
)
_SPEC = importlib.util.spec_from_file_location("osworld_file_getter", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
get_local_file = _MODULE.get_local_file


def test_get_local_file_resolves_fixture_relative_to_repository(tmp_path) -> None:
    relative = (
        "evaluation_examples/examples/multi_apps/"
        "7f35355e-02a6-45b5-b140-f0be698bcf85_result_gold.txt"
    )
    result = get_local_file(SimpleNamespace(cache_dir=str(tmp_path)), {"path": relative})

    assert result == str(tmp_path / Path(relative).name)
    assert Path(result).read_text(encoding="utf-8").strip() == "25.27"
