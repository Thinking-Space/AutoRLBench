from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from slime_cua.polar.osworld_runtime import (
    _SCALECUA_BOOKMARK_ACTIVE_GETTER,
    _SCALECUA_SORTED_ASCENDING_METRIC,
    _patch_scalecua_public_getters,
    _patch_python_pptx_strikethrough,
    _patch_python_docx_line_spacing,
    _patch_python_controller_run_command,
    _register_osworld_judge_functions,
)


def _write_package(root: Path, name: str, body: str) -> None:
    package = root / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(body, encoding="utf-8")


def test_registers_external_judges_and_patches_numeric_sort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_package(
        tmp_path,
        "verigen_getters",
        "def get_generated(*args): return 7\n__all__ = ['get_generated']\n",
    )
    _write_package(
        tmp_path,
        "verigen_metrics",
        (
            f"def {_SCALECUA_SORTED_ASCENDING_METRIC}(result, expected, **options):\n"
            "    return result['values'] == expected['expected_sorted']\n"
            f"__all__ = ['{_SCALECUA_SORTED_ASCENDING_METRIC}']\n"
        ),
    )

    getters = SimpleNamespace(stock_getter=object())
    metrics = SimpleNamespace(stock_metric=object())
    desktop_env = ModuleType("desktop_env")
    evaluators = ModuleType("desktop_env.evaluators")
    evaluators.getters = getters
    evaluators.metrics = metrics
    monkeypatch.setitem(sys.modules, "desktop_env", desktop_env)
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators", evaluators)
    monkeypatch.delitem(sys.modules, "verigen_getters", raising=False)
    monkeypatch.delitem(sys.modules, "verigen_metrics", raising=False)

    counts = _register_osworld_judge_functions(tmp_path)

    assert counts == {"verigen_getters": 1, "verigen_metrics": 1}
    assert getters.stock_getter is not None
    assert getters.get_generated() == 7
    patched = getattr(metrics, _SCALECUA_SORTED_ASCENDING_METRIC)
    assert patched(
        {"values": ["2", "3.5"]},
        {"expected_sorted": [2, 3.5]},
    )


def test_external_judge_bundle_is_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="judge-functions package"):
        _register_osworld_judge_functions(tmp_path)


def test_external_judges_do_not_replace_stock_osworld_symbols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_package(
        tmp_path,
        "verigen_getters",
        (
            "def get_vm_file(*args): return 'generated'\n"
            "def get_generated(*args): return 'generated-only'\n"
            "__all__ = ['get_vm_file', 'get_generated']\n"
        ),
    )
    _write_package(
        tmp_path,
        "verigen_metrics",
        "def metric_generated(*args): return 1\n__all__ = ['metric_generated']\n",
    )

    def stock_get_vm_file(*args):
        return "stock"

    stock_get_vm_file.__module__ = "desktop_env.evaluators.getters"
    getters = SimpleNamespace(get_vm_file=stock_get_vm_file)
    metrics = SimpleNamespace()
    desktop_env = ModuleType("desktop_env")
    evaluators = ModuleType("desktop_env.evaluators")
    evaluators.getters = getters
    evaluators.metrics = metrics
    monkeypatch.setitem(sys.modules, "desktop_env", desktop_env)
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators", evaluators)
    monkeypatch.delitem(sys.modules, "verigen_getters", raising=False)
    monkeypatch.delitem(sys.modules, "verigen_metrics", raising=False)

    counts = _register_osworld_judge_functions(tmp_path)

    assert counts["verigen_getters"] == 1
    assert getters.get_vm_file() == "stock"
    assert getters.get_generated() == "generated-only"


def test_patches_generated_bookmark_active_getter_to_use_stock_getters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = ModuleType("verigen_getters")
    setattr(module, _SCALECUA_BOOKMARK_ACTIVE_GETTER, lambda env, config: None)
    chrome = ModuleType("desktop_env.evaluators.getters.chrome")
    chrome.get_bookmarks = lambda env, config: {
        "bookmark_bar": {"children": [{"url": "https://bookmark.example"}]}
    }
    chrome.get_active_url_from_accessTree = (
        lambda env, config: "https://active.example"
    )
    monkeypatch.setitem(
        sys.modules,
        "desktop_env.evaluators.getters.chrome",
        chrome,
    )

    _patch_scalecua_public_getters(module)
    result = getattr(module, _SCALECUA_BOOKMARK_ACTIVE_GETTER)(object(), {})

    assert result == {
        "bookmark_urls": ["https://bookmark.example"],
        "active_url": "https://active.example",
    }


def test_patches_python_pptx_strikethrough_property(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Font:
        def __init__(self, strike):
            self._rPr = {"strike": strike}

    pptx = ModuleType("pptx")
    pptx_text = ModuleType("pptx.text")
    pptx_text_text = ModuleType("pptx.text.text")
    pptx_text_text.Font = Font
    monkeypatch.setitem(sys.modules, "pptx", pptx)
    monkeypatch.setitem(sys.modules, "pptx.text", pptx_text)
    monkeypatch.setitem(sys.modules, "pptx.text.text", pptx_text_text)

    _patch_python_pptx_strikethrough()

    assert Font("sngStrike").strikethrough is True
    assert Font("dblStrike").strikethrough is True
    assert Font("noStrike").strikethrough is False
    assert Font(None).strikethrough is False


def test_patches_python_docx_line_spacing_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class LineSpacing:
        ONE_POINT_FIVE = object()

    docx = ModuleType("docx")
    docx_enum = ModuleType("docx.enum")
    docx_enum_text = ModuleType("docx.enum.text")
    docx_enum_text.WD_LINE_SPACING = LineSpacing
    monkeypatch.setitem(sys.modules, "docx", docx)
    monkeypatch.setitem(sys.modules, "docx.enum", docx_enum)
    monkeypatch.setitem(sys.modules, "docx.enum.text", docx_enum_text)

    _patch_python_docx_line_spacing()

    assert LineSpacing.ONE_POINT_FIVE_LINES is LineSpacing.ONE_POINT_FIVE


def test_patches_python_controller_run_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PythonController:
        def run_bash_script(self, script, timeout):
            return {"script": script, "timeout": timeout}

    desktop_env = ModuleType("desktop_env")
    controllers = ModuleType("desktop_env.controllers")
    python_module = ModuleType("desktop_env.controllers.python")
    python_module.PythonController = PythonController
    monkeypatch.setitem(sys.modules, "desktop_env", desktop_env)
    monkeypatch.setitem(sys.modules, "desktop_env.controllers", controllers)
    monkeypatch.setitem(sys.modules, "desktop_env.controllers.python", python_module)

    _patch_python_controller_run_command()

    result = PythonController().run_command(["gsettings", "get", "schema", "key"])
    assert result == {
        "script": "gsettings get schema key",
        "timeout": 30,
    }
