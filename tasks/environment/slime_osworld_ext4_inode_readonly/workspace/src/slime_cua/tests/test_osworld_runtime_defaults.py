"""CPU-only actual runtime-loop tests; no guest, HTTP, model or GPU execution."""
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

from slime_cua.polar import osworld_runtime as module

BAD = '<think>bad</think>\nAction: inspect\n<tool_call>{broken'
GOOD = '<think>inspect</think>\nAction: run true\n<tool_call>{"name":"bash","arguments":{"command":"true"}}</tool_call>'


def run_loop(tmp_path, monkeypatch, predictions, *, kwargs=None, env=None, parser=None):
    seen = SimpleNamespace(init=None, binds=[], predictions=0, timeouts=[], metadata=[],
                           history_before=[], computer_actions=[])

    class Agent:
        def __init__(self, **kw):
            seen.init = kw
            seen.agent = self
            self.responses = []
            self.tool_names = []
            self.last_parsed_tool_name = None

        def reset(self, logger):
            pass

        def bootstrap_guest(self, environment, **kw):
            return {}

        def predict(self, instruction, observation):
            seen.history_before.append(list(self.responses))
            response, actions = predictions[min(seen.predictions, len(predictions) - 1)]
            if parser is not None:
                _, actions = parser.parse_response(response)
            seen.predictions += 1
            self.last_parsed_tool_name = ("bash" if actions and isinstance(actions[0], dict)
                                          else "computer_use" if actions else None)
            self.responses.append(response)
            self.tool_names.append(self.last_parsed_tool_name)
            return response, actions

        def execute_bash_actions(self, controller, actions, *, timeout):
            seen.timeouts.append(timeout)
            return [{"status": "success", "returncode": 0, "output": ""} for _ in actions]

    package = ModuleType("mm_agents")
    package.__path__ = []
    agent_module = ModuleType("mm_agents.mage_hybrid_agent")
    agent_module.MAGEHybridAgent = Agent
    monkeypatch.setitem(sys.modules, "mm_agents", package)
    monkeypatch.setitem(sys.modules, "mm_agents.mage_hybrid_agent", agent_module)
    gui_module = ModuleType("mm_agents.mage_gui_agent")
    gui_module.MAGEGUIAgent = Agent
    gui_module.MAX_TOOL_CALLS = 15
    monkeypatch.setitem(sys.modules, "mm_agents.mage_gui_agent", gui_module)
    monkeypatch.setattr(module, "_bind_openai_credentials", lambda agent, **kw: seen.binds.append(kw))
    monkeypatch.setattr(module, "_screenshot_ok", lambda obs: True)
    monkeypatch.setattr(module, "_write_screenshot", lambda *a, **kw: None)
    def metadata_update(agent, metadata, **kw):
        # The real transport merges identity-bound patches into a completion.
        if "format_step_index" in metadata:
            seen.metadata.append(dict(metadata))
        else:
            seen.metadata[-1].update(metadata)
    monkeypatch.setattr(module, "_attach_last_generate_metadata", metadata_update)
    monkeypatch.setattr(module, "_attach_last_generate_runtime_timing", lambda *a, **kw: None)
    runtime = object.__new__(module.OSWorldRuntime)
    runtime.kwargs = {"agent_type": "mage_hybrid", "max_steps": 1, "initial_wait_seconds": 0,
                      **(kwargs or {})}
    runtime.task_config = {"id": "test-task", "instruction": "inspect"}
    runtime.session_id = "test-session"
    runtime.session_dir = tmp_path
    runtime.artifacts_dir = tmp_path / "artifacts"
    runtime._cancel_event = threading.Event()
    runtime._ensure_osworld_on_path = lambda: None
    runtime._check_agent_deadline = lambda: None
    runtime._current_agent_deadline = lambda: None
    def step(action, *_args, **_kwargs):
        seen.computer_actions.append(action)
        return {"screenshot": b"unused"}, 0.0, action in ("DONE", "FAIL"), {}

    runtime.env_obj = SimpleNamespace(
        step=step,
        reset=lambda **kw: None, _get_obs=lambda: {"screenshot": b"unused"},
        controller=object(), _step_no=0, action_history=[], is_environment_used=False,
    )
    summary = runtime._run_agent_loop_sync(env or {})
    return seen, runtime, summary


def test_restored_default_exhausts_after_three_total_attempts(tmp_path, monkeypatch):
    seen, runtime, summary = run_loop(tmp_path, monkeypatch, [(BAD, [])])
    assert runtime._response_retry_budget == 2
    assert seen.predictions == 3
    assert summary["end_reason"] == "format_error"
    assert summary["format_error_resamples"] == 2
    assert summary["format_error_recovered_steps"] == 0
    assert [m["format_attempt_index"] for m in seen.metadata] == [0, 1, 2]
    assert all(m["format_error_discarded"] is True for m in seen.metadata[:2])
    assert all(m["format_error_exhausted"] is False for m in seen.metadata[:2])
    assert seen.metadata[2]["format_error_exhausted"] is True
    assert seen.metadata[2]["format_error_discarded"] is False
    assert not seen.timeouts
    # These are separate retry budgets and must not be changed by this request.
    assert seen.binds[0]["generate_max_retries"] == 2
    assert runtime._obs_max_retries == 3


@pytest.mark.parametrize("env", [{}, {"SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES": ""},
                                  {"SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES": "  "}])
def test_unspecified_or_none_retry_budget_restores_two_retries(tmp_path, monkeypatch, env):
    seen, runtime, _ = run_loop(tmp_path, monkeypatch, [(BAD, [])],
                                kwargs={"empty_action_retries": None}, env=env)
    assert runtime._response_retry_budget == 2 and seen.predictions == 3


@pytest.mark.parametrize("override,expected", [(None, 180), (60, 60), (300, 300)])
def test_bash_timeout_default_and_explicit_override_reach_both_calls(tmp_path, monkeypatch, override, expected):
    kw = {} if override is None else {"bash_timeout_seconds": override}
    actions = [{"action_type": "bash", "command": "true"}]
    seen, _, summary = run_loop(tmp_path, monkeypatch, [(GOOD, actions)], kwargs=kw)
    assert seen.init["bash_timeout"] == expected
    assert seen.timeouts == [expected]
    assert summary["end_reason"] == "max_steps"


def test_explicit_zero_overrides_nonzero_runtime_budget(tmp_path, monkeypatch):
    seen, runtime, _ = run_loop(tmp_path, monkeypatch, [(BAD, [])],
        kwargs={"empty_action_retries": 2}, env={"SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES": "0"})
    assert runtime._response_retry_budget == 0 and seen.predictions == 1


@pytest.mark.parametrize("env,kwargs", [({}, {"empty_action_retries": 1}),
    ({"SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES": "1"}, {"empty_action_retries": 0})])
def test_explicit_retry_opt_in_still_recovers(tmp_path, monkeypatch, env, kwargs):
    actions = [{"action_type": "bash", "command": "true"}]
    seen, _, summary = run_loop(tmp_path, monkeypatch, [(BAD, []), (GOOD, actions)], kwargs=kwargs, env=env)
    assert seen.predictions == 2
    assert summary["format_error_resamples"] == 1
    assert summary["format_error_recovered_steps"] == 1
    assert seen.metadata[0]["format_error_discarded"] is True
    assert seen.metadata[1]["format_attempt_index"] == 1
    assert seen.timeouts == [180]


def test_explicit_zero_kwargs_still_fail_fast(tmp_path, monkeypatch):
    seen, runtime, summary = run_loop(
        tmp_path, monkeypatch, [(BAD, [])], kwargs={"empty_action_retries": 0})
    assert runtime._response_retry_budget == 0 and seen.predictions == 1
    assert summary["format_error_resamples"] == 0
    assert seen.metadata[0]["format_error_exhausted"] is True
    assert seen.metadata[0]["format_error_discarded"] is False


def test_default_can_recover_on_third_attempt_without_executing_bad_attempts(tmp_path, monkeypatch):
    actions = [{"action_type": "bash", "command": "true"}]
    seen, runtime, summary = run_loop(
        tmp_path, monkeypatch, [(BAD, []), (BAD, []), (GOOD, actions)])
    assert runtime._response_retry_budget == 2 and seen.predictions == 3
    assert summary["end_reason"] == "max_steps"
    assert summary["format_error_resamples"] == 2
    assert summary["format_error_recovered_steps"] == 1
    assert seen.timeouts == [180]
    assert [m["format_attempt_index"] for m in seen.metadata] == [0, 1, 2]
    assert all(m["format_error_discarded"] is True for m in seen.metadata[:2])
    assert seen.metadata[2]["format_broken"] is False
    assert seen.metadata[2]["format_error_exhausted"] is False


@pytest.mark.parametrize("response,status", [
    (GOOD.replace("<think>inspect</think>\n", ""), "bad_think_tags"),
    (GOOD.replace("Action: run true\n", ""), "missing_action_line"),
    (GOOD + "\n<tool_call>{broken}</tool_call>", "bad_tool_call_json"),
])
def test_nonempty_actions_are_never_executed_when_format_is_broken(
    tmp_path, monkeypatch, response, status,
):
    actions = [{"action_type": "bash", "command": "true"}]
    seen, runtime, summary = run_loop(tmp_path, monkeypatch, [(response, actions)])
    assert runtime._response_retry_budget == 2 and seen.predictions == 3
    assert all(m["format_broken"] is True for m in seen.metadata)
    assert all(m["format_parse_status"] == status for m in seen.metadata)
    assert all(m["format_action_count"] == 1 for m in seen.metadata)
    assert all(m["format_accepted_action_count"] == 0 for m in seen.metadata)
    assert summary["format_error_resamples"] == 2
    assert summary["end_reason"] == "format_error"
    assert not seen.timeouts and not runtime.env_obj.action_history
    assert seen.history_before == [[], [], []]


def test_valid_text_with_no_parsed_actions_is_parser_empty_and_retried(tmp_path, monkeypatch):
    seen, _, summary = run_loop(tmp_path, monkeypatch, [(GOOD, [])])
    assert seen.predictions == 3
    assert all(m["format_parse_status"] == "action_parse_error" for m in seen.metadata)
    assert all(m["format_broken"] is True for m in seen.metadata)
    assert summary["end_reason"] == "format_error"
    assert not seen.timeouts
