from slime_cua.polar.task_payload import build_polar_task_payload


def test_scalecua_new_id_is_used_as_unique_task_identity() -> None:
    payload = build_polar_task_payload(
        task_config={
            "id": "source-task",
            "new_id": "source-task_traj_verify_4",
            "instruction": "test",
        }
    )

    assert payload["task_id"] == "osworld-source-task_traj_verify_4"
    assert payload["metadata"]["osworld_task_id"] == "source-task_traj_verify_4"
    assert payload["metadata"]["osworld_source_task_id"] == "source-task"


def test_external_judge_path_is_forwarded_to_runtime() -> None:
    payload = build_polar_task_payload(
        task_config={"id": "task", "instruction": "test"},
        judge_functions_path_on_cpu="/workspace/data/evaluator/rl_tasks",
    )

    assert payload["runtime"]["kwargs"]["judge_functions_path"] == "/workspace/data/evaluator/rl_tasks"


def test_artifact_staging_can_be_disabled_for_large_evaluation() -> None:
    payload = build_polar_task_payload(
        task_config={"id": "task", "instruction": "test"},
        artifact_upload_enabled=False,
    )

    assert payload["runtime"]["kwargs"]["artifact_upload_enabled"] is False


def test_payload_uses_qwen3vl_thinking_and_polling_shape():
    task_config = {
        "id": "dummy-task",
        "instruction": "Do the task",
        "config": [],
        "evaluator": {"func": "infeasible", "result": [], "options": {}},
    }

    payload = build_polar_task_payload(
        task_config=task_config,
        max_steps=2,
        initial_wait_seconds=1,
        eval_wait_seconds=1,
    )

    assert payload["agent"]["model_name"] == "Qwen/Qwen3-VL-4B-Thinking"
    assert payload["runtime"]["import_path"] == (
        "slime_cua.polar.osworld_runtime:OSWorldRuntime"
    )
    assert payload["agent"]["import_path"] == (
        "slime_cua.polar.osworld_harness:OSWorldHarness"
    )
    assert payload["evaluator"]["strategy"] == (
        "slime_cua.polar.osworld_evaluator:OSWorldEvaluator"
    )
    assert payload["builder"]["strategy"] == (
        "slime_cua.polar.osworld_vlm_builder:OSWorldVLMBuilder"
    )
    assert "callback_url" not in payload
    assert payload["runtime"]["kwargs"]["task_config"]["id"] == "dummy-task"
    assert payload["agent"]["settings"]["max_tokens"] == 4096
    assert payload["runtime"]["kwargs"]["max_tokens"] == 4096
    assert payload["runtime"]["kwargs"]["thinking_budget"] == 4096
    assert payload["runtime"]["kwargs"]["enable_proxy"] is False
    assert payload["runtime"]["kwargs"]["path_to_vm"] == (
        "/workspace/assets/Ubuntu.qcow2"
    )
    assert payload["runtime"]["kwargs"]["osworld_repo"] == (
        "/workspace/src/slime_cua/3rd_party/Custom-OSWorld-Verified"
    )


def test_payload_can_enable_task_scoped_osworld_proxy():
    payload = build_polar_task_payload(
        task_config={"id": "proxy-task", "instruction": "Use the site"},
        enable_proxy=True,
    )

    assert payload["runtime"]["kwargs"]["enable_proxy"] is True


def test_payload_defaults_to_50_agent_steps():
    payload = build_polar_task_payload(
        task_config={"id": "default-step-task", "instruction": "Do it"},
    )

    assert payload["agent"]["settings"]["max_steps"] == 50
    assert payload["runtime"]["kwargs"]["max_steps"] == 50
