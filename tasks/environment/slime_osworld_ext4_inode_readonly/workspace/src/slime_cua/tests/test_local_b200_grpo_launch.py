from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts/polar/check_local_b200_grpo_safety.sh"
SMOKE_GATE = ROOT / "scripts/polar/check_concurrent_sft_smoke_safety.sh"


def _fake_nvidia_smi(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "nvidia-smi"
    # Use Python rather than a shell shebang.  The test runner's BASH_ENV GPU
    # accounting hook itself calls nvidia-smi for every bash process, which
    # would recursively invoke a fake shell implementation placed on PATH.
    script.write_text(
        """#!/usr/bin/python3
import os
import sys

args = sys.argv[1:]
raw = " ".join(args)
if "--query-gpu=index,name,uuid" in raw:
    for i in range(8):
        print(f"{i}, NVIDIA B200, GPU-test-{i}")
elif "--query-compute-apps=" in raw:
    gpu = args[args.index("-i") + 1] if "-i" in args else "unknown"
    mapping = dict(
        item.split(":", 1)
        for item in os.environ.get("FAKE_SFT_PID_MAP", "").split(",")
        if item
    )
    if gpu in mapping:
        print(f"{mapping[gpu]}, python, 94000")
    elif os.environ.get("FAKE_BUSY_GPU") == gpu:
        print("4242, python, 90000")
elif "--query-gpu=memory.free" in raw:
    print(os.environ.get("FAKE_FREE_MIB", "89000"))
elif "topo -m" in raw:
    pass
elif "-q -d COMPUTE" in raw:
    # Benign test-runner accounting probe.
    pass
else:
    print(f"unsupported fake nvidia-smi args: {raw}", file=sys.stderr)
    raise SystemExit(9)
""",
        encoding="utf-8",
    )
    script.chmod(0o755)
    uuid_file = tmp_path / "uuids.txt"
    uuid_file.write_text("".join(f"{i} GPU-test-{i}\n" for i in range(8)), encoding="utf-8")
    return bin_dir, uuid_file


def _run_gate(tmp_path: Path, **updates: str) -> subprocess.CompletedProcess[str]:
    bin_dir, uuid_file = _fake_nvidia_smi(tmp_path)
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env['PATH']}",
            "LOCAL_B200_UUID_FILE": str(uuid_file),
            "LOCAL_ACTOR_GPUS": "0,1,2,3,4,5",
            "LOCAL_INFERENCE_GPUS": "6,7",
            "ROLLOUT_EXTERNAL_ENGINE_ADDRS": "127.0.0.1:30001 127.0.0.1:30002",
        }
    )
    env.update(updates)
    return subprocess.run([str(GATE), "all-idle"], env=env, text=True, capture_output=True)


def test_local_gate_accepts_only_idle_pinned_local_layout(tmp_path: Path) -> None:
    result = _run_gate(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "safety gate passed" in result.stdout


def test_local_gate_has_no_busy_gpu_bypass(tmp_path: Path) -> None:
    result = _run_gate(tmp_path, FAKE_BUSY_GPU="3", ALLOW_BUSY_GPU="1")
    assert result.returncode == 4
    assert "REFUSING TO START" in result.stderr


def _run_smoke_gate(tmp_path: Path, **updates: str) -> subprocess.CompletedProcess[str]:
    bin_dir, uuid_file = _fake_nvidia_smi(tmp_path)
    pid_map = ",".join(f"{i}:{4200 + i}" for i in range(8))
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env['PATH']}",
            "LOCAL_B200_UUID_FILE": str(uuid_file),
            "LOCAL_ACTOR_GPUS": "2",
            "LOCAL_INFERENCE_GPUS": "7",
            "ROLLOUT_EXTERNAL_ENGINE_ADDRS": "127.0.0.1:30002",
            "SFT_GPU_PID_MAP": pid_map,
            "FAKE_SFT_PID_MAP": pid_map,
            "CONCURRENT_SFT_SMOKE_ACK": "I_ACCEPT_SFT_SLOWDOWN_AND_NONZERO_FAILURE_RISK",
        }
    )
    env.update(updates)
    return subprocess.run([str(SMOKE_GATE), "both"], env=env, text=True, capture_output=True)


def test_concurrent_smoke_gate_requires_exact_ack(tmp_path: Path) -> None:
    result = _run_smoke_gate(tmp_path, CONCURRENT_SFT_SMOKE_ACK="YES")
    assert result.returncode == 64


def test_concurrent_smoke_gate_accepts_exact_sft_pid_map_and_headroom(tmp_path: Path) -> None:
    result = _run_smoke_gate(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "concurrent SFT smoke gate passed" in result.stdout


def test_concurrent_smoke_gate_rejects_low_headroom(tmp_path: Path) -> None:
    result = _run_smoke_gate(tmp_path, FAKE_FREE_MIB="49000")
    assert result.returncode == 5
    assert "need at least" in result.stderr


def test_local_gate_rejects_remote_inference_address(tmp_path: Path) -> None:
    result = _run_gate(
        tmp_path,
        ROLLOUT_EXTERNAL_ENGINE_ADDRS="127.0.0.1:30001 192.0.2.6:30001",
    )
    assert result.returncode != 0
    assert "remote GPU inference is forbidden" in result.stderr


def test_training_launcher_never_stops_an_unowned_ray_cluster() -> None:
    launcher = (ROOT / "scripts/polar/run_osworld_slime_grpo.sh").read_text(encoding="utf-8")
    assert "ray stop" not in "\n".join(
        line for line in launcher.splitlines() if not line.lstrip().startswith("#")
    )
    assert '--temp-dir "${RAY_TMPDIR}"' in launcher
    assert '--min-worker-port "${RAY_MIN_WORKER_PORT}"' in launcher
    assert '"${RAY_BIN}" job submit --address="${RAY_DASHBOARD_ADDRESS}"' in launcher


def test_training_launcher_preserves_explicitly_empty_gateway_control_url() -> None:
    launcher = (ROOT / "scripts/polar/run_osworld_slime_grpo.sh").read_text(encoding="utf-8")
    assert 'POLAR_GATEWAY_URL="${POLAR_GATEWAY_URL-http://127.0.0.1:8100}"' in launcher
    assert 'POLAR_GATEWAY_URL="${POLAR_GATEWAY_URL:-http://127.0.0.1:8100}"' not in launcher


def test_grpo_launcher_does_not_double_whiten_and_supports_tis() -> None:
    launcher = (ROOT / "scripts/polar/run_osworld_slime_grpo.sh").read_text(
        encoding="utf-8"
    )
    command_tail = launcher[launcher.index('cd "${SLIME_DIR}"') :]
    assert "--normalize-advantages \\\n" not in command_tail
    assert 'if [[ "${NORMALIZE_ADVANTAGES:-0}" == "1" ]]' in launcher
    assert 'if [[ "${USE_TIS:-0}" == "1" ]]' in launcher
    assert '--tis-clip-low "${TIS_CLIP_LOW:-0}"' in launcher
    assert '--tis-clip "${TIS_CLIP:-2}"' in launcher
    assert '"${ALGORITHM_EXTRA_ARGS[@]}"' in command_tail


def test_grpo_launcher_exposes_opt_in_post_update_cache_release() -> None:
    launcher = (ROOT / "scripts/polar/run_osworld_slime_grpo.sh").read_text(
        encoding="utf-8"
    )
    assert 'EMPTY_UNUSED_MEMORY_LEVEL="${EMPTY_UNUSED_MEMORY_LEVEL:-0}"' in launcher
    assert '--empty-unused-memory-level "${EMPTY_UNUSED_MEMORY_LEVEL}"' in launcher
    assert '"${MEMORY_EXTRA_ARGS[@]}"' in launcher

    four_node = (
        ROOT / "scripts/polar/run_four_node_scalecua_frontier_grpo.sh"
    ).read_text(encoding="utf-8")
    assert 'EMPTY_UNUSED_MEMORY_LEVEL="${EMPTY_UNUSED_MEMORY_LEVEL:-1}"' in four_node
    assert (
        'SAVE_DIR="${SAVE_DIR:-/workspace/runs/'
        'scalecua-frontier-grpo-4n-b16-g8-1000-20260903/checkpoints}"'
        in four_node
    )
    assert 'SAVE_INTERVAL="${SAVE_INTERVAL:-5}"' in four_node
    assert '"${SCALECUA_SFT_COLOCATION:-0}" == 1' in four_node
    assert 'check_local_b200_grpo_safety.sh" actor-idle' in four_node

    ov2_fleet = (ROOT / "scripts/polar/start_four_node_scalecua_ov2.sh").read_text(
        encoding="utf-8"
    )
    assert 'SCALECUA_SFT_COLOCATION="${SCALECUA_SFT_COLOCATION:-0}"' in ov2_fleet
    assert 'unset SFT_GPU_PID_MAP CONCURRENT_SFT_SMOKE_ACK' in ov2_fleet
    assert 'OVERRIDE_OPT_PARAM_SCHEDULER="${OVERRIDE_OPT_PARAM_SCHEDULER:-1}"' in four_node
    assert "--override-opt_param-scheduler" in launcher


def test_mage_config_can_fail_closed_on_any_policy_staleness() -> None:
    template = (ROOT / "configs/polar/osworld_mage_hybrid_slime_grpo.yaml").read_text(
        encoding="utf-8"
    )
    launcher = (ROOT / "scripts/polar/run_osworld_slime_grpo.sh").read_text(
        encoding="utf-8"
    )
    assert "polar_max_off_policy_steps: ${POLAR_MAX_OFF_POLICY_STEPS}" in template
    assert "${POLAR_MAX_OFF_POLICY_STEPS}" in launcher


def test_instrumented_launcher_defaults_to_lightweight_jsonl_not_tensor_dumps() -> None:
    launcher = (ROOT / "scripts/polar/run_osworld_slime_grpo.sh").read_text(encoding="utf-8")
    assert 'SLIME_CUA_LIGHT_DEBUG_JSONL="${RUN_ROOT}/grpo-lightweight.jsonl"' in launcher
    assert '\\"SLIME_CUA_LIGHT_DEBUG_JSONL\\"' in launcher
    assert 'ENABLE_LARGE_DEBUG_DUMPS:-0' in launcher
    assert 'DEBUG_DUMP_ARGS+=(--dump-details "${DUMP_DETAILS}")' in launcher

    async_runner = (ROOT / "scripts/polar/run_local_b200_async_ov2_grpo.sh").read_text(
        encoding="utf-8"
    )
    assert "export ENABLE_LARGE_DEBUG_DUMPS=0" in async_runner
    assert "unset DUMP_DETAILS" in async_runner
    assert "grpo-lightweight.jsonl" in async_runner


def test_mage_launcher_defaults_to_current_local_b200s() -> None:
    launcher = (ROOT / "scripts/polar/run_mage_hybrid_nogdrive_slime_grpo.sh").read_text(
        encoding="utf-8"
    )
    assert "192.0.2.6:30001" not in launcher
    assert "127.0.0.1:30001 127.0.0.1:30002" in launcher
    assert 'LOCAL_ACTOR_GPUS:-0,1,2,3,4,5' in launcher
    assert 'LOCAL_INFERENCE_GPUS:-6,7' in launcher
    assert "check_local_b200_grpo_safety.sh\" actor-idle" in launcher
    assert 'B200_CPU_TOPOLOGY_CONFIRMED:-' in launcher
    assert 'B200_CPU_TOPOLOGY_CONFIRMED=YES' in launcher
    assert "NCCL_COMPAT_LIB_DIR" in launcher
    assert "EXPECTED_NCCL_RUNTIME_VERSION" in launcher
    assert "EXPECTED_PROMPT_SHA256=dacf7ba50fb57fbe630b3b06f8ad3d3b50dc56c0c0667a4db0647fa147a6f3ba" in launcher
    assert "canonical no-GDrive prompt set verified: 361 unique tasks" in launcher
    env_example = (ROOT / "configs/polar/local_b200_grpo.env.example").read_text(
        encoding="utf-8"
    )
    assert "SGLANG_CONTEXT_LENGTH=65536" in env_example
    assert "SGLANG_MEM_FRACTION_STATIC=0.82" in env_example
    assert "POLAR_REQUEST_TIMEOUT=120" in env_example
    assert "POLAR_QUIESCE_TIMEOUT=3600" in env_example
    ray_root = "/workspace/ray"
    assert f"RAY_TMPDIR={ray_root}" in env_example
    worst_case_socket = (
        f"{ray_root}/session_2026-09-01_23-59-59_999999_4194304/sockets/plasma_store"
    )
    assert len(worst_case_socket) <= 107
    entrypoint = (ROOT / "scripts/polar/launch_local_b200_mage_hybrid_grpo.sh").read_text(
        encoding="utf-8"
    )
    assert 'node.get("dispatch_reservations", 0)' in entrypoint


def test_sixteen_cpu_topology_uses_relay_not_a_gpu_private_ip() -> None:
    topology = (ROOT / "configs/polar/osworld_aml_topology_16x8_relay.yaml").read_text(
        encoding="utf-8"
    )
    assert topology.count('base_url: "http://127.0.0.1:18100"') == 16
    assert "10.0." not in topology


def test_mage_task_payload_uses_compact_cpu_side_task_path() -> None:
    template = (ROOT / "configs/polar/osworld_mage_hybrid_slime_grpo.yaml").read_text(
        encoding="utf-8"
    )
    assert "task_config_path:" in template
    assert 'task_config: "{sample.metadata.task_config}"' not in template


def test_local_b200_relay_names_are_dedicated() -> None:
    local = (ROOT / "configs/polar/local_b200_relay_ports.env").read_text(encoding="utf-8")
    shared = (ROOT / "configs/polar/osworld_relay_ports.env").read_text(encoding="utf-8")
    assert "slime-cua-b200-grpo-sglang-inf" in local
    assert "slime-cua-b200-grpo-rollout-ctl" in local
    assert "AZBRIDGE_INSTANCE_NAME=b200-grpo" in local
    assert "slime-cua-b200-grpo-sglang-inf" not in shared
    assert "slime-cua-b200-grpo-rollout-ctl" not in shared
    for name in ["start_gpu_relays.sh", "start_cpu_relays.sh", "start_cpu_sglang_relay.sh"]:
        launcher = (ROOT / "scripts/relay" / name).read_text(encoding="utf-8")
        assert 'SUFFIX="${INSTANCE:+_${INSTANCE}}"' in launcher


def test_owned_cleanup_recognizes_sglang_runtime_process_title() -> None:
    cleanup = (ROOT / "scripts/polar/stop_owned_local_b200_grpo_services.sh").read_text(
        encoding="utf-8"
    )
    assert "sglang::http_server/tokenizer_manager" in cleanup
    assert '[[ "${pgid}" = "${pid}" && "${sid}" = "${pid}" ]]' in cleanup


def test_ov2_restart_probe_ignores_only_time_wait_sockets() -> None:
    launcher = (ROOT / "scripts/polar/start_local_b200_ov2_workers.sh").read_text(
        encoding="utf-8"
    )
    assert "setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)" in launcher
    assert "s.bind((sys.argv[1], int(sys.argv[2])))" in launcher
    assert 'TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"' in launcher
    assert 'TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"' in launcher


def test_owned_cleanup_treats_persistent_zombie_pid_as_stale(tmp_path: Path) -> None:
    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import subprocess,time; "
                "p=subprocess.Popen(['/bin/true']); print(p.pid,flush=True); time.sleep(60)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert parent.stdout is not None
        zombie_pid = int(parent.stdout.readline())
        for _ in range(100):
            state = subprocess.run(
                ["ps", "-o", "stat=", "-p", str(zombie_pid)],
                text=True,
                capture_output=True,
            ).stdout.strip()
            if state.startswith("Z"):
                break
            time.sleep(0.01)
        assert state.startswith("Z")

        pid_dir = tmp_path / "pids" / "ov2"
        pid_dir.mkdir(parents=True)
        pid_file = pid_dir / "worker-30002.pid"
        pid_file.write_text(f"{zombie_pid}\n", encoding="utf-8")
        env_file = tmp_path / "runtime.env"
        env_file.write_text(f"export GRPO_LOCAL_ROOT={tmp_path}\n", encoding="utf-8")

        result = subprocess.run(
            [str(ROOT / "scripts/polar/stop_owned_local_b200_grpo_services.sh"), str(env_file)],
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        assert not pid_file.exists()
    finally:
        parent.terminate()
        parent.wait(timeout=5)


def test_gateway_activation_probe_is_cpu_only_and_all_idle_gated() -> None:
    start = (ROOT / "scripts/polar/start_local_b200_gateway_activation_probe.sh").read_text(
        encoding="utf-8"
    )
    stop = (ROOT / "scripts/polar/stop_local_b200_gateway_activation_probe.sh").read_text(
        encoding="utf-8"
    )
    gate = 'check_local_b200_grpo_safety.sh" all-idle'
    assert gate in start
    assert start.index(gate) < start.index("start_gpu_relays.sh")
    assert "sglang.launch_server" not in start
    assert "ray start" not in start
    assert "serve_b200_activation_health.py" in start
    assert "gpu_b200-grpo_azbridge.yml" in stop
    assert "pkill" not in stop


def test_background_production_wrapper_keeps_all_idle_gate_and_owned_session() -> None:
    wrapper = (
        ROOT / "scripts/polar/start_local_b200_mage_hybrid_grpo_background.sh"
    ).read_text(encoding="utf-8")
    gate = 'check_local_b200_grpo_safety.sh" all-idle'
    assert gate in wrapper
    assert wrapper.index(gate) < wrapper.index("nohup setsid")
    assert "B200_CPU_TOPOLOGY_CONFIRMED" in wrapper
    assert "trainer-launch.pid" in wrapper
    assert "ray stop" not in wrapper
    cleanup = (
        ROOT / "scripts/polar/stop_local_b200_mage_hybrid_grpo_background.sh"
    ).read_text(encoding="utf-8")
    active_cleanup = "\n".join(
        line for line in cleanup.splitlines() if not line.lstrip().startswith("#")
    )
    assert "trainer-launch.pid" in cleanup
    assert "kill -TERM" in cleanup
    assert "pkill" not in active_cleanup
    assert "ray stop" not in active_cleanup


def test_async_runner_does_not_restore_batch_boundary_quiesce() -> None:
    runner = (ROOT / "scripts/polar/run_local_b200_async_ov2_grpo.sh").read_text(
        encoding="utf-8"
    )
    assert (
        'POLAR_QUIESCE_BEFORE_TRAIN="${POLAR_QUIESCE_BEFORE_TRAIN:-false}"'
        in runner
    )
    assert "export POLAR_QUIESCE_BEFORE_TRAIN=true" not in runner
