"""Independent synthetic CPU audit of real Slime loss bodies and the v3 bridge.

This is NOT a model forward, Ray job, GPU test, or live-training validation.
The bridge and postprocessor are imported normally. The loss functions below
are extracted unchanged from production source; only torch.compile decorators
are removed. The model-logprob producer and CP/DP=1 context are CPU substitutes.
Final division by the outer function's returned N models Megatron's global-token
normalization (including its existing max(mask_sum, 1) per-sample floor).

May be copied to repo/tests/test_budget_split_grpo_loss.py without path edits.
"""
from __future__ import annotations

import ast
import copy
import math
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_candidate = Path(__file__).resolve().parents[1]
_default_repo = _candidate if (_candidate / "slime/slime/backends/megatron_utils/loss.py").is_file() else Path("/workspace/src/slime_cua")
REPO = Path(os.environ.get("BUDGET_SPLIT_REPO", str(_default_repo)))
for path in [REPO / "tests", REPO / "src", REPO / "3rd_party/ProRL-Agent-Server/src", REPO / "slime"]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import pytest
import torch

from test_format_failure_policy import args as bridge_args, result as v1result, source
from test_terminal_turn_budget_policy import v2result
from slime_bridge import outcome as outcome_module
from slime_bridge.adapter import session_result_to_samples
from slime_bridge.outcome import POLICY, TERMINAL_TURN_POLICY, OutcomeContractError, sample_outcome
from slime_bridge.reward_post_process import post_process_rewards

P = "budget_split_grpo_v3"
torch.set_num_threads(1)


def convert(result, episode, policy=P, group=0):
    return session_result_to_samples(result, group, trajectory_index=episode, model_failure_policy=policy)


def arguments(policy=P, **kw):
    return bridge_args(polar_model_failure_policy=policy, normalize_advantages=False, **kw)


def normalized(values):
    """Independent FP32 sample-std reference; exact equality is intentional."""
    if len(values) <= 1 or all(x == values[0] for x in values):
        return torch.zeros(len(values), dtype=torch.float32)
    tensor = torch.tensor(values, dtype=torch.float32)
    return (tensor - tensor.mean()) / (tensor.std(correction=1) + 1e-6)


def cohort(policy=P, budget_raw=0.3, history_holes=True):
    # Deliberately unequal trace counts: the baseline must count four eligible
    # episodes, NOT their 61 traces; the excluded infrastructure episode has 3.
    results = [v2result(reward=1., i=0, n=2), v2result(reward=.3, i=1, n=5),
               v2result("model", reward=1., i=2, n=4),
               v2result(reward=budget_raw, i=3, n=50, budget=True),
               v2result("system", reward=1., i=4, n=3)]
    if history_holes:
        results[3].trajectory.traces[0].loss_mask = [1, 0, 0]
        results[3].trajectory.traces[1].loss_mask = [0, 0, 0]
    # Terminal native mask must win over the builder mask, without unmasking
    # the zero middle token. History must NOT use these native masks instead.
    results[3].trajectory.traces[-1].loss_mask = [0, 0, 0]
    samples = [sample for i, result in enumerate(results) for sample in convert(result, i, policy)]
    raw, advantages = post_process_rewards(arguments(policy), samples)
    return results, samples, raw, advantages


def index_of(sample):
    return int(sample.index), sample.metadata["polar"]["trace_index"]


def expected_advantage(sample):
    episode, trace = index_of(sample)
    if episode == 4:
        return 0.
    task = normalized([1., .3, -.2, 0.])
    terminal = normalized([1., .3, -.2, .5])
    return (terminal[3] if episode == 3 and trace == 49 else task[episode]).item()


def _load_body(namespace, relative, names):
    path = REPO / relative
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == set(names)
    for node in selected:
        node.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + selected,
                        type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)


@pytest.fixture(scope="module")
def loss_bodies():
    def no_second_whitening(*args, **kwargs):
        raise AssertionError("Second advantage whitening is forbidden")

    def logprobs_from_cpu_leaves(logits, *, response_lengths, **kwargs):
        # These leaves represent already-computed log-probabilities, not logits.
        assert logits.device.type == "cpu" and tuple(logits.shape) == (len(response_lengths), 3)
        return None, {"log_probs": list(logits.unbind()), "entropy": [torch.zeros_like(x) for x in logits.unbind()]}

    namespace = {"torch": torch,
        "mpu": SimpleNamespace(get_context_parallel_world_size=lambda: 1,
                               get_data_parallel_world_size=lambda **kwargs: 1,
                               is_pipeline_last_stage=lambda: True),
        "get_log_probs_and_entropy": logprobs_from_cpu_leaves,
        "_maybe_capture_log_probs": lambda *args: None,
        "distributed_masked_whiten": no_second_whitening}
    _load_body(namespace, "slime/slime/utils/ppo_utils.py",
               ["compute_policy_loss", "compute_approx_kl", "get_grpo_returns"])
    _load_body(namespace, "slime/slime/backends/megatron_utils/cp_utils.py", ["get_sum_of_sample_mean"])
    _load_body(namespace, "slime/slime/backends/megatron_utils/loss.py",
               ["get_rollout_top_p_logprob_kwargs", "compute_advantages_and_returns", "vanilla_tis_function",
                "policy_loss_function", "loss_function"])
    return namespace


def run_outer(functions, samples, advantages, *, recipe="ppo", kl=False, ratio=1.1, denominator=None):
    lp = torch.full((len(samples), 3), -.8, dtype=torch.float32, requires_grad=True)
    mask = torch.tensor([s.loss_mask for s in samples], dtype=torch.float32)
    a = SimpleNamespace(use_rollout_logprobs=recipe == "ppo", use_tis=recipe == "tis",
        get_mismatch_metrics=False, use_opsm=False, advantage_estimator="grpo", eps_clip=.2,
        eps_clip_high=.28, eps_clip_c=3. if recipe == "ppo" else None, tis_clip_low=0., tis_clip=2.,
        custom_tis_function_path=None, custom_pg_loss_reducer_function_path=None,
        calculate_per_token_loss=True, entropy_coef=0., use_kl_loss=kl,
        use_unbiased_kl=False, kl_loss_type="low_var_kl", kl_loss_coef=1e-4,
        kl_coef=0., normalize_advantages=False, custom_advantage_function_path=None, use_opd=False,
        rollout_top_p=1., loss_type="policy_loss", recompute_loss_function=False, allgather_cp=False)
    batch = {"response_lengths": [3] * len(samples), "total_lengths": [5] * len(samples),
        "unconcat_tokens": [torch.tensor(s.tokens) for s in samples], "loss_masks": list(mask.unbind()),
        "rollout_mask_sums": [row.sum() for row in mask], "rewards": list(advantages),
        "rollout_log_probs": list((lp.detach() - math.log(ratio)).unbind()),
        "ref_log_probs": [torch.full((3,), -.6) for _ in samples]}
    functions["compute_advantages_and_returns"](a, batch)
    # Exercise the real trainer expansion too: it must retain the bridge's
    # per-sample scalars rather than re-grouping or whitening them.
    expected = torch.tensor(advantages, dtype=torch.float32)[:, None].expand_as(lp)
    assert torch.equal(torch.stack(batch["advantages"]), expected)
    numerator, n, report = functions["loss_function"](a, batch, 1, len({s.index for s in samples}), lp)
    assert n.item() == sum(max(sum(s.loss_mask), 1) for s in samples)
    assert report["values"][0].item() == n.item()
    loss = numerator / (n if denominator is None else denominator)
    loss.backward()
    return SimpleNamespace(loss=loss.item(), gradient=lp.grad.detach().clone(), n=n.item(), mask=mask,
                           reports={key: val.item() for key, val in zip(report["keys"], report["values"][1:])})


def test_policy_export_and_dual_fp32_episode_baselines_with_raw_score_override():
    assert outcome_module.BUDGET_SPLIT_POLICY == P
    for score in [0., .3, 1.]:
        _, samples, raw, advantages = cohort(budget_raw=score)
        assert advantages == [expected_advantage(sample) for sample in samples]
        for sample, actual in zip(samples, advantages):
            episode, trace = index_of(sample)
            assert sample.metadata["polar"]["training_advantage"] == actual
            if episode == 3:
                o = sample_outcome(sample)
                assert o["training_reward"] == 0. and o["terminal_training_reward"] == .5
                assert o["terminal_trace_index"] == 49 and o["task_reward"] == score
                assert o["frontier_success"] == float(score > .8)
                assert sample.reward["score"] == score
        assert raw == [1.] * 2 + [.3] * 5 + [1.] * 4 + [score] * 50 + [1.] * 3
        terminal = advantages[11 + 49]
        task = advantages[11]
        assert terminal != .5 and terminal != pytest.approx(task + .5)
        assert terminal != pytest.approx(task + normalized([1., .3, -.2, .5])[3].item())


def test_budget_history_original_mask_terminal_native_mask_format_terminal_only():
    results, samples, _, _ = cohort()
    for sample in samples:
        episode, trace = index_of(sample)
        if episode == 3:
            expected = [1, 0, 1] if trace == 49 else results[3].trajectory.traces[trace].loss_mask
        elif episode == 2:
            expected = [1, 0, 1] if trace == 3 else [0, 0, 0]
        elif episode == 4:
            expected = [0, 0, 0]
        else:
            expected = [1, 0, 1]
        assert sample.loss_mask == expected
        assert sample.tokens == [1, 2, 3, 4, 5] and sample.rollout_log_probs == [-.3, 0., -.5]
    assert samples[11].loss_mask == [1, 0, 0]
    assert samples[12].loss_mask == [0, 0, 0]


@pytest.mark.parametrize("recipe", ["ppo", "tis"])
def test_actual_outer_pg_kl_share_restored_history_and_terminal_only_uses_other_baseline(loss_bodies, recipe):
    _, samples, _, advantages = cohort()
    pg = run_outer(loss_bodies, samples, advantages, recipe=recipe)
    kl = run_outer(loss_bodies, samples, [0.] * len(samples), recipe=recipe, kl=True)
    total = run_outer(loss_bodies, samples, advantages, recipe=recipe, kl=True)
    expected_pg = -torch.tensor(advantages)[:, None] * 1.1 * pg.mask / pg.n
    expected_kl = 1e-4 * (1. - math.exp(.2)) * pg.mask / pg.n
    torch.testing.assert_close(pg.gradient, expected_pg, rtol=2e-6, atol=1e-8)
    torch.testing.assert_close(kl.gradient, expected_kl, rtol=2e-6, atol=1e-10)
    torch.testing.assert_close(total.gradient, expected_pg + expected_kl, rtol=2e-6, atol=1e-8)
    assert total.loss == pytest.approx(pg.loss + kl.loss, abs=1e-7)
    # Budget valid history is negatively advantaged, terminal is positively
    # advantaged for this cohort; signs are consequences of the two baselines.
    assert pg.gradient[11, 0] > 0 and pg.gradient[60, 0] < 0
    assert kl.gradient[11, 0] != 0 and kl.gradient[60, 0] != 0
    assert torch.count_nonzero(pg.gradient[12]) == 0
    assert torch.count_nonzero(kl.gradient[12]) == 0
    assert torch.count_nonzero(total.gradient[:, 1]) == 0
    assert torch.count_nonzero(total.gradient[7:10]) == 0  # format history stays off
    assert torch.count_nonzero(total.gradient[-3:]) == 0  # infrastructure stays off
    # Unlike v2, restoring 47 full historical masks adds 47 to the actual
    # outer normalizer: two sparse/all-zero history masks already count one.
    _, v2samples, _, v2advantages = cohort(TERMINAL_TURN_POLICY)
    old = run_outer(loss_bodies, v2samples, v2advantages, recipe=recipe, kl=True)
    assert total.n - old.n == 47
    assert torch.count_nonzero(old.gradient[11:60]) == 0
    assert torch.count_nonzero(total.gradient[11:60]) > 0


@pytest.mark.parametrize("peer_score,terminal_sign", [(0., 1), (.5, 0), (1., -1)])
@pytest.mark.parametrize("recipe", ["ppo", "tis"])
def test_terminal_advantage_can_positive_exact_zero_negative_and_is_not_sum(loss_bodies, peer_score, terminal_sign, recipe):
    samples = convert(v2result(i=0, n=50, budget=True), 0)
    for i in range(1, 8):
        samples.extend(convert(v2result(i=i, n=i, reward=peer_score), i))
    _, advantages = post_process_rewards(arguments(), samples)
    task = normalized([0.] + [peer_score] * 7)[0].item()
    terminal = normalized([.5] + [peer_score] * 7)[0].item()
    assert advantages[:49] == [task] * 49 and advantages[49] == terminal
    assert (terminal > 0) - (terminal < 0) == terminal_sign
    out = run_outer(loss_bodies, samples, advantages, recipe=recipe)
    assert out.gradient[49, 0].item() == pytest.approx(-1.1 * terminal / out.n, abs=1e-8)
    if terminal_sign == 0:
        assert task < 0 and torch.count_nonzero(out.gradient[49]) == 0
        assert out.gradient[0, 0] > 0


def test_each_baseline_exact_constant_zero_even_different_episode_lengths(loss_bodies):
    samples = [s for i, n in enumerate([1, 2, 3, 4, 8, 16, 49, 50])
               for s in convert(v2result(i=i, n=n, budget=True), i)]
    _, advantages = post_process_rewards(arguments(), samples)
    assert advantages == [0.] * len(samples)
    pg = run_outer(loss_bodies, samples, advantages)
    assert torch.count_nonzero(pg.gradient) == 0 and pg.loss == 0.
    kl = run_outer(loss_bodies, samples, advantages, kl=True)
    assert torch.count_nonzero(kl.gradient) == 2 * len(samples)


def test_postprocessor_terminal_uses_evidence_trace_index_not_flat_list_position():
    _, samples, _, advantages = cohort()
    expected = {index_of(sample): value for sample, value in zip(samples, advantages)}
    random.Random(771).shuffle(samples)
    _, shuffled_adv = post_process_rewards(arguments(), samples)
    # Reordering first-seen episodes can change FP32 reduction by one ULP.
    assert shuffled_adv == pytest.approx([expected[index_of(sample)] for sample in samples], rel=2e-6, abs=1e-7)


def test_actual_outer_microbatch_token_denominator_is_global_not_local(loss_bodies):
    _, samples, _, advantages = cohort()
    whole = run_outer(loss_bodies, samples, advantages, kl=True)
    left = run_outer(loss_bodies, samples[:25], advantages[:25], kl=True, denominator=whole.n)
    right = run_outer(loss_bodies, samples[25:], advantages[25:], kl=True, denominator=whole.n)
    assert left.n + right.n == whole.n
    torch.testing.assert_close(torch.cat([left.gradient, right.gradient]), whole.gradient)
    assert left.loss + right.loss == pytest.approx(whole.loss, abs=1e-7)


def test_frontier_sees_evaluator_score_not_either_learning_baseline():
    samples = []
    scores = [0., .3, 1., 0., .3, 1., 0., 1.]
    for i, score in enumerate(scores):
        samples.extend(convert(v2result(i=i, n=3, budget=True, reward=score), i))
    for sample in samples:
        sample.metadata["frontier_sampling"] = {"task_id": "app:0", "selection_sequence": 0}
    ds = source(policy=P)
    ds.update_from_rollout(samples, [s.reward["score"] for s in samples])
    assert ds.frontier_sampler.task_stats["app:0"]["ema_success_rate"] == pytest.approx(.8 * .5 + .2 * (3 / 8))
    assert ds.frontier_sampler.task_stats["app:0"]["count"] == 1


@pytest.mark.parametrize("name,value", [("normalize_advantages", True), ("rewards_normalization", False),
                                        ("grpo_std_normalization", False)])
def test_learning_contract_forbids_second_whitening_or_missing_std_baseline(name, value):
    _, samples, _, _ = cohort()
    a = arguments()
    setattr(a, name, value)
    with pytest.raises(OutcomeContractError):
        post_process_rewards(a, samples)


@pytest.mark.parametrize("policy", [POLICY, TERMINAL_TURN_POLICY])
def test_legacy_v1_v2_exact_baseline_mask_and_raw_regression(policy, loss_bodies):
    samples = []
    kinds = ["completed", "model", "completed", "system"]
    rewards = [1., 1., 0., 1.]
    lengths = [2, 3, 4, 2]
    for i, (kind, reward, n) in enumerate(zip(kinds, rewards, lengths)):
        result = v1result(kind, reward=reward, i=i, n=n) if policy == POLICY else v2result(kind, reward=reward, i=i, n=n)
        samples.extend(convert(result, i, policy))
    raw, advantages = post_process_rewards(arguments(policy), samples)
    expected = normalized([1., -.2, 0.]).tolist()
    assert advantages == [expected[0]] * 2 + [expected[1]] * 3 + [expected[2]] * 4 + [0.] * 2
    assert raw == [1.] * 5 + [0.] * 4 + [1.] * 2
    assert all("terminal_training_reward" not in sample_outcome(s) for s in samples)
    if policy == POLICY:
        assert [s.loss_mask for s in samples[2:5]] == [[1, 0, 1]] * 3
    else:
        assert [s.loss_mask for s in samples[2:5]] == [[0, 0, 0], [0, 0, 0], [1, 0, 1]]
    out = run_outer(loss_bodies, samples, advantages, recipe="tis", kl=True)
    assert torch.count_nonzero(out.gradient[-2:]) == 0


def test_split_observability_reports_both_applied_branches_not_one_episode_scalar(monkeypatch):
    from slime.observability import lightweight_debug
    records = []
    monkeypatch.setattr(lightweight_debug, "append_lightweight_debug", records.append)
    _, samples, _, advantages = cohort()
    report = next(r for r in records if r.get("record_type") == "outcome_advantages")
    assert report["schema_version"] == 2 and report["policy"] == P
    rows = {row["session_id"]: row for row in report["episodes"]}
    budget = rows["ses-3"]
    assert "advantage" not in budget
    assert budget["task_advantage"] == advantages[11]
    assert budget["terminal_advantage"] == advantages[60]
    assert budget["task_trainable_tokens"] == 95
    assert budget["terminal_trainable_tokens"] == 2
    assert budget["trainable_tokens"] == 97
    assert budget["applied_advantage_min"] == advantages[11]
    assert budget["applied_advantage_max"] == advantages[60]
    assert report["metrics"]["polar/outcome/budget_failure/task_advantage_negative_token_count"] == 95.
    assert report["metrics"]["polar/outcome/budget_failure/terminal_advantage_negative_token_count"] == 0.


@pytest.mark.parametrize("policy", [POLICY, TERMINAL_TURN_POLICY])
def test_legacy_postprocessor_matches_pre_v3_snapshot_exactly_for_random_cohorts(policy):
    before = Path("/workspace/data/reference/pre-v3/3rd_party/ProRL-Agent-Server/src/slime_bridge/reward_post_process.py")
    if not before.exists():
        pytest.skip("Independent audit's pre-v3 snapshot is not available on this host")
    old = {"__name__": "legacy_reward_post_process_cpu_audit"}
    exec(compile(before.read_text(), str(before), "exec"), old)
    for seed in range(12):
        rng = random.Random(seed)
        samples = []
        for i in range(8):
            kind = rng.choice(["completed", "completed", "model", "system", "unknown"])
            score = rng.choice([0., .1, .3, .5, 1.])
            n = rng.randint(1, 6)
            r = (v1result(kind, reward=score, i=i, n=n) if policy == POLICY else
                 v2result(kind, reward=score, i=i, n=n, budget=kind == "completed" and rng.random() < .5))
            samples.extend(convert(r, i, policy))
        before_result = old["post_process_rewards"](arguments(policy), copy.deepcopy(samples))
        now_result = post_process_rewards(arguments(policy), copy.deepcopy(samples))
        assert now_result == before_result


def test_budget_task_history_can_be_positive_when_other_episodes_are_format_failures(loss_bodies):
    samples = convert(v2result(i=0, n=50, budget=True), 0)
    for i in range(1, 8):
        samples.extend(convert(v2result("model", i=i, n=3), i))
    _, advantages = post_process_rewards(arguments(), samples)
    task = normalized([0.] + [-.2] * 7)[0].item()
    terminal = normalized([.5] + [-.2] * 7)[0].item()
    assert task > 0 and terminal > 0
    assert advantages[:49] == [task] * 49 and advantages[49] == terminal
    out = run_outer(loss_bodies, samples, advantages, recipe="tis")
    assert out.gradient[0, 0] < 0 and out.gradient[49, 0] < 0
