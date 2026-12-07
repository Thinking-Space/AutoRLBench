"""CPU-only end-to-end reward/mask/Frontier and actual Slime loss contracts."""
from __future__ import annotations

import asyncio
import copy
import threading
from collections import deque
from types import SimpleNamespace

import pytest
import torch

from polar.rollout.models import SessionResult, SessionTiming, TaskResult
from polar.trajectory.models import Trace, Trajectory, CompletionSession
from slime_bridge.adapter import session_result_to_samples, RolloutLogprobError
from slime_bridge.config import resolve_polar_slime_config
from slime_bridge.data_source import FrontierSamplingRolloutDataSourceWithBuffer
from slime_bridge.frontier_sampling import FrontierSampler
from slime_bridge.outcome import POLICY, FORMAT_STATUSES, OutcomeContractError, classify_session, outcome_metrics
from slime_bridge.reward_post_process import post_process_rewards
from slime_bridge.rollout import _require_trainable_batch, PolarRolloutSchedulerError, _convert_task_result_to_samples
from slime.utils.ppo_utils import compute_policy_loss, compute_approx_kl
from slime_cua.polar.osworld_vlm_builder import OSWorldVLMBuilder
from test_osworld_vlm_builder import _completion


def result(kind="model", reward=0.0, i=0, n=2):
    traces=[]
    for t in range(n):
        broken=t == n-1
        tm={"format_runtime_contract":1, "format_input_observation_valid":True,
            "format_parse_status":"bad_tool_call_json" if broken else "ok", "format_broken":broken,
            "format_action_count":0 if broken else 1, "empty_action_exhausted":broken,
            "format_step_index":t, "format_attempt_index":0,
            "generation_mask_contract":1,"generation_loss_mask":[1,0,1],
            "sglang_meta_info":{"weight_version":str(200+t)}}
        traces.append(Trace(prompt_ids=[1,2],response_ids=[3,4,5],response_logprobs=[-.3,0.,-.5],
            loss_mask=[0,0,0] if broken else [1,0,1],reward=reward,metadata=tm,finish_reason="stop"))
    status="COMPLETED" if kind=="completed" else "ERROR"
    end={"model":"empty_actions","completed":"max_steps","system":"observation_error","unknown":"exception"}[kind]
    meta={"builder":"osworld_vlm","end_reason":end,"evaluation":{"outcome_reward":reward}}
    return SessionResult(session_id=f"ses-{i}",task_id="task",node_id="node",status=status,
        error=None if status=="COMPLETED" else "structured error", timing=SessionTiming(),
        trajectory=Trajectory(status=status,error=None if status=="COMPLETED" else "structured error",traces=traces,metadata=meta))


def convert(r, i=0, group=0, **kw):
    return session_result_to_samples(r,group,trajectory_index=i,model_failure_policy=POLICY,**kw)


def args(**kw):
    d=dict(reward_key="score",rewards_normalization=True,advantage_estimator="grpo",
           grpo_std_normalization=True,polar_model_failure_policy=POLICY,
           polar_model_failure_penalty=-.2,frontier_sampling_enabled=False)
    return SimpleNamespace(**(d|kw))


@pytest.mark.parametrize("raw",[0.,.5,1.])
def test_model_terminal_reward_and_exact_mask_without_status_rewriting(raw):
    r=result(reward=raw); before=r.model_dump(); samples=convert(r)
    assert r.model_dump()==before
    for s in samples:
        assert s.status.name=="FAILED" and s.metadata["polar"]["session_status"]=="ERROR"
        assert s.loss_mask==[1,0,1]
        assert s.tokens==[1,2,3,4,5] and s.rollout_log_probs==[-.3,0.,-.5]
        assert s.reward=={"score":raw,"task_reward":raw,"training_reward":-.2}
        assert s.metadata["polar"]["outcome"]["frontier_success"]==0.
    assert samples[0].weight_versions != samples[1].weight_versions


@pytest.mark.parametrize("status",sorted(FORMAT_STATUSES))
def test_known_format_taxonomy_requires_terminal_evidence(status):
    r=result();r.trajectory.traces[-1].metadata["format_parse_status"]=status
    assert classify_session(r,penalty=-.2,success_threshold=.8)["kind"]=="model_format_failure"


@pytest.mark.parametrize("field,value",[("format_input_observation_valid",False),
    ("empty_action_exhausted",False),("format_action_count",1),("format_parse_status","unknown"),
    ("format_broken",False),("format_broken_reason","missing_parser_metadata")])
def test_unverified_model_error_remains_masked(field,value):
    r=result();r.trajectory.traces[-1].metadata[field]=value
    ss=convert(r)
    assert all(not any(s.loss_mask) for s in ss)
    assert ss[-1].metadata["polar"]["outcome"]["kind"]=="unknown_error"


@pytest.mark.parametrize("kind",["system","unknown"])
def test_nonmodel_errors_excluded_even_with_task_score_one(kind):
    ss=convert(result(kind,reward=1))
    assert all(s.loss_mask==[0,0,0] for s in ss)
    o=ss[0].metadata["polar"]["outcome"]
    assert o["task_reward"]==1 and o["training_reward"] is None and o["frontier_success"] is None
    _,a=post_process_rewards(args(),ss);assert a==[0.,0.]


@pytest.mark.parametrize("marker",["evaluation_error","evaluation_missing_reason","timeout_source"])
def test_mixed_error_not_misclassified_as_model(marker):
    r=result(reward=1);r.trajectory.metadata[marker]="failure"
    ss=convert(r);assert all(not any(s.loss_mask) for s in ss)
    assert not ss[0].metadata["polar"]["outcome"]["frontier_eligible"]


def test_missing_evaluation_explicit_null_not_fabricated_zero():
    r=result();r.trajectory.metadata.pop("evaluation")
    ss=convert(r)
    assert ss[0].reward["task_reward"] is None and ss[0].reward["training_reward"] is None


def test_completed_maxsteps_keeps_task_score_and_recovered_bad_turn_mask():
    ss=convert(result("completed",reward=1))
    assert ss[0].loss_mask==[1,0,1] and ss[-1].loss_mask==[0,0,0]
    assert all(s.reward["training_reward"]==1 for s in ss)


@pytest.mark.parametrize("bad",[None,[],[1,1],[-1,0,1],[1,2,1],[True,0,1]])
def test_generation_mask_must_not_be_fabricated(bad):
    r=result();r.trajectory.traces[-1].metadata["generation_loss_mask"]=bad
    with pytest.raises(OutcomeContractError):convert(r)


@pytest.mark.parametrize("bad",[None,[],[float("nan"),0,-.2],[float("inf"),0,-.2]])
def test_unmasked_negative_requires_finite_native_logprobs(bad):
    r=result();r.trajectory.traces[-1].response_logprobs=bad
    with pytest.raises((RolloutLogprobError,OutcomeContractError)):convert(r)


def test_token_overflow_does_not_turn_placeholder_into_negative_gradient():
    ss=convert(result(),max_tokens=1)
    assert len(ss)==1 and ss[0].remove_sample and ss[0].loss_mask==[0]
    assert ss[0].metadata["polar"]["outcome"]["frontier_success"]==0
    assert post_process_rewards(args(),ss)[1]==[0.]


def test_builder_captures_original_mask_and_overwrites_untrusted_copy():
    c=_completion(broken=True);c.metadata.update(generation_loss_mask=[0,0],generation_mask_contract=999)
    trajectory=asyncio.run(OSWorldVLMBuilder().build(CompletionSession(session_id="x",completions=[c])))
    t=trajectory.traces[0]
    assert t.loss_mask==[0,0] and t.metadata["generation_loss_mask"]==[1,1]
    assert t.metadata["generation_mask_contract"]==1


def group_samples():
    ss=[]
    for i,kind in enumerate(["completed"]*4+["model"]*2+["system"]*2):
        ss.extend(convert(result(kind,reward=1,i=i),i))
    return ss


def test_group_baseline_counts_episodes_not_turns_and_excludes_system_errors():
    ss=group_samples();raw,a=post_process_rewards(args(),ss)
    assert raw==[1.]*16  # legacy raw reward preserved, not overwritten by penalty
    expected=torch.tensor([1.]*4+[-.2]*2);expected=(expected-expected.mean())/(expected.std()+1e-6)
    assert a[:12]==pytest.approx([x for x in expected.tolist() for _ in range(2)])
    assert a[12:]==[0.]*4
    assert all(x>0 for x in a[:8]) and all(x<0 for x in a[8:12])
    assert all(s.status.name=="FAILED" for s in ss[8:])


def test_all_equal_model_failures_zero_pg_but_trainable_and_all_infra_guard():
    ss=[s for i in range(8) for s in convert(result(i=i,reward=float(i%2)),i)]
    assert post_process_rewards(args(),ss)[1]==[0.]*16
    _require_trainable_batch([ss])
    infra=convert(result("system"))
    with pytest.raises(PolarRolloutSchedulerError,match="Entire rollout batch"):_require_trainable_batch([infra])


def test_real_slime_ppo_kl_gradient_direction_and_mask():
    ss=group_samples();_,a=post_process_rewards(args(),ss)
    # Actual Slime PPO and low_var_kl kernels, on CPU; not a full model forward.
    lp=torch.full((len(ss),3),-.8,requires_grad=True)
    old=lp.detach().clone();adv=torch.tensor(a)[:,None].expand_as(lp)
    mask=torch.tensor([s.loss_mask for s in ss],dtype=torch.float32)
    pg,_=compute_policy_loss(old-lp,adv,.2,.28)
    (pg*mask).sum().backward();g=lp.grad.clone()
    assert torch.all(g[:8][:,[0,2]][mask[:8][:,[0,2]].bool()]<0)
    assert torch.all(g[8:12][:,[0,2]]>0)
    assert torch.count_nonzero(g[:,1])==0 and torch.count_nonzero(g[12:])==0
    lp.grad=None
    kl=compute_approx_kl(lp,torch.full_like(lp,-.6),"low_var_kl")
    (1e-4*kl*mask).sum().backward()
    assert torch.count_nonzero(lp.grad[8:12])>0 and torch.count_nonzero(lp.grad[12:])==0


def source(tmp_path=None,policy=POLICY,allow=False):
    s=FrontierSamplingRolloutDataSourceWithBuffer.__new__(FrontierSamplingRolloutDataSourceWithBuffer)
    s.args=args(rollout_batch_size=1,n_samples_per_prompt=8,frontier_exclude_session_errors=True,
        rollout_global_dataset=True,load=str(tmp_path) if tmp_path else None,save=str(tmp_path) if tmp_path else None,
        frontier_allow_outcome_policy_migration=allow)
    s.args.polar_model_failure_policy=policy
    s.frontier_sampler=FrontierSampler([f"app:{i}" for i in range(20)],initial_pass_rates={f"app:{i}":.5 for i in range(20)})
    s._success_threshold=.8;s._state_lock=threading.RLock();s._last_updated_sequence=-1
    s._selection_sequence=0;s._selected=deque();s.sample_group_index=0;s.sample_index=0;s.epoch_id=-1;s.metadata={}
    return s


def test_frontier_uses_binary_model_failure_not_raw_score_or_penalty():
    ss=group_samples();s=source()
    for x in ss:x.metadata["frontier_sampling"]={"task_id":"app:0","selection_sequence":0}
    s.update_from_rollout(ss,[1.]*len(ss))
    assert s.frontier_sampler.task_stats["app:0"]==pytest.approx({"ema_success_rate":.8*.5+.2*(4/6),"count":1})
    s.update_from_rollout(ss,[1.]*len(ss))
    assert s.frontier_sampler.task_stats["app:0"]["count"]==1


@pytest.mark.parametrize("old_policy",["all_sessions_v1","completed_only_v1"])
def test_explicit_checkpoint_migration_preserves_pool_ema_rng_and_records_policy(tmp_path,old_policy):
    old=source(tmp_path,"disabled");old.args.frontier_exclude_session_errors=old_policy=="completed_only_v1"
    old._selection_sequence=1;old._last_updated_sequence=0;old.save(0)
    with pytest.raises(ValueError,match="policy mismatch"):source(tmp_path).load(0)
    new=source(tmp_path,allow=True);new.load(0)
    assert new.frontier_sampler.pool_hash==old.frontier_sampler.pool_hash
    assert new.frontier_sampler.task_stats==old.frontier_sampler.task_stats
    assert new.frontier_sampler.sample_batch(2)==old.frontier_sampler.sample_batch(2)
    new.save(0)
    state=torch.load(tmp_path/'rollout/global_dataset_state_dict_0.pt',weights_only=False)["frontier_sampling"]
    assert state["outcome_policy"]==POLICY and state["model_failure_penalty"]==-.2
    assert state["outcome_policy_migrations"][-1]["historical_ema_recomputed"] is False
    same=source(tmp_path);same.load(0)
    same.args.polar_model_failure_penalty=-.4
    with pytest.raises(ValueError,match="reward contract mismatch"):same.load(0)
    with pytest.raises(ValueError,match="policy mismatch"):old.load(0)


def test_metrics_separate_task_training_frontier_and_keep_all_episode_denominator():
    ss=group_samples();m=outcome_metrics(ss)
    assert m["polar/outcome/episode_count"]==8
    assert m["polar/outcome/task_reward_mean_evaluated"]==1
    assert m["polar/outcome/training_reward_mean_eligible"]==pytest.approx(.6)
    assert m["polar/outcome/frontier_eligible_count"]==6
    assert m["polar/outcome/protocol_success_rate_all_episodes"]==.5
    assert m["polar/outcome/model_format_failure/trainable_tokens"]==8
    assert m["polar/outcome/system_error/trainable_tokens"]==0
    assert m["polar/format/first_attempt_broken_fraction"]==.5


def test_new_samples_cannot_be_consumed_by_legacy_reward_or_frontier():
    ss=convert(result())
    with pytest.raises(OutcomeContractError):post_process_rewards(args(polar_model_failure_policy="disabled"),ss)
    with pytest.raises(OutcomeContractError):post_process_rewards(args(),[SimpleNamespace(get_reward_value=lambda a:0,metadata={})])


def test_config_propagates_policy_and_rejects_incompatible_options():
    a=args(polar_rollout_url="http://localhost:1234",polar_task_template={"agent":{}},
           frontier_exclude_session_errors=True,polar_min_complete_accept_fraction=0.)
    c=resolve_polar_slime_config(a)
    assert c.model_failure_policy==POLICY and c.model_failure_penalty==-.2
    assert c.outcome_success_threshold==.8
    for name,value in [("polar_model_failure_policy","typo"),("polar_model_failure_penalty",0),
        ("polar_model_failure_penalty",float("nan")),("frontier_exclude_session_errors",False),
        ("polar_min_complete_accept_fraction",.5),("frontier_success_threshold",float("inf")),
        ("frontier_success_threshold",float("nan")),("reward_key","training_reward")]:
        b=copy.copy(a);setattr(b,name,value)
        with pytest.raises(ValueError):resolve_polar_slime_config(b)


def test_actual_task_conversion_passes_new_contract_without_spoofing_completion():
    a=args(polar_rollout_url="http://localhost:1234",polar_task_template={"agent":{}},
        frontier_exclude_session_errors=True,polar_min_complete_accept_fraction=0.)
    c=resolve_polar_slime_config(a)
    r=result();task=TaskResult(task_id="task",status="completed",results=[r])
    source=SimpleNamespace(group_index=12,index=45,metadata={"frontier_sampling":{"task_id":"app:0","selection_sequence":200}})
    ss=_convert_task_result_to_samples(c,task,[source])
    assert all(s.loss_mask==[1,0,1] and s.status.name=="FAILED" for s in ss)
    assert all(s.metadata["frontier_sampling"]==source.metadata["frontier_sampling"] for s in ss)


@pytest.mark.parametrize("n",[1,2,3,4,8,16])
@pytest.mark.parametrize("value",[-.2,-.1,-.3])
def test_constant_negative_groups_have_exactly_zero_advantage(n,value):
    ss=[s for i in range(n) for s in convert(result(i=i),i,model_failure_penalty=value)]
    assert post_process_rewards(args(polar_model_failure_penalty=value),ss)[1]==[0.]*(2*n)


def test_completed_status_cannot_hide_structured_abnormal_termination():
    r=result("completed");r.trajectory.metadata["end_reason"]="empty_actions"
    ss=convert(r);assert all(not any(s.loss_mask) for s in ss)


def test_advantage_metric_matches_actual_normalized_reward_and_does_not_renormalize(monkeypatch):
    from slime.observability import lightweight_debug,logging_utils
    records=[];logs=[]
    monkeypatch.setattr(lightweight_debug,"append_lightweight_debug",lambda r:records.append(r))
    monkeypatch.setattr(logging_utils,"log",lambda a,m,step_key:logs.append((m,step_key)))
    ss=group_samples()
    for s in ss:s.metadata["frontier_sampling"]={"selection_sequence":200}
    _,values=post_process_rewards(args(use_wandb=True,use_tensorboard=False,wandb_always_use_train_step=False),ss)
    record=next(r for r in records if r["record_type"]=="outcome_advantages")
    assert len(record["episodes"])==8 and record["rollout_id"]==200
    for s,v in zip(ss,values):assert s.metadata["polar"]["training_advantage"]==v
    assert len(logs)==1 and logs[0][0]["rollout/step"]==200
    assert logs[0][0]["polar/outcome/model_format_failure/advantage_max"]<0
    assert logs[0][0]["polar/outcome/system_error/advantage_max"]==0


@pytest.mark.parametrize("kind",["completed","model"])
@pytest.mark.parametrize("field",["format_runtime_contract","generation_mask_contract"])
def test_new_policy_requires_matching_producer_versions(kind,field):
    r=result(kind);r.trajectory.traces[-1].metadata.pop(field)
    with pytest.raises(OutcomeContractError,match="producer version mismatch"):convert(r)


@pytest.mark.parametrize("position",[0,1])
@pytest.mark.parametrize("finish",[None,"abort","error","unknown"])
def test_server_aborted_or_unknown_generation_never_gets_model_penalty(position,finish):
    r=result();r.trajectory.traces[position].finish_reason=finish
    ss=convert(r);assert all(not any(s.loss_mask) for s in ss)
    assert ss[-1].metadata["polar"]["outcome"]["reason"]=="generation_aborted_or_unknown_finish"
    assert ss[-1].reward["training_reward"] is None


@pytest.mark.parametrize("position",[0,1])
def test_native_abort_even_if_choice_says_stop_is_excluded(position):
    r=result();r.trajectory.traces[position].metadata["sglang_meta_info"]["finish_reason"]={"type":"abort","status_code":None}
    assert all(not any(s.loss_mask) for s in convert(r))


def test_normal_length_finish_can_be_model_failure_but_not_unknown_abort():
    r=result();r.trajectory.traces[-1].finish_reason="length"
    assert convert(r)[-1].reward["training_reward"]==-.2


def test_requested_penalty_mismatch_rejected_before_reward_or_frontier_mutation():
    ss=convert(result(),model_failure_penalty=-.4)
    with pytest.raises(OutcomeContractError,match="requested penalty"):post_process_rewards(args(),ss)
    s=source()
    for x in ss:x.metadata["frontier_sampling"]={"task_id":"app:0","selection_sequence":0}
    with pytest.raises(OutcomeContractError,match="requested penalty"):s.update_from_rollout(ss,[0.]*len(ss))
    assert s._last_updated_sequence==-1 and s.frontier_sampler.task_stats["app:0"]["count"]==0


def test_model_eligible_contract_cannot_lose_clean_evaluation():
    ss=convert(result())
    for x in ss:x.metadata["polar"]["outcome"]["task_reward"]=None
    with pytest.raises(OutcomeContractError,match="clean evaluation"):post_process_rewards(args(),ss)


@pytest.mark.parametrize("mode",["ids_mismatch","missing_images","processor_exception","missing_prompt"])
def test_eligible_input_contract_failure_is_fatal_not_silently_dropped(monkeypatch,mode):
    from slime_bridge import adapter
    r=result()
    if mode=="ids_mismatch":monkeypatch.setattr(adapter,"_build_multimodal_fields",lambda t:(None,None,[99]))
    elif mode=="missing_images":
        r.trajectory.traces[0].metadata["images"]=["broken-source-image"]
        monkeypatch.setattr(adapter,"_build_multimodal_fields",lambda t:(None,None,None))
    elif mode=="processor_exception":
        def bad(t):raise RuntimeError("processor failure")
        monkeypatch.setattr(adapter,"_build_multimodal_fields",bad)
    else:r.trajectory.traces[0].prompt_ids=[]
    with pytest.raises(OutcomeContractError):convert(r)


def test_empty_server_abort_before_final_bad_generation_excludes_entire_episode():
    r=result()
    r.trajectory.traces.insert(0,Trace(response_ids=[],loss_mask=[],response_logprobs=[],reward=0,finish_reason="abort",
        metadata={"sglang_meta_info":{"finish_reason":{"type":"abort","status_code":None}}}))
    ss=convert(r);assert all(not any(s.loss_mask) for s in ss)
    assert ss[0].metadata["polar"]["outcome"]["reason"]=="generation_aborted_or_unknown_finish"


def test_first_attempt_metric_includes_oversize_dropped_trace_and_placeholder():
    r=result();r.trajectory.traces[0].response_ids=list(range(100))
    r.trajectory.traces[0].loss_mask=[1]*100;r.trajectory.traces[0].response_logprobs=[-.1]*100
    r.trajectory.traces[0].metadata["generation_loss_mask"]=[1]*100
    ss=convert(r,max_tokens=5);assert len(ss)==1
    m=outcome_metrics(ss)
    assert m["polar/format/first_attempt_count"]==2 and m["polar/format/first_attempt_broken_fraction"]==.5
    ss=convert(r,max_tokens=1);assert ss[0].remove_sample
    assert outcome_metrics(ss)["polar/format/first_attempt_count"]==2


def test_retry_recovery_metrics_are_per_raw_step_not_retained_tokens():
    r=result("completed",n=3)
    for i,t in enumerate(r.trajectory.traces):
        t.metadata.update(format_step_index=0,format_attempt_index=i,format_action_count=0 if i<2 else 1,
            format_broken=i<2,empty_action_discarded=i<2,empty_action_resamples=2 if i==2 else 0)
    ss=convert(r,max_tokens=1)
    m=outcome_metrics(ss)
    assert m["polar/format/first_attempt_count"]==1
    assert m["polar/format/retried_step_count"]==1
    assert m["polar/format/recovered_step_count"]==1
    assert m["polar/format/recovery_fraction"]==1


@pytest.mark.parametrize("bad",[{"normalize_advantages":True},{"rewards_normalization":False},{"advantage_estimator":"ppo"}])
def test_recipe_incompatible_normalization_fails_before_any_frontier_update(bad):
    ss=group_samples()
    with pytest.raises(OutcomeContractError):post_process_rewards(args(**bad),ss)
    a=args(polar_rollout_url="http://localhost:1234",polar_task_template={"agent":{}},frontier_exclude_session_errors=True,**bad)
    with pytest.raises(OutcomeContractError):resolve_polar_slime_config(a)


def test_wandb_axes_for_polar_metrics(monkeypatch):
    from slime.observability import wandb_utils
    calls=[]
    monkeypatch.setattr(wandb_utils.wandb,"define_metric",lambda *a,**kw:calls.append((a,kw)))
    wandb_utils._init_wandb_common()
    assert (("polar/*",),{"step_metric":"rollout/step"}) in calls
    assert (("polar/eval/*",),{"step_metric":"eval/step"}) in calls


def test_terminal_pydantic_length_validation_is_fatal_not_task_retry():
    from pydantic import ValidationError
    from slime_bridge.rollout import AsyncPolarRolloutWorker
    try:
        Trace.model_validate({"response_ids":[1,2],"loss_mask":[1],"response_logprobs":[-.1,-.2]})
    except ValidationError as exc:
        schema_error=exc
    else:raise AssertionError("invalid Trace accepted")
    worker=AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker._running=True;worker.config=SimpleNamespace(model_failure_policy=POLICY)
    async def malformed(*a,**kw):raise schema_error
    worker._submit_attempt=malformed
    with pytest.raises(OutcomeContractError,match="terminal rollout payload schema"):
        asyncio.run(worker._submit_and_collect(None,None))
