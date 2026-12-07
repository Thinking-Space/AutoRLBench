from types import SimpleNamespace as NS
import copy,json,threading
import pytest
from slime_bridge.format_safety import episode_format_quality,dump_format_examples
from slime_bridge.rollout import _require_format_quality,FormatErrorThresholdExceeded,generate_rollout_polar_async
from slime_bridge.outcome import OutcomeContractError
from slime_bridge.config import resolve_polar_slime_config
from test_format_failure_policy import args


def cfg(**kw):return NS(format_stop_threshold=.2,episode_format_stop_threshold=.2,episode_format_warn_threshold=.1,**kw)
def met(n=128,b=0):return {'polar/outcome/episode_count':n,'polar/outcome/model_format_failure/episodes':b,'polar/format/normal_generation_attempt_count':2000,'polar/format/normal_generation_broken_count':b}
@pytest.mark.parametrize('b,stop',[(0,False),(12,False),(13,False),(25,False),(26,True),(43,True),(57,True)])
def test_episode_gate_below_generation_threshold(b,stop):
 c=cfg();m=met(b=b);s=episode_format_quality(c,m);assert s['stop']==stop and s['warning']==(b/128>.1)
 if stop:
  with pytest.raises(FormatErrorThresholdExceeded,match='EPISODE_FORMAT'):_require_format_quality(c,m)
 else:_require_format_quality(c,m)
def test_exact_boundary_not_greater():assert not episode_format_quality(cfg(),met(100,20))['stop']
@pytest.mark.parametrize('n,b',[(0,0),(128,129),(128,-1),(True,0),(128,float('nan')),(128,float('inf')),(128,.5),(None,0)])
def test_invalid_counters_fail_closed(n,b):
 with pytest.raises(OutcomeContractError):episode_format_quality(cfg(),met(n,b))
def test_disabled_backward_compatible():assert episode_format_quality(NS(),{}) is None
@pytest.mark.parametrize('value',[-.1,1.1,float('nan'),float('inf'),True])
def test_config_rejects_bad_thresholds(value):
 a=args(polar_rollout_url='http://localhost',polar_task_template={'agent':{}},frontier_exclude_session_errors=True,polar_episode_format_stop_threshold=value)
 with pytest.raises(ValueError):resolve_polar_slime_config(a)
def test_config_validated():
 a=args(polar_rollout_url='http://localhost',polar_task_template={'agent':{}},frontier_exclude_session_errors=True,polar_episode_format_stop_threshold=.2,polar_episode_format_warn_threshold=.1)
 c=resolve_polar_slime_config(a);assert c.episode_format_stop_threshold==.2 and c.episode_format_warn_threshold==.1
 a.polar_episode_format_warn_threshold=.3
 with pytest.raises(ValueError):resolve_polar_slime_config(a)

def sample(i,bad):
 return NS(session_id=str(i),response='X'*20000,tokens=[99]*4+[7]*4000,response_length=4000,loss_mask=[1]*4000,index=i,group_index=i//8,metadata={'polar':{'session_id':str(i),'task_id':'task','trace_index':1,'outcome':{'training_eligible':True},'trace_metadata':{'format_parse_status':'bad_tool_call_json' if bad else 'ok','format_broken':bad,'images':['DO_NOT_DUMP'],'sglang_meta_info':{'finish_reason':{'type':'stop'}}}}})
def test_dump_bounded_no_mutation_no_images(tmp_path, monkeypatch):
 monkeypatch.setattr("slime_bridge.format_safety.DIAGNOSTIC_ROOT", tmp_path)
 root=tmp_path/"format"
 ss=[sample(i,i<24) for i in range(32)];before=copy.deepcopy(ss);dump_format_examples(NS(polar_format_diagnostic_dir=str(root)),ss,65)
 raw=(root/'batch_0000065.json').read_text();d=json.loads(raw);assert d['counts']=={'bad':16,'control':4} and 'DO_NOT_DUMP' not in raw
 assert all(len(e['response_token_ids_prefix'])==2048 and e['text_truncated'] and e['tokens_truncated'] for e in d['examples']);assert ss==before
 with pytest.raises(FileExistsError):dump_format_examples(NS(polar_format_diagnostic_dir=str(root)),ss,65)
 assert (root/'batch_0000065.json').read_text()==raw and len(list(root.iterdir()))==1
 (root/'batch_0000065.json').unlink();root.rmdir()
def test_dump_rejects_data_fallback():
 with pytest.raises(ValueError):dump_format_examples(NS(polar_format_diagnostic_dir='/data/forbidden'),[],65)
@pytest.mark.parametrize('iofails',[False,True])
def test_actual_entrypoint_stops_before_output_even_diagnostic_failure(monkeypatch,iofails):
 import slime_bridge.rollout as r
 import slime.observability.lightweight_debug as debug
 s=sample(1,True);worker=NS(config=cfg(reward_key='score'),set_rollout_context=lambda _:None,begin_batch_collection=lambda _:None,drain_completed=lambda **_: [NS(samples=[s])],queue_size=lambda:0,snapshot_metrics=lambda:{},_state_lock=threading.RLock(),_running=True,_admission_paused=False,_fatal_error=None)
 monkeypatch.setattr(r,'get_global_async_worker',lambda *a:worker);monkeypatch.setattr(r,'_extract_sample_reward',lambda *a:0.);monkeypatch.setattr(r,'_polar_extra_metrics',lambda *a:met(b=43))
 records=[];monkeypatch.setattr(debug,'build_rollout_group_records',lambda *a:[]);monkeypatch.setattr(debug,'append_lightweight_debug',records.append)
 monkeypatch.setattr(r,'_load_rollout_train_output_type',lambda:pytest.fail('must not return training data'))
 if iofails:monkeypatch.setattr(r,'dump_format_examples',lambda *a:(_ for _ in ()).throw(OSError('disk failure')))
 with pytest.raises(FormatErrorThresholdExceeded):generate_rollout_polar_async(NS(rollout_batch_size=1),65,None)
 assert worker._admission_paused and not worker._running and isinstance(worker._fatal_error,FormatErrorThresholdExceeded)
 assert records[-1]['batch_not_handed_to_trainer'] and records[-1]['episode_threshold']==.2

def test_good_entrypoint_keeps_sample_objects_and_returns_normally(monkeypatch):
 import slime_bridge.rollout as r
 ss=[sample(1,False)];before=copy.deepcopy(ss);c=cfg(reward_key='score')
 worker=NS(config=c,set_rollout_context=lambda _:None,begin_batch_collection=lambda _:None,drain_completed=lambda **_: [NS(samples=ss)],queue_size=lambda:0,snapshot_metrics=lambda:{})
 monkeypatch.setattr(r,'get_global_async_worker',lambda *a:worker);monkeypatch.setattr(r,'_extract_sample_reward',lambda *a:1.);monkeypatch.setattr(r,'_polar_extra_metrics',lambda *a:met(b=12));monkeypatch.setattr(r,'_maybe_dump_longest_trace_artifact',lambda *a:None)
 monkeypatch.setattr(r,'_load_rollout_train_output_type',lambda:NS)
 out=generate_rollout_polar_async(NS(rollout_batch_size=1),65,None)
 assert out.samples[0] is ss and ss==before and out.metrics['polar/format/terminal_episode_failure_fraction']==12/128
