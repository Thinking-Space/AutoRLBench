from __future__ import annotations
import copy
import queue
import threading
import time
from collections import deque
from types import SimpleNamespace as NS

import pytest
import torch

from slime.utils.early_mm import NextPixelSlot, pixel_batch, input_digest, digest
from slime.utils.mm_preprocess import validate_options, shard_key, materialize_shard
from slime.ray import mm_preprocess as runtime
from test_mm_preprocess import sample_shard
from test_mm_preprocess_runtime import worker, ledger_handle


def sample(shard, idx=1):
    return NS(tokens=shard['tokens'][0], response_length=1, rollout_id=idx, index=idx,
              group_index=idx, multimodal_train_inputs=shard['multimodal_train_inputs'][0],
              loss_mask=[1], remove_sample=False, weight_versions=[1],
              metadata={'polar': {'session_id': f's{idx}', 'trace_index': 0},
                        'frontier_sampling': {'task_id': f't{idx}'}})


def options():
    return NS(mm_preprocess_early_next_batch=True, mm_preprocess_mode='node-prefetch',
              polar_allow_mixed_policy_episode=True, frontier_sampling_enabled=True,
              rollout_global_dataset=True, save_interval=1, update_weights_interval=1,
              mm_preprocess_max_bytes_per_node=100000)


@pytest.mark.parametrize('field,value', [('mm_preprocess_mode','actor'), ('save_interval',2),
    ('update_weights_interval',2), ('rollout_global_dataset',False), ('frontier_sampling_enabled',False),
    ('polar_allow_mixed_policy_episode',False), ('custom_convert_samples_to_train_data_path','arbitrary'),
    ('load_debug_rollout_data','dump'), ('debug_train_only',True)])
def test_configuration_is_narrow_opt_in(field,value):
    a=options();validate_options(a);setattr(a,field,value)
    with pytest.raises(ValueError):validate_options(a)


def test_snapshot_copies_inputs_but_ignores_commit_only_annotations(sample_shard):
    shard,_=sample_shard;s=sample(shard);a=pixel_batch([s])
    s.metadata['polar']['policy_staleness']=4
    s.metadata['polar']['task_advantage']=1.2
    assert pixel_batch([s]).manifest==a.manifest
    s.tokens[0]=999
    assert a.data['tokens'][0][0]==101
    assert pixel_batch([s]).manifest!=a.manifest


@pytest.mark.parametrize('change',['image','prompt','tokens','length','session','trace','task','order'])
def test_ordered_manifest_binds_exact_inputs(sample_shard,change):
    shard,_=sample_shard;ss=[sample(shard,1),sample(copy.deepcopy(shard),2)];old=pixel_batch(ss).manifest
    if change=='image':ss[0].multimodal_train_inputs['__slime_lazy_multimodal_v1__']['images'][0]+='x'
    if change=='prompt':ss[0].multimodal_train_inputs['__slime_lazy_multimodal_v1__']['prompt_text']+='x'
    if change=='tokens':ss[0].tokens[0]=42
    if change=='length':ss[0].response_length=2
    if change=='session':ss[0].metadata['polar']['session_id']='other'
    if change=='trace':ss[0].metadata['polar']['trace_index']=1
    if change=='task':ss[0].metadata['frontier_sampling']['task_id']='other'
    if change=='order':ss.reverse()
    assert pixel_batch(ss).manifest!=old


def test_slot_never_waits_for_rollout_and_closes_armed_without_submit():
    events=[];slot=NextPixelSlot(lambda i:None,lambda *x:pytest.fail('submit'),lambda x:None,1,lambda *x:events.append(x))
    t=time.monotonic();slot.arm(2);assert time.monotonic()-t<.2
    assert slot.take(2) is None;slot.close()
    assert ('miss',2) in events


def test_slot_single_future_and_recovery_incarnation():
    slot=NextPixelSlot(lambda i:None,lambda *x:None,lambda x:None,1)
    slot.arm(2);slot.arm(2)
    with pytest.raises(RuntimeError):slot.arm(3)
    with pytest.raises(ValueError):slot.take(3)
    slot.close();slot.close()
    with pytest.raises(RuntimeError):slot.arm(2)


def test_slot_result_is_deferred_until_take_and_close_discards():
    submitted=threading.Event();dropped=[]
    def submit(i,b):submitted.set();return {'id':i}
    slot=NextPixelSlot(lambda i:'snapshot',submit,dropped.append,1)
    slot.arm(2);assert submitted.wait(1);assert not dropped
    slot.close();assert dropped==[{'id':2}]
    slot=NextPixelSlot(lambda i:'snapshot',lambda *x:(_ for _ in ()).throw(ValueError('invalid input')),dropped.append,1)
    slot.arm(3);time.sleep(.03);result=slot.take(3);assert isinstance(result,ValueError);slot.close()


def test_take_joins_dispatch_before_commit_not_cpu_materialization():
    entered,finish=threading.Event(),threading.Event();results=[]
    def submit(i,b):entered.set();finish.wait(2);return 'CPU refs not ready'
    slot=NextPixelSlot(lambda i:'snapshot',submit,lambda x:None,2);slot.arm(2);assert entered.wait(1)
    t=threading.Thread(target=lambda:results.append(slot.take(2)));t.start();time.sleep(.02);assert not results
    finish.set();t.join(1);assert results==['CPU refs not ready'];slot.close()


def prepared_ticket(monkeypatch,shard,spec):
    ledger=ledger_handle(10**6);w=worker(monkeypatch,spec,ledger)
    monkeypatch.setattr(runtime.ray,'put',lambda x:copy.deepcopy(x))
    skeleton={k:copy.deepcopy(shard[k]) for k in ('partition','tokens','response_lengths','multimodal_train_inputs')}
    skeleton['_pixel_contract']={'nonce':'nonce','manifest':'manifest','plan':'plan'}
    key=shard_key('run',2,0,skeleton);out,ready=w.prepare(skeleton,key,'lease')
    ticket=runtime.PixelPreparationTicket(out,ready,key,spec['digest'],'node',ledger,'lease')
    return ticket,ledger,out


def test_pixels_sidecar_exact_with_small_commit_metadata_and_release(sample_shard,monkeypatch):
    shard,spec=sample_shard;ticket,ledger,out=prepared_ticket(monkeypatch,shard,spec)
    assert not isinstance(ticket,runtime.Box)
    box=runtime.bind_pixels(ticket,shard);assert 'multimodal_train_inputs' not in box.inner
    runtime.wait_prepared_shards([box],2,10,'run')
    merged=runtime.merge_pixels(box,box.inner,0)
    expected=materialize_shard(shard,spec)
    for key,v in expected['multimodal_train_inputs'][0].items():assert torch.equal(merged['multimodal_train_inputs'][0][key],v)
    for key in ['rewards','raw_reward','micro_batch_indices','partition']:assert merged[key]==shard[key]
    assert torch.equal(merged['loss_masks'][0],shard['loss_masks'][0])
    runtime.release_prepared_shards([box],10);assert box.pixel_ref is None and ledger.value.stats()['reserved']==0


@pytest.mark.parametrize('change',['image','tokens','partition','response_length'])
def test_bind_mismatch_fails_closed(sample_shard,monkeypatch,change):
    shard,spec=sample_shard;ticket,ledger,_=prepared_ticket(monkeypatch,shard,spec)
    if change=='image':shard['multimodal_train_inputs'][0]['__slime_lazy_multimodal_v1__']['images'][0]+='x'
    if change=='tokens':shard['tokens'][0][0]=42
    if change=='partition':shard['partition']=[1]
    if change=='response_length':shard['response_lengths']=[2]
    with pytest.raises(ValueError):runtime.bind_pixels(ticket,shard)
    runtime.discard_pixel_tickets([ticket],10);assert ledger.value.stats()['reserved']==0


@pytest.mark.parametrize('change',['rank','node','nonce','sidecar','tokens'])
def test_consumer_cannot_merge_wrong_sidecar(sample_shard,monkeypatch,change):
    shard,spec=sample_shard;ticket,ledger,_=prepared_ticket(monkeypatch,shard,spec);box=runtime.bind_pixels(ticket,shard);metadata=copy.deepcopy(box.inner)
    rank=1 if change=='rank' else 0
    if change=='node':box.node_id='wrong'
    if change=='nonce':metadata['_pixel_key']['pixel_contract']['nonce']='wrong'
    if change=='sidecar':box.pixel_ref['_pixel_key']=None
    if change=='tokens':metadata['tokens'][0][0]=99
    with pytest.raises(ValueError):runtime.merge_pixels(box,metadata,rank)
    runtime.discard_pixel_tickets([ticket],10)


def test_discard_never_refunds_running_producer_on_timeout(sample_shard,monkeypatch):
    shard,spec=sample_shard;ticket,ledger,_=prepared_ticket(monkeypatch,shard,spec)
    old=runtime.ray.get
    monkeypatch.setattr(runtime.ray,'get',lambda *a,**kw:(_ for _ in ()).throw(runtime.ray.exceptions.GetTimeoutError('still running')))
    with pytest.raises(runtime.ray.exceptions.GetTimeoutError):runtime.discard_pixel_tickets([ticket],.01)
    assert ticket.data is not None and ledger.value.stats()['reserved']>0
    monkeypatch.setattr(runtime.ray,'get',old);runtime.discard_pixel_tickets([ticket],1);assert ledger.value.stats()['reserved']==0


def rollout_worker(shard):
    from slime_bridge.rollout import AsyncPolarRolloutWorker, _CompletedGroup
    w=AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    w.config=NS(allow_mixed_policy_episode=True,rollout_admission_window=5,rollouts_per_policy=5,max_off_policy_steps=4)
    w._state_lock=threading.RLock();w._fatal_error=None;w._batch_size=2
    w.output_queue=queue.Queue();w._completed_buffer=deque();w._completed_by_rollout={};w._completed_buffer_size=0
    w._handoff_leased_groups=2;w._current_rollout_id=1;w._metrics={}
    for i in [9,2]:
        s=sample(copy.deepcopy(shard),i)
        g=_CompletedGroup(group_id=i,group=[s],samples=[s],task_id=f't{i}',submitted_rollout_id=2,policy_version=0,target_rollout_id=2,session_count=1)
        w.output_queue.put(g)
    return w


def test_peek_preserves_fifo_capacity_leases_and_no_annotations(sample_shard):
    shard,_=sample_shard;w=rollout_worker(shard)
    snapshot=w.snapshot_ready_pixel_batch(2)
    assert snapshot.data['rollout_ids']==[9,2]
    assert w._handoff_leased_groups==2 and w._completed_buffer_size==2 and w.output_queue.empty()
    assert w._current_rollout_id==1
    assert all('accepted_rollout_id' not in g.samples[0].metadata['polar'] for g in w._completed_by_rollout[2])
    actual=w.drain_completed(max_groups=2,rollout_id=2)
    assert [g.group_id for g in actual]==[9,2]
    assert pixel_batch([s for g in actual for s in g.samples]).manifest==snapshot.manifest
    assert w._handoff_leased_groups==4


def test_peek_incomplete_or_stale_does_not_consume(sample_shard):
    shard,_=sample_shard;w=rollout_worker(shard);w._batch_size=3
    assert w.snapshot_ready_pixel_batch(2) is None and w._completed_buffer_size==2
    w._batch_size=2;w.config.max_off_policy_steps=0
    assert w.snapshot_ready_pixel_batch(2) is None and w._completed_buffer_size==2


def test_pixel_dp_plan_equals_ordinary_plan_and_does_not_use_rewards(sample_shard):
    from slime.utils.dp_schedule import build_dp_schedule
    shard,_=sample_shard;samples=[sample(copy.deepcopy(shard),i) for i in [9,2,8,3]]
    data=pixel_batch(samples).data
    args=NS(use_dynamic_batch_size=False,micro_batch_size=1,max_tokens_per_gpu=None,balance_data=False,balance_by_flops=False)
    config=dict(dp_size=2,cp_size=1,vpp_size=1,microbatch_group_size_per_vp_stage=1)
    p=build_dp_schedule(args,config,[len(v) for v in data['tokens']],global_batch_size=4,rollout_indices=data['rollout_ids'])
    assert sorted(i for part in p[0] for i in part)==list(range(4))
    data['rewards']=[99,-100,0,.5]
    assert p==build_dp_schedule(args,config,[len(v) for v in data['tokens']],global_batch_size=4,rollout_indices=data['rollout_ids'])


def test_double_bind_rejected_but_partial_binding_can_be_discarded(sample_shard,monkeypatch):
    shard,spec=sample_shard;ticket,ledger,_=prepared_ticket(monkeypatch,shard,spec)
    box=runtime.bind_pixels(ticket,shard)
    with pytest.raises(ValueError):runtime.bind_pixels(ticket,shard)
    runtime.discard_pixel_tickets([ticket],10)
    assert ticket.released and ledger.value.stats()['reserved']==0


def test_telemetry_error_cannot_lose_submitted_tickets():
    submitted=threading.Event();discarded=[]
    def submit(*args):submitted.set();return 'owned tickets'
    def emit(*args):raise OSError('log disk full')
    slot=NextPixelSlot(lambda i:'snapshot',submit,discarded.append,1,emit)
    slot.arm(2);assert submitted.wait(1);slot.close();assert discarded==['owned tickets']


def test_closed_bound_box_cannot_silently_become_text_only(sample_shard,monkeypatch):
    from slime.utils.data import process_rollout_data
    shard,spec=sample_shard;ticket,ledger,_=prepared_ticket(monkeypatch,shard,spec)
    box=runtime.bind_pixels(ticket,shard);box.pixel_ref=None
    with pytest.raises(ValueError,match='missing'):process_rollout_data([box],0,1)
    runtime.discard_pixel_tickets([ticket],10)


def test_real_pinned_processor_sidecar_pixels_are_bitwise_equal(monkeypatch):
    import os,base64
    from io import BytesIO
    from pathlib import Path
    from PIL import Image
    from slime_bridge import adapter
    from slime.utils import mm_preprocess as util
    root=os.environ.get('EARLY_MM_TEST_PROCESSOR')
    if not root:
        pytest.skip('set EARLY_MM_TEST_PROCESSOR to a local audited OV2 processor for real-data parity')
    assert Path(root).is_dir()
    for name,value in {'SLIME_BRIDGE_PROCESSOR_MODEL':root,'SLIME_BRIDGE_MM_PRODUCER_MODE':'geometry',
         'SLIME_BRIDGE_OV2_PREPROCESS_RESIZE':'1','SLIME_BRIDGE_MULTIMODAL_TENSOR_DTYPE':'bf16',
         'SLIME_BRIDGE_LAZY_MULTIMODAL_TRAIN_INPUTS':'1','SLIME_BRIDGE_CPU_PREPROCESS_METADATA':'1',
         'SGLANG_MIN_PIXELS':'100352','SGLANG_MAX_PIXELS':'4000000'}.items():monkeypatch.setenv(name,value)
    imgs=[]
    for mode,size,fmt in [('RGB',(160,120),'JPEG'),('RGBA',(93,157),'PNG'),('L',(128,128),'PNG')]:
        image=Image.new(mode,size,100);buf=BytesIO();image.save(buf,format=fmt)
        imgs.append(base64.b64encode(buf.getvalue()).decode())
    prompt='<|im_start|>user\n'+('<|vision_start|><|image_pad|><|vision_end|>\n'*3)+'Compare these screenshots.\n<|im_end|>\n<|im_start|>assistant\n'
    _,value,ids=adapter._build_multimodal_fields(NS(metadata={'images':imgs,'prompt_text':prompt}))
    spec=util.capture_spec();shard={'tokens':[ids+[151645]],'response_lengths':[1],
      'multimodal_train_inputs':[value],'partition':[0],'rewards':[1.0],'raw_reward':[1.0],
      'total_lengths':[len(ids)+1],'micro_batch_indices':[[0]],'loss_masks':[[1]]}
    expected=util.materialize_shard(shard,spec)
    ledger=ledger_handle(30*1024**3);w=worker(monkeypatch,spec,ledger)
    monkeypatch.setattr(runtime.ray,'put',lambda x:copy.deepcopy(x))
    skeleton={k:copy.deepcopy(shard[k]) for k in ['tokens','response_lengths','multimodal_train_inputs','partition']}
    skeleton['_pixel_contract']={'nonce':'real3','manifest':'m','plan':'p'}
    key=shard_key('real',2,0,skeleton);result,receipt=w.prepare(skeleton,key,'real-lease')
    t=runtime.PixelPreparationTicket(result,receipt,key,spec['digest'],'node',ledger,'real-lease')
    box=runtime.bind_pixels(t,shard);merged=runtime.merge_pixels(box,box.inner,0)
    for name,tensor in expected['multimodal_train_inputs'][0].items():
        assert torch.equal(tensor,merged['multimodal_train_inputs'][0][name]),name
    runtime.release_prepared_shards([box],10);assert ledger.value.stats()['reserved']==0
    assert not torch.cuda.is_initialized()
