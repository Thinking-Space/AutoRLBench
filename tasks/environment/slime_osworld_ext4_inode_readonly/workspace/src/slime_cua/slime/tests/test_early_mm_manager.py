"""Execute real manager methods without importing/starting GPU serving or Ray."""
import ast
import copy
import logging
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest
import torch

from slime.ray import mm_preprocess as runtime
from slime.utils.types import Sample
from slime.utils.early_mm import pixel_batch
from slime.utils.dp_schedule import build_dp_schedule
from slime.observability.rollout_data_utils import tensorize_rollout_data_for_training
from test_mm_preprocess import sample_shard
from test_mm_preprocess_runtime import worker,ledger_handle,Remote


def actual_manager_class():
    path=Path(__file__).parents[1]/'slime/ray/rollout.py'
    tree=ast.parse(path.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RolloutManager')
    cls.decorator_list=[]
    ns=dict(Any=Any,Sample=Sample,ray=runtime.ray,threading=threading,uuid=uuid,time=time,
       logger=logging.getLogger(__name__),build_dp_schedule=build_dp_schedule,
       tensorize_rollout_data_for_training=tensorize_rollout_data_for_training,
       get_source=lambda s:'test',set_current_rollout_id=lambda i:None,_lightweight_scalar_metrics=lambda x:x or {},
       build_rollout_group_records=lambda *x:[],append_lightweight_debug=lambda x:None,
       save_debug_rollout_data=lambda *a,**kw:None,log_rollout_data=lambda *x:None)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(path),'exec'),ns)
    return ns['RolloutManager']


def setup(shard,spec,monkeypatch,text=False):
    ledger=ledger_handle(10**6);w=worker(monkeypatch,spec,ledger)
    monkeypatch.setattr(runtime.ray,'put',lambda v:copy.deepcopy(v))
    dispatcher=runtime.CpuPreprocessDispatcher.__new__(runtime.CpuPreprocessDispatcher)
    dispatcher.closed=False;dispatcher.run_id='run';dispatcher.spec=spec
    dispatcher.mapping={i:(NS(prepare=Remote(w.prepare)),ledger,'node') for i in range(2)}
    m=actual_manager_class().__new__(actual_manager_class())
    m.args=NS(ci_test=False,use_fault_tolerance=False,save_debug_rollout_data=None,debug_rollout_only=False,
       rollout_top_p=1.,use_dynamic_batch_size=False,micro_batch_size=1,balance_data=False,balance_by_flops=False,
       global_batch_size=4,rollout_data_transport='object-store',mm_preprocess_mode='node-prefetch',
       mm_preprocess_timeout=1,mm_preprocess_early_next_batch=True,num_rollout=4)
    m.train_parallel_config=dict(dp_size=2,cp_size=1,vpp_size=1,microbatch_group_size_per_vp_stage=1)
    m._cpu_preprocessor=dispatcher;m._early_pixels=None;m._pixel_transaction=None;m._generation_lock=threading.Lock()
    m.health_monitoring_resume=lambda:None;m.custom_convert_samples_to_train_data_func=None
    m.events=[]
    def post(args,samples):
        m.events.append('feedback')
        return [s.reward for s in samples],[s.reward-.5 for s in samples]
    m.custom_reward_post_process_func=post
    samples=[Sample(group_index=i,index=i,rollout_id=i,tokens=shard['tokens'][0].tolist(),response_length=1,
       reward=float(i%2),loss_mask=[i%2],status=Sample.Status.COMPLETED,
       multimodal_train_inputs=None if text else copy.deepcopy(shard['multimodal_train_inputs'][0]),
       metadata={'polar':{'session_id':f's{i}','trace_index':0},'frontier_sampling':{'task_id':f't{i}'}}) for i in [9,2,8,3]]
    def get(rollout_id):
        m.events.append('quality_gate');return copy.deepcopy(samples),{}
    m._get_rollout_data=get
    return m,samples,ledger


def equal(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b);return
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b


@pytest.mark.parametrize('text',[False,True])
def test_actual_generate_preserves_metadata_packing_and_pixels(sample_shard,monkeypatch,text):
    from slime.utils.data import process_rollout_data
    shard,spec=sample_shard;m,samples,ledger=setup(shard,spec,monkeypatch,text)
    old=m.generate(2);old_data=[process_rollout_data(old,r,2) for r in range(2)]
    runtime.release_prepared_shards(old,1);assert ledger.value.stats()['reserved']==0
    m.events=[];prepared=m._prepare_pixel_batch(2,pixel_batch(samples));assert m.events==[]
    m._early_pixels=NS(take=lambda i:prepared)
    new=m.generate(2)
    assert m.events==['quality_gate','feedback']
    runtime.wait_prepared_shards(new,2,1,'run')
    new_data=[process_rollout_data(new,r,2) for r in range(2)]
    equal(old_data,new_data)
    runtime.release_prepared_shards(new,1);assert ledger.value.stats()['reserved']==0


def test_rejected_next_batch_never_commits_and_drains_pixels(sample_shard,monkeypatch):
    shard,spec=sample_shard;m,samples,ledger=setup(shard,spec,monkeypatch)
    prepared=m._prepare_pixel_batch(2,pixel_batch(samples))
    assert ledger.value.stats()['reserved']>0 and m.events==[]
    m._early_pixels=NS(take=lambda i:prepared)
    def reject(**kwargs):raise RuntimeError('original format gate')
    m._get_rollout_data=reject
    with pytest.raises(RuntimeError,match='original format gate'):m.generate(2)
    assert m.events==[] and ledger.value.stats()['reserved']==0


def test_partial_bind_failure_drains_all_not_yet_delivered_refs(sample_shard,monkeypatch):
    shard,spec=sample_shard;m,samples,ledger=setup(shard,spec,monkeypatch)
    prepared=m._prepare_pixel_batch(2,pixel_batch(samples));m._early_pixels=NS(take=lambda i:prepared)
    bind=runtime.bind_pixels
    def fail_second(ticket,data):
        if ticket.key['dp_rank']==1:raise RuntimeError('second bind failed')
        return bind(ticket,data)
    monkeypatch.setattr(runtime,'bind_pixels',fail_second)
    with pytest.raises(RuntimeError,match='second bind failed'):m.generate(2)
    assert ledger.value.stats()['reserved']==0
    assert all(t.released for t in prepared['tickets'])


def test_partial_submission_failure_drains_successful_producers(sample_shard,monkeypatch):
    shard,spec=sample_shard;m,samples,ledger=setup(shard,spec,monkeypatch)
    submit=m._cpu_preprocessor.submit_pixels
    def fail_second(rid,rank,*args):
        if rank==1:raise RuntimeError('second submit failed')
        return submit(rid,rank,*args)
    m._cpu_preprocessor.submit_pixels=fail_second
    with pytest.raises(RuntimeError,match='second submit failed'):m._prepare_pixel_batch(2,pixel_batch(samples))
    assert ledger.value.stats()['reserved']==0 and not m.events
