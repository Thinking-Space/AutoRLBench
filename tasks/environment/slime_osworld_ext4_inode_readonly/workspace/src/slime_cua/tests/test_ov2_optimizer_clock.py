from __future__ import annotations
import copy
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import pytest

FILE = Path(__file__).resolve().parents[1] / 'src/slime_cua/polar/ov2_optimizer_clock.py'
spec = importlib.util.spec_from_file_location('candidate_clock', FILE)
clock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clock)

class FakeAdam:
    capturable = False
    def __init__(self, groups): self.param_groups = groups


def group(wd, active=True, step=None):
    g = dict(wd_mult=wd, lr_mult=1., is_expert_parallel=False, is_decoupled_lr=False,
             lr=3e-6, max_lr=3e-6, min_lr=0., betas=(.9,.999), eps=1e-8,
             weight_decay=0., bias_correction=True, params=[object()] if active else [])
    if step is not None: g['step'] = step
    return g


def owner(active0, step0, step1=70):
    return SimpleNamespace(optimizer=FakeAdam([group(0.,active0,step0),group(1.,True,step1)]),
                           ddp_config=SimpleNamespace(use_custom_fsdp=False))


def state(o):
    return {'optimizer':{'param_groups':[{k:v for k,v in g.items() if k!='params'} for g in o.optimizer.param_groups]},
            'param_state_sharding_type':clock.SHARDING_TYPE,'param_state':{'tensor_sentinel':object()}}


def reports(owners, states, mode):
    return [clock._local_report(o,s,mode,FakeAdam) for o,s in zip(owners,states)]


def canonical_pair(active0=False, step0=None, other_step=7):
    owners=[owner(active0,step0),owner(True,other_step)]
    states=[state(o) for o in owners]
    rr=reports(owners,states,'save')
    return owners, states, [clock.canonical_save(o,s,FakeAdam,lambda *_:rr) for o,s in zip(owners,states)]


def test_missing_empty_rank_clock_is_filled_without_touching_optimizer_or_tensor_payload():
    owners, raw, fixed=canonical_pair()
    assert [g.get('step') for g in owners[0].optimizer.param_groups]==[None,70]
    assert 'step' not in raw[0]['optimizer']['param_groups'][0]
    assert fixed[0]['optimizer']['param_groups'][0]['step']==7
    assert fixed[0][clock.CONTRACT_KEY]==fixed[1][clock.CONTRACT_KEY]
    assert fixed[0][clock.CONTRACT_KEY]['groups'][0]['active_ranks']==1
    for original,new in zip(raw,fixed):
        assert original is not new and original['optimizer'] is not new['optimizer']
        assert original['param_state'] is new['param_state']
    assert fixed[0]['optimizer']['param_groups'][1]['step']==70


def test_stale_inactive_rank_clock_is_not_used_as_max_or_global_label():
    owners,raw,fixed=canonical_pair(step0=9999)
    assert fixed[0]['optimizer']['param_groups'][0]['step']==7
    assert owners[0].optimizer.param_groups[0]['step']==9999

@pytest.mark.parametrize('value',[None,-1,True,1.5,float('inf'),float('nan')])
def test_active_missing_or_invalid_clock_collectively_rejected(value):
    owners=[owner(False,None),owner(True,value)];states=[state(x) for x in owners]
    rr=reports(owners,states,'save')
    for o,s in zip(owners,states):
        with pytest.raises(clock.OptimizerClockError):clock.canonical_save(o,s,FakeAdam,lambda *_:rr)


def test_different_active_clocks_fail_not_max():
    owners=[owner(True,6),owner(True,7)];states=[state(o) for o in owners];rr=reports(owners,states,'save')
    for o,s in zip(owners,states):
        with pytest.raises(clock.OptimizerClockError,match='disagree'):clock.canonical_save(o,s,FakeAdam,lambda *_:rr)


def test_per_group_clocks_may_be_different_but_preserved():
    owners,raw,fixed=canonical_pair()
    assert [g['step'] for g in fixed[1]['optimizer']['param_groups']]==[7,70]
    rr=reports(owners,fixed,'load')
    for o,s in zip(owners,fixed):clock.validate_restore(o,s,FakeAdam,lambda *_:rr)


def test_certified_clock_restores_after_dp_reshard_with_different_active_rank_count():
    _,_,fixed=canonical_pair()
    owners=[owner(False,None),owner(True,None),owner(True,None)]
    states=[copy.deepcopy(fixed[0]) for _ in owners];rr=reports(owners,states,'load')
    for o,s in zip(owners,states):clock.validate_restore(o,s,FakeAdam,lambda *_:rr)

@pytest.mark.parametrize('mutation',[
    lambda s:s.pop(clock.CONTRACT_KEY),
    lambda s:s.pop('param_state_sharding_type'),
    lambda s:s['optimizer']['param_groups'][0].pop('step'),
    lambda s:s['optimizer']['param_groups'][0].update(step=8),
    lambda s:s[clock.CONTRACT_KEY].update(schema_version=True),
    lambda s:s[clock.CONTRACT_KEY].update(dp_world_size=0),
    lambda s:s[clock.CONTRACT_KEY]['groups'][0].update(active_ranks=3),
    lambda s:s[clock.CONTRACT_KEY]['groups'][0].update(step=True),
    lambda s:s[clock.CONTRACT_KEY]['groups'][0].update(identity={}),
    lambda s:s['optimizer']['param_groups'].reverse(),
    lambda s:s['optimizer']['param_groups'].pop(),
])
def test_one_rank_bad_native_restore_fails_all_members(mutation):
    owners,_,fixed=canonical_pair();mutation(fixed[1]);rr=reports(owners,fixed,'load')
    for o,s in zip(owners,fixed):
        with pytest.raises(clock.OptimizerClockError):clock.validate_restore(o,s,FakeAdam,lambda *_:rr)


def test_different_certificates_with_self_consistent_clocks_fail_collectively():
    owners,_,fixed=canonical_pair();fixed[1]['optimizer']['param_groups'][0]['step']=8;fixed[1][clock.CONTRACT_KEY]['groups'][0]['step']=8
    rr=reports(owners,fixed,'load')
    for o,s in zip(owners,fixed):
        with pytest.raises(clock.OptimizerClockError):clock.validate_restore(o,s,FakeAdam,lambda *_:rr)


def test_hyperparameter_rank_drift_fails_and_current_load_lr_need_not_match_saved_lr():
    owners,raw,fixed=canonical_pair();raw[1]['optimizer']['param_groups'][1]['lr']=4e-6
    with pytest.raises(clock.OptimizerClockError,match='hyperparameters'):clock._consensus(reports(owners,raw,'save'),'save')
    for o in owners:
        for g in o.optimizer.param_groups:g['lr']=0.  # Scheduler initialization can differ from restore.
    clock._consensus(reports(owners,fixed,'load'),'load')


def test_globally_inactive_group_requires_unambiguous_history_and_cannot_become_active_silently():
    owners=[owner(False,None),owner(False,None)];states=[state(o) for o in owners];rr=reports(owners,states,'save')
    fixed=[clock.canonical_save(o,s,FakeAdam,lambda *_:rr) for o,s in zip(owners,states)]
    assert fixed[0][clock.CONTRACT_KEY]['groups'][0]['step'] is None
    clock._consensus(reports(owners,fixed,'load'),'load')
    owners[1]=owner(True,None)
    with pytest.raises(clock.OptimizerClockError):clock._consensus(reports(owners,fixed,'load'),'load')
    owners=[owner(False,1),owner(False,2)];states=[state(o) for o in owners]
    with pytest.raises(clock.OptimizerClockError):clock._consensus(reports(owners,states,'save'),'save')


def fake_class():
    class FakeDO:
        def __init__(self):
            self.optimizer=owner(True,7).optimizer;self.ddp_config=SimpleNamespace(use_custom_fsdp=False);self.loads=0;self.fail_template=False
        def state_dict(self):return {'optimizer':{'param_groups':[{k:v for k,v in g.items() if k!='params'} for g in self.optimizer.param_groups]}}
        def sharded_state_dict(self,model_sharded_state_dict,is_loading=False,sharding_type='fully_sharded_model_space'):
            if is_loading:
                self.load_state_dict(self.state_dict())
                if self.fail_template:raise RuntimeError('template failure')
            result=self.state_dict();result['param_state_sharding_type']=sharding_type;result['param_state']=model_sharded_state_dict;return result
        def load_state_dict(self,state_dict):self.loads+=1;return 'original-return'
    return FakeDO


def test_only_native_boundaries_collect_and_internal_allocation_is_not_restore():
    cls=fake_class();calls=[]
    def gather(o,r):calls.append(r['mode']);return [r]
    ordinary=cls.state_dict;original_save=cls.sharded_state_dict;original_load=cls.load_state_dict
    clock.patch_optimizer_class(cls,FakeAdam,gather);x=cls()
    assert cls.state_dict is ordinary
    x.state_dict();assert calls==[]
    x.sharded_state_dict({},True);assert calls==[] and x.loads==1
    assert not hasattr(x,'_ov2_optimizer_clock_template_initializing')
    saved=x.sharded_state_dict({},False);assert calls==['save']
    assert x.load_state_dict(saved)=='original-return' and calls==['save','load']
    assert cls.sharded_state_dict.__wrapped__ is original_save and cls.load_state_dict.__wrapped__ is original_load
    before=(cls.sharded_state_dict,cls.load_state_dict);clock.patch_optimizer_class(cls,FakeAdam,gather);assert before==(cls.sharded_state_dict,cls.load_state_dict)


def test_template_exception_cleans_internal_permission_and_external_missing_marker_never_bypasses():
    cls=fake_class();calls=[]
    def gather(o,r):calls.append(r['mode']);return [r]
    clock.patch_optimizer_class(cls,FakeAdam,gather);x=cls();x.fail_template=True
    with pytest.raises(RuntimeError,match='template failure'):x.sharded_state_dict({},True)
    assert not hasattr(x,'_ov2_optimizer_clock_template_initializing')
    before=x.loads
    for bad in [{},None,x.state_dict()]:
        with pytest.raises(clock.OptimizerClockError):x.load_state_dict(bad)
    assert x.loads==before and calls==['load']*3


def test_foreign_replacement_and_changed_installer_implementation_rejected():
    cls=fake_class();g=lambda o,r:[r];clock.patch_optimizer_class(cls,FakeAdam,g)
    with pytest.raises(clock.OptimizerClockError):clock.patch_optimizer_class(cls,FakeAdam,lambda o,r:[r])
    cls.load_state_dict=lambda *a:None
    with pytest.raises(clock.OptimizerClockError):clock.patch_optimizer_class(cls,FakeAdam,g)

@pytest.mark.parametrize('bad',[
    {'optimizer':'sgd'},{'tensor_model_parallel_size':2},{'pipeline_model_parallel_size':2},
    {'context_parallel_size':2},{'expert_model_parallel_size':2},{'async_save':True},{'enable_gloo_process_groups':False},
])
def test_unsupported_install_configuration_fails_before_optimizer_import(bad):
    args=dict(use_distributed_optimizer=True,optimizer='adam',enable_gloo_process_groups=True);args.update(bad)
    with pytest.raises(clock.OptimizerClockError):clock.install_ov2_optimizer_clock_contract(SimpleNamespace(**args))


def test_non_distributed_converter_is_unchanged():clock.install_ov2_optimizer_clock_contract(SimpleNamespace())


def gloo_worker(rank,initfile,outdir):
    import torch.distributed as dist
    dist.init_process_group('gloo',init_method='file://'+initfile,rank=rank,world_size=2)
    result=[]
    try:
        for case in ['missing-empty','stale-empty','active-conflict','load-missing','load-shape']:
            o=owner(rank==1,7 if rank==1 else (999 if case=='stale-empty' else None));o.data_parallel_group_gloo=dist.group.WORLD
            if case=='active-conflict':o.optimizer.param_groups[0]=group(0.,True,6+rank)
            s=state(o)
            try:
                fixed=clock.canonical_save(o,s,FakeAdam)
                if case=='load-missing' and rank==1:fixed.pop(clock.CONTRACT_KEY)
                if case=='load-shape' and rank==1:fixed['optimizer']['param_groups'].pop()
                clock.validate_restore(o,fixed,FakeAdam)
                result.append({'case':case,'result':'PASS','steps':[g.get('step') for g in fixed['optimizer']['param_groups']]})
            except clock.OptimizerClockError as exc:result.append({'case':case,'result':'REJECT','error':str(exc)})
            dist.barrier()
        Path(outdir,f'rank{rank}.json').write_text(json.dumps(result,indent=2))
    finally:dist.destroy_process_group()


def test_real_two_process_gloo_collective_success_and_all_rank_failure(tmp_path):
    ctx=mp.get_context('spawn');procs=[ctx.Process(target=gloo_worker,args=(r,str(tmp_path/'pg'),str(tmp_path))) for r in range(2)]
    for p in procs:p.start()
    try:
        for p in procs:p.join(60)
        assert all(p.exitcode==0 for p in procs),[p.exitcode for p in procs]
    finally:
        for p in procs:
            if p.is_alive():p.terminate();p.join(5)
    results=[json.loads((tmp_path/f'rank{r}.json').read_text()) for r in range(2)]
    assert results[0]==results[1]
    assert [r['result'] for r in results[0]]==['PASS','PASS','REJECT','REJECT','REJECT']
    assert results[0][0]['steps']==[7,70] and results[0][1]['steps']==[7,70]


def test_inherited_patch_is_not_stacked_and_foreign_preexisting_wrapper_rejected():
    import functools
    base=fake_class();calls=[]
    def gather(o,r):calls.append(r['mode']);return [r]
    clock.patch_optimizer_class(base,FakeAdam,gather)
    class Child(base):pass
    clock.patch_optimizer_class(Child,FakeAdam,gather)
    Child().sharded_state_dict({})
    assert calls==['save']
    cls=fake_class();original=cls.sharded_state_dict
    @functools.wraps(original)
    def foreign(*args,**kwargs):return original(*args,**kwargs)
    cls.sharded_state_dict=foreign
    with pytest.raises(clock.OptimizerClockError,match='pre-existing'):clock.patch_optimizer_class(cls,FakeAdam,gather)


def test_offline_common_state_validator_needs_no_owner_or_collective():
    _,_,fixed=canonical_pair()
    assert clock.validate_saved_clock_contract(fixed[0]) is fixed[0][clock.CONTRACT_KEY]
    legacy=copy.deepcopy(fixed[0]);legacy.pop(clock.CONTRACT_KEY)
    with pytest.raises(clock.OptimizerClockError):clock.validate_saved_clock_contract(legacy)
    corrupted=copy.deepcopy(fixed[0]);corrupted[clock.CONTRACT_KEY]['groups'][0]['identity']['is_expert_parallel']=0
    with pytest.raises(clock.OptimizerClockError):clock.validate_saved_clock_contract(corrupted)


def test_real_ov2_callsite_runs_clock_installer_before_converter_early_return(monkeypatch):
    import ast,sys,types,typing
    source=FILE.with_name('ov2_slime.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='install_ov2_slime_weight_converter')
    calls=[]
    for name in ['slime_cua','slime_cua.polar','slime','slime.backends','slime.backends.megatron_utils']:
        m=types.ModuleType(name);m.__path__=[];monkeypatch.setitem(sys.modules,name,m)
    m=types.ModuleType('slime_cua.polar.ov2_optimizer_clock');m.install_ov2_optimizer_clock_contract=lambda a:calls.append(a)
    monkeypatch.setitem(sys.modules,m.__name__,m)
    for suffix in ['megatron_to_hf','checkpoint']:
        mod=types.ModuleType('slime.backends.megatron_utils.'+suffix);mod._slime_cua_ov2_installed=True
        monkeypatch.setitem(sys.modules,mod.__name__,mod)
    ns={'Any':typing.Any,'OV2_MODEL_NAME':'llava-onevision2-4b-p16m2'}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(FILE.with_name('ov2_slime.py')),'exec'),ns)
    a=SimpleNamespace(model_name=ns['OV2_MODEL_NAME'],use_distributed_optimizer=True)
    ns['install_ov2_slime_weight_converter'](a)
    assert calls==[a]
    with pytest.raises(ValueError):ns['install_ov2_slime_weight_converter'](SimpleNamespace(model_name='wrong'))
    assert calls==[a]
