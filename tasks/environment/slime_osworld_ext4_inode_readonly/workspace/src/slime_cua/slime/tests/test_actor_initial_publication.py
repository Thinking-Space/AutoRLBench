"""CPU-only source-method harness; no imports of Ray/CUDA, no production changes.
The real init tail, load_other_checkpoint, _switch_model, updater constructor,
and updater parameter iterator are compiled directly from installed source.
Tensor copies/checkpoint IO/distributed gather/HF conversion are scalar stubs.
"""
import ast,copy,hashlib,json
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
AP=ROOT/'slime/backends/megatron_utils/actor.py'
UP=ROOT/'slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py'

def getclass(path,name):return next(x for x in ast.parse(path.read_text()).body if isinstance(x,ast.ClassDef) and x.name==name)
def method(cls,name):
 x=copy.deepcopy(next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name==name));x.decorator_list=[];return x
ac=getclass(AP,'MegatronTrainRayActor');uc=getclass(UP,'UpdateWeightFromDistributed')
init=method(ac,'init')
idx=next(i for i,x in enumerate(init.body) if isinstance(x,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='weights_backuper' for t in x.targets))
init.body=ast.parse('start_rollout_id=200').body+init.body[idx:]
actor_ast=ast.ClassDef(name='ActorHarness',bases=[],keywords=[],body=[init,method(ac,'load_other_checkpoint'),method(ac,'_switch_model')],decorator_list=[])
updater_ast=ast.ClassDef(name='UpdaterHarness',bases=[],keywords=[],body=[method(uc,'__init__'),method(uc,'_iter_non_expert_chunks')],decorator_list=[])
class ScalarTensor:
 def __init__(self,value):self.value=value
 def numel(self):return 1
 def element_size(self):return 8
class Backuper:
 def __init__(self,source_getter):self.source=source_getter;self.data={}
 @property
 def backup_tags(self):return list(self.data)
 def backup(self,tag):self.data[tag]={n:ScalarTensor(t.value) for n,t in self.source()}
 def get(self,tag):return self.data[tag]
 def restore(self,tag):
  for n,t in self.source():t.value=self.data[tag][n].value

def names(args,model):return iter([('weight',model[0].weight)])
def load(model,*args,**kw):model[0].weight.value=15000;return 0,0
ns={'TensorBackuper':Backuper,'named_params_and_buffers':names,'clear_memory':lambda:None,'load_checkpoint':load,'all_gather_param':lambda name,t:t,'convert_to_hf':lambda args,model_name,n,t,quant:[(n,t)]}
code=ast.fix_missing_locations(ast.Module(body=ast.parse('from __future__ import annotations').body+[updater_ast,actor_ast],type_ignores=[]));exec(compile(code,str(AP)+'[extracted CPU harness]','exec'),ns)
U=ns['UpdaterHarness'];A=ns['ActorHarness']
def factory(args,model,weights_getter,**kw):
 assert args.update_weight_mode=='full' and args.update_weight_transport=='nccl' and not args.colocate
 u=U(args,model,weights_getter,**kw);u._is_pp_src_rank=True;return u
ns['create_weight_updater']=factory
import pytest
results=[]
@pytest.mark.parametrize("with_ref,offload,manual_restore", [(False,False,False),(True,False,False),(True,True,False),(True,False,True)])
def test_initial_publication_always_exports_actor(with_ref,offload,manual_restore):
 a=A();a.args=SimpleNamespace(load='actor199',ref_load='ref15000',no_load_optim=None,no_load_rng=None,finetune=False,ckpt_step=None,ref_ckpt_step=None,keep_old_actor=False,offload_train=offload,vocab_size=151936,model_name='ov2',rollout_data_postprocess_path=None,update_weight_buffer_size=536870912,update_weight_mode='full',update_weight_transport='nccl',colocate=False)
 a.model=[SimpleNamespace(weight=ScalarTensor(199))];a.hf_config=SimpleNamespace();a.prof=SimpleNamespace(on_init_end=lambda:None);a.sleep=lambda:None
 a.init(a.args,'actor',with_ref=with_ref,with_opd_teacher=False)
 before=a._active_model_tag
 if manual_restore:a._switch_model('actor')
 values=[t.value for chunk in a.weight_updater._iter_non_expert_chunks() for _,t in chunk]
 expected=199
 assert values==[expected]
 results.append({'with_ref':with_ref,'offload_train':offload,'manual_restore_in_harness_only':manual_restore,'active_tag_after_init':before,'actor_backup_scalar':a.weights_backuper.get('actor')['weight'].value,'distributed_export_scalar':values[0],'expected_actor_scalar':199,'exports_actor':values==[199]})
