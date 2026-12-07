"""Run-scoped exact final parsed-argument gate; no loss or training-loop changes."""
from pathlib import Path
import hashlib,json,os,datetime,sys
R=Path(__file__).resolve().parents[1]
EXPECTED_SHA='4ac7454e9dceb2e5c2de186b3a5c0c66f87b8a089f3adbc195ee02d9aacdd9ae'
from slime_cua.polar import ov2_slime as ov2
original_factory=ov2._get_ov2_train_function

def checked_factory(async_train):
 def checked_train(args):
  raw=(R/'config/requested-final-args.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==EXPECTED_SHA,'requested args pin changed'
  want=json.loads(raw);want['mm_preprocess_early_window']=float(want['mm_preprocess_early_window']);actual={}
  for key,value in want.items():
   assert hasattr(args,key),('missing effective arg',key)
   got=getattr(args,key);actual[key]=got
   if key=='attention_backend':
    from megatron.core.transformer.enums import AttnBackend
    assert got is AttnBackend[value],(key,got,value)
    actual[key]=got.name
    continue
   if type(value) is bool:assert got is value,(key,got,value)
   else:assert got==value,(key,got,value)
  assert args.load==json.loads((R/'control/authorized-start.json').read_text())['checkpoint_source_path'] and args.ref_load=='/workspace/checkpoints/sft_iter15000'
  assert args.no_load_optim and args.no_load_rng and args.finetune and args.override_opt_param_scheduler and not args.use_checkpoint_opt_param_scheduler
  for scope in ('runtime','agent'):
   settings=args.polar_task_template[scope]['kwargs' if scope=='runtime' else 'settings']
   for key,value in {'format_error_retries':1,'generate_503_retries':8,'generate_503_retry_interval_seconds':10,'gui_action_timeout_seconds':30}.items():assert settings.get(key)==value,(scope,key,settings.get(key))
   assert 'empty_action_retries' not in settings
  assert args.polar_task_template['runtime']['kwargs']['bash_timeout_seconds']==180
  assert args.polar_task_template['metadata']['run_timeout_seconds']==2100
  assert args.polar_task_template['metadata']['evaluator_release']=='evaluator-robustness-20260921T174830Z'
  gate=args.polar_task_template['evaluator']['config']['require_success_termination_for_eval'];assert type(gate) is bool and gate is False,'success evaluator gate lost in final parsed args'
  assert args.polar_task_template['evaluator']['config']['non_success_termination_reward_coefficient']==0.5
  assert args.polar_step50_nonfailure_terminal_zero is True
  d={'status':'PASS','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'effective_args':actual,'require_success_termination_for_eval':gate,'load':args.load,'ref_load':args.ref_load,'request_sha256':EXPECTED_SHA,'check_only':os.getenv('SLIME_CUA_FINAL_ARGS_CHECK_ONLY')=='1','async_train':async_train}
  (R/'evidence').mkdir(parents=True,exist_ok=True)
  path=R/'evidence'/('final-parsed-args-before-submit.json' if d['check_only'] else 'final-parsed-args-live.json');tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(path)
  from slime.utils.mm_preprocess import validate_options
  validate_options(args)
  print('FINAL_PARSED_ARGUMENTS_MATCH_USER_REQUEST',flush=True)
  if d['check_only']:return
  assert not (R/'control/USER_STOP_REQUESTED').exists()
  return original_factory(async_train)(args)
 return checked_train
ov2._get_ov2_train_function=checked_factory
ov2.main()
