"""CPU-only regression for the real launcher condition; never submits a job."""
import os
from pathlib import Path
import subprocess

def test_mixed_policy_window_accepts_two_digit_values():
    root=Path(__file__).resolve().parents[1]
    source=(root/'scripts/polar/run_osworld_slime_grpo.sh').read_text()
    begin=source.index('    [[ "${POLAR_MAX_ASYNC_LEVEL}" =~')
    condition=source[begin:source.index(' || {',begin)]
    accepted={'2','5','9','10','19','20','100'}
    for value in [*sorted(accepted),'0','1','-1','1.5','abc','010','']:
        off=str(int(value)-1) if value.lstrip('-').isdigit() else '0'
        env={**os.environ,'BASH_ENV':'','POLAR_MAX_ASYNC_LEVEL':value,
             'POLAR_ROLLOUT_ADMISSION_WINDOW':value,'POLAR_ROLLOUTS_PER_POLICY':'null',
             'POLAR_MAX_OFF_POLICY_STEPS':off}
        result=subprocess.run(['bash','-c',condition],env=env,capture_output=True,text=True)
        assert (result.returncode==0)==(value in accepted),(value,result.stderr)
