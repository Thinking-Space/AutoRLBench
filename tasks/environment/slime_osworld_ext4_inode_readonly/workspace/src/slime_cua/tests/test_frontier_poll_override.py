"""Only executes the launcher's single export statement; never submits a job."""
from pathlib import Path
import os,subprocess

def test_poll_default_and_explicit_override():
    root=Path(__file__).resolve().parents[1]
    lines=(root/'scripts/polar/run_four_node_scalecua_frontier_grpo.sh').read_text().splitlines()
    line=next(x for x in lines if x.startswith('export POLAR_POLL_INTERVAL='))
    for incoming,expected in [(None,'2'),('2','2'),('5','5')]:
        env={**os.environ,'BASH_ENV':''};env.pop('POLAR_POLL_INTERVAL',None)
        if incoming is not None:env['POLAR_POLL_INTERVAL']=incoming
        p=subprocess.run(['bash','-c',line+'; printf "%s" "$POLAR_POLL_INTERVAL"'],env=env,text=True,capture_output=True,check=True)
        assert p.stdout==expected
