from types import SimpleNamespace
import pytest
from slime_bridge.rollout import _require_format_quality,FormatErrorThresholdExceeded
from slime_bridge.outcome import OutcomeContractError,outcome_metrics
from test_format_failure_policy import result,convert,args
from slime_bridge.config import resolve_polar_slime_config

def metrics(n,b):return {'polar/format/normal_generation_attempt_count':n,'polar/format/normal_generation_broken_count':b}

@pytest.mark.parametrize('n,b',[(100,20),(5,1),(100,0),(0,0)])
def test_strict_above_only(n,b):_require_format_quality(SimpleNamespace(format_stop_threshold=.2),metrics(n,b))

@pytest.mark.parametrize('n,b',[(100,21),(5,2),(1,1)])
def test_one_batch_exceeds_and_throws_distinct_quality_exception(n,b):
 with pytest.raises(FormatErrorThresholdExceeded,match='FORMAT_ERROR_THRESHOLD_EXCEEDED'):_require_format_quality(SimpleNamespace(format_stop_threshold=.2),metrics(n,b))

@pytest.mark.parametrize('m',[{},metrics(1,2),metrics(float('inf'),1),metrics(1,float('nan'))])
def test_invalid_counter_is_contract_error_not_quality_fallback(m):
 with pytest.raises(OutcomeContractError):_require_format_quality(SimpleNamespace(format_stop_threshold=.2),m)

def test_disabled_is_backward_compatible():_require_format_quality(SimpleNamespace(),{})

def test_raw_counts_include_dropped_error_turns_but_exclude_server_abort():
 r=result();r.trajectory.traces[0].finish_reason='abort'
 m=outcome_metrics(convert(r,max_tokens=1))
 assert m['polar/format/raw_capture_attempt_count']==2
 assert m['polar/format/normal_generation_attempt_count']==1
 assert m['polar/format/normal_generation_broken_count']==1
 with pytest.raises(FormatErrorThresholdExceeded):_require_format_quality(SimpleNamespace(format_stop_threshold=.2),m)

def test_threshold_config_explicit_opt_in():
 a=args(polar_rollout_url='http://localhost',polar_task_template={'agent':{}},frontier_exclude_session_errors=True,polar_format_stop_threshold=.2)
 assert resolve_polar_slime_config(a).format_stop_threshold==.2
 for v in [-.2,float('nan'),float('inf'),1.1]:
  a.polar_format_stop_threshold=v
  with pytest.raises(ValueError):resolve_polar_slime_config(a)
