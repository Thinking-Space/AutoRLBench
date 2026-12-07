from types import SimpleNamespace
import threading
import pytest
from slime_bridge.rollout import AsyncPolarRolloutWorker

def worker(window, start=0, stop=1000):
    w=AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    w.args=SimpleNamespace(num_rollout=stop)
    w._state_lock=threading.RLock()
    w._admission_paused=False;w._admission_in_progress=0;w._policy_version=start
    w._admission_window_start_rollout=start;w._policy_admitted_groups=16*window;w._batch_size=16
    w._completed_buffer_size=0;w._handoff_leased_groups=0;w._metrics={}
    w.output_queue=SimpleNamespace(qsize=lambda:0)
    w.deferred_queue=SimpleNamespace(empty=lambda:True,qsize=lambda:0)
    w.config=SimpleNamespace(max_concurrency=16*window,max_session_concurrency=128*window,
         max_async_level=window,rollouts_per_policy=None,rollout_admission_window=window,
         allow_mixed_policy_episode=True,max_off_policy_steps=window-1)
    return w

@pytest.mark.parametrize('window',[5,10,20])
def test_one_successful_update_opens_only_one_batch(window):
    w=worker(window)
    assert not w._begin_admission({},0)
    for version in range(1,14):
        w.update_policy_version(version)
        assert w._policy_admitted_groups==16*(window-1)
        for _ in range(16):
            assert w._begin_admission({},0)
            target=w._admission_window_start_rollout+w._policy_admitted_groups//16
            assert target==version+window-1
            w._policy_admitted_groups+=1;w._end_admission()
        assert not w._begin_admission({},0)
        w.update_policy_version(version);w.update_policy_version(version-1)
        assert not w._begin_admission({},0)

@pytest.mark.parametrize('window',[5,10,20])
def test_owned_prepared_groups_still_consume_capacity(window):
    w=worker(window);w._handoff_leased_groups=16*window
    w.update_policy_version(1);assert not w._begin_admission({},0)
    w._handoff_leased_groups-=16;active={}
    for _ in range(16):
        assert w._begin_admission(active,0)
        w._policy_admitted_groups+=1;w._end_admission();active[object()]=None
    assert not w._begin_admission(active,0)

@pytest.mark.parametrize('window',[5,10,20])
def test_no_new_batch_beyond_training_end(window):
    w=worker(window,start=1000-window,stop=1000)
    w.update_policy_version(1001-window)
    assert not w._begin_admission({},0)


def test_window20_full_remaining_horizon_from100():
    w=worker(20,start=100,stop=1000)
    w._policy_admitted_groups=0
    seen=[]
    for version in range(100,1001):
        w.update_policy_version(version)
        count=0
        while w._begin_admission({},0):
            seen.append(w._admission_window_start_rollout+w._policy_admitted_groups//16)
            w._policy_admitted_groups+=1
            w._end_admission();count+=1
        assert count==(320 if version==100 else 16 if version<981 else 0)
    from collections import Counter
    assert Counter(seen)==Counter({i:16 for i in range(100,1000)})
    assert len(seen)*8==900*128


def test_actual_config_resolves20_without_changing_batch_or_deadlines():
    from test_config import _args
    from slime_bridge.config import resolve_polar_slime_config
    c=resolve_polar_slime_config(_args(polar_max_async_level=20,
        polar_rollout_admission_window=20,polar_allow_mixed_policy_episode=True,
        polar_max_off_policy_steps=19,rollout_batch_size=16,n_samples_per_prompt=8,
        update_weights_interval=1,polar_poll_interval=5,polar_request_timeout=21600))
    assert c.max_concurrency==320 and c.max_session_concurrency==2560
    assert c.max_async_level==20 and c.rollout_admission_window==20
    assert c.max_off_policy_steps==19 and c.poll_interval==5
    assert c.request_timeout==21600 and c.rollouts_per_policy is None
