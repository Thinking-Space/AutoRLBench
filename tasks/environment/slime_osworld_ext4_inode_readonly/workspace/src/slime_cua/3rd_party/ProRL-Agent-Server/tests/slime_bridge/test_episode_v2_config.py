from types import SimpleNamespace
import pytest
from slime_bridge.config import resolve_polar_slime_config

def config(**kw):
    return resolve_polar_slime_config(SimpleNamespace(polar_rollout_url="http://control:8080",
        polar_task_template={"agent":{}},polar_callback_enabled=False,**kw))

def test_default_legacy():
    c=config();assert c.result_transport=="legacy" and c.bulk_result_url is None

def test_explicit_v2():
    c=config(polar_result_transport="episode-v2",polar_bulk_result_url="http://bulk:8091/")
    assert c.bulk_result_url=="http://bulk:8091"

@pytest.mark.parametrize("url",[None,"", "file:///tmp", "http://user:secret@bulk:8091", "http://bulk:8091?a=b", "http://control:8080"])
def test_bad_bulk_endpoint(url):
    with pytest.raises(ValueError):config(polar_result_transport="episode-v2",polar_bulk_result_url=url)

@pytest.mark.parametrize("values",[
    {"polar_result_transport":"v3"},{"polar_episode_max_bytes":0},
    {"polar_episode_max_wire_bytes":-1},{"polar_episode_fetch_retries":11},
    {"polar_result_transport":"episode-v2","polar_bulk_result_url":"http://bulk:8091","polar_request_timeout":float('inf')},
])
def test_invalid_options(values):
    with pytest.raises(ValueError):config(**values)


def test_large_numeric_literal_and_url_surrogate_are_fatal():
    from slime_bridge.episode_transport import _decode_json,_url_component,EpisodeTransportError
    with pytest.raises(EpisodeTransportError):
        _decode_json(b'{"n":'+b'1'*5000+b'}','',10000)
    with pytest.raises(EpisodeTransportError):_url_component('\ud800')
