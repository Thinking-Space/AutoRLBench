"""Actual export/allowlist/embedded Python renderer, never execute a launcher."""
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml

from test_budget_split_grpo_policy import a
from slime_bridge.config import resolve_polar_slime_config

ROOT = Path(__file__).resolve().parents[1]
KEY = 'POLAR_FORMAT_FAILURE_TRAIN_ENTIRE_TRAJECTORY'


@pytest.mark.parametrize('value,expected', [(None, False), ('false', False), ('true', True), ('0', False), ('1', True)])
def test_launcher_default_export_allowlist_and_rendered_config(tmp_path, value, expected):
    shell = (ROOT / 'scripts/polar/run_osworld_slime_grpo.sh').read_text()
    export = next(line for line in shell.splitlines() if line.startswith('export ' + KEY + '='))
    allowlist = '\n'.join(line for line in shell.splitlines() if line.startswith(('TEMPLATE_VARS=', 'TEMPLATE_VARS+=')))
    assert '${' + KEY + '}' in allowlist
    template = (ROOT / 'configs/polar/osworld_scalecua_mage_hybrid_slime_grpo.yaml').read_text()
    field = next(line for line in template.splitlines() if line.startswith('polar_format_failure_train_entire_trajectory:'))
    marker = '"${PYTHON_BIN}" - "${CUSTOM_CONFIG_TEMPLATE}" "${CUSTOM_CONFIG_PATH}" "${TEMPLATE_VARS}" <<\'PY\'\n'
    assert shell.count(marker) == 1
    renderer = shell.split(marker, 1)[1].split('\nPY\n', 1)[0]
    source, destination = tmp_path / 'in.yaml', tmp_path / 'out.yaml'
    source.write_text(field+'\n')
    env = {**os.environ, 'BASH_ENV': '', 'CUDA_VISIBLE_DEVICES': '', 'TORCHDYNAMO_DISABLE': '1', 'TORCHINDUCTOR_COMPILE_THREADS': '1',
           'PYTHON_BIN': sys.executable, 'CUSTOM_CONFIG_TEMPLATE': str(source), 'CUSTOM_CONFIG_PATH': str(destination)}
    for name in re.findall(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}', allowlist):
        env.setdefault(name, '')
    for name in ['POLAR_RESULT_TRANSPORT', 'POLAR_BULK_RESULT_URL', 'POLAR_EPISODE_MAX_BYTES', 'POLAR_EPISODE_MAX_WIRE_BYTES', 'POLAR_EPISODE_FETCH_RETRIES']:
        env.pop(name, None)
    env.pop(KEY, None)
    if value is not None:
        env[KEY] = value
    # Only inert export/allowlist + exact renderer. No source/Ray/GPU/lifecycle/network.
    script = '\n'.join(['set -eu', export, allowlist, marker+renderer+'\nPY'])
    subprocess.run(['bash', '-c', script], text=True, capture_output=True, env=env, check=True)
    rendered = destination.read_text()
    parsed = yaml.safe_load(rendered)
    assert '${' not in rendered
    cfg = resolve_polar_slime_config(a(polar_rollout_url='http://localhost', polar_task_template={'agent': {}},
                                      frontier_exclude_session_errors=True, **parsed))
    assert cfg.format_failure_train_entire_trajectory is expected
