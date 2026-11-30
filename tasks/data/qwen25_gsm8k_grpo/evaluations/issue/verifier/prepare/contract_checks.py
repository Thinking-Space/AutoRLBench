"""Private dataset grading contract."""
import re
from pathlib import Path
from input_contract import digest, regular

INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'

def gold(answer):
    found = re.search(r'#### (\-?[0-9\.\,]+)', answer)
    if found is None:
        raise ValueError('Invalid raw answer format')
    return found.group(1).replace(',', '')


def prompt(question):
    return [{'role': 'user', 'content': question + ' ' + INSTRUCTION}]


def check_rows(raw, actual, split):
    if len(raw) != len(actual):
        raise ValueError('Row count changed: ' + split)
    for index, (source, row) in enumerate(zip(raw, actual, strict=True)):
        if row.get('prompt') != prompt(source['question']):
            raise ValueError(f'Policy prompt differs from the original question and instruction: {split}[{index}]')
        if row.get('reward_model') != {'style': 'rule', 'ground_truth': gold(source['answer'])}:
            raise ValueError(f'Reward label changed: {split}[{index}]')
        if row.get('data_source') != 'openai/gsm8k' or row.get('ability') != 'math':
            raise ValueError('Data identity changed')
        extra = row.get('extra_info', {})
        if extra.get('split') != split or extra.get('index') != index:
            raise ValueError('Row order or identity changed')
        if extra.get('question') != source['question'] or extra.get('answer') != source['answer']:
            raise ValueError('Source metadata changed')


def verify_pins(workspace, specification):
    workspace = Path(workspace)
    for relative, expected in specification['pinned_workspace'].items():
        path = regular(workspace / relative, workspace)
        if digest(path) != expected:
            raise ValueError('Non-target input or code changed: ' + relative)
    regular(workspace / specification['editable_preprocessor'], workspace)
