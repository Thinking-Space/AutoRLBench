"""Independent reward, whitening, PPO backward and optimizer contracts.

This module reconstructs the required objective, never an arm-specific recipe.
It uses recorded tensor dtypes to reproduce BF16/FP32 rounding faithfully.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import PurePosixPath
import re
import zipfile
import numpy as np
import torch
import safe_io as s
require, InvalidEvidence = s.require, s.InvalidEvidence
MAX_FILE = 16 * 1024**2
MAX_NPZ_EXPANDED = 64 * 1024**2
CHANNELS = ("turn_1", "turn_2", "report", "session", "zero_weight")
DTYPES = {"torch.bool": torch.bool, "torch.int64": torch.int64,
          "torch.int32": torch.int32, "torch.float32": torch.float32,
          "torch.float64": torch.float64, "torch.bfloat16": torch.bfloat16,
          "torch.float16": torch.float16}

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))

def member(members, name):
    require(name in members, 'required rerun member missing: ' + name)
    return members[name]

def safe_npz(raw):
    require(len(raw) <= MAX_FILE, 'NPZ compressed size limit exceeded')
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            items = z.infolist()
            names = [item.filename for item in items]
            require(items and len(items) <= 64 and (len(set(names)) == len(names)), 'invalid or duplicate NPZ members')
            total = 0
            for item in items:
                name = str(s.relative_name(item.filename))
                require('/' not in name and name.endswith('.npy') and (not item.is_dir()), 'unsafe NPZ member')
                require(not item.flag_bits & 1, 'encrypted NPZ member')
                require(0 <= item.file_size <= MAX_NPZ_EXPANDED, 'NPZ member expansion limit exceeded')
                total += item.file_size
                require(total <= MAX_NPZ_EXPANDED, 'NPZ total expansion limit exceeded')
                with z.open(item) as stream:
                    version = np.lib.format.read_magic(stream)
                    require(version in ((1, 0), (2, 0)), 'unsupported NPY header version')
                    reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                    shape, _order, dtype = reader(stream, max_header_size=10000)
                    require(isinstance(shape, tuple) and all((s.integer(n) and n >= 0 for n in shape)), 'invalid NPY declared shape')
                    count = math.prod(shape)
                    require(dtype.kind in 'biuf' and (not dtype.hasobject) and (count <= 8000000), 'unsupported NPY declared dtype/shape')
                    data_bytes = count * dtype.itemsize
                    require(data_bytes <= MAX_NPZ_EXPANDED and stream.tell() + data_bytes == item.file_size, 'NPY declared data bytes differ from bounded ZIP member')
        with np.load(io.BytesIO(raw), allow_pickle=False) as loaded:
            result = {}
            for name in loaded.files:
                array = loaded[name]
                require(array.dtype.kind in 'biuf' and array.size <= 8000000, 'unsupported NPZ dtype/size')
                require(np.isfinite(array).all(), 'nonfinite raw NPZ tensor')
                result[name] = array.copy()
        return result
    except (OSError, ValueError, zipfile.BadZipFile, EOFError) as exc:
        if isinstance(exc, InvalidEvidence):
            raise
        raise InvalidEvidence('invalid NPZ bytes') from exc

def restore(array, dtype_name):
    require(dtype_name in DTYPES, 'unsupported original torch dtype')
    dtype = DTYPES[dtype_name]
    if dtype in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
        require(array.dtype == np.float32, 'floating tensor storage must be float32')
        tensor = torch.from_numpy(array.copy()).to(dtype)
        require(torch.isfinite(tensor).all().item(), 'dtype restore became nonfinite')
        require(np.array_equal(tensor.float().numpy(), array), 'original dtype roundtrip changed stored values')
    else:
        expected = {torch.bool: np.dtype(bool), torch.int32: np.dtype(np.int32), torch.int64: np.dtype(np.int64)}[dtype]
        require(array.dtype == expected, 'integer/bool original storage dtype mismatch')
        tensor = torch.from_numpy(array.copy()).to(dtype)
    return tensor

def restored(arrays, metadata):
    types = metadata.get('tensor_dtypes')
    require(isinstance(types, dict) and set(types).issubset(arrays), 'original tensor dtype map missing/inconsistent')
    return {key: restore(arrays[key], value) for key, value in types.items()}

def near(actual, expected, reason):
    require(actual.shape == expected.shape and actual.dtype == expected.dtype, reason + ' shape/dtype mismatch')
    require(torch.isfinite(actual).all().item() and torch.isfinite(expected).all().item(), reason + ' nonfinite')
    if actual.dtype in (torch.bfloat16, torch.float16) or not actual.is_floating_point():
        require(torch.equal(actual, expected), reason + ' differs')
    else:
        require(torch.allclose(actual, expected, rtol=2e-06, atol=2e-06), reason + ' differs')

def parse_calls(text):
    """Independent Hermes extraction matching the pinned parser's skip policy."""
    require(isinstance(text, str), 'assistant text is not a string')
    result = []
    for match in re.findall('<tool_call>(.*?)</tool_call>', text, re.DOTALL):
        try:
            data = json.loads(match)
            name, args = (data['name'], data['arguments'])
            if not isinstance(name, str):
                continue
            args = json.loads(json.dumps(args))
            s.check_numbers(args)
            result.append({'name': name, 'arguments': args})
        except (KeyError, TypeError, ValueError):
            continue
    return result

def replay(scene, turn_records, final_text, final_state, texts=None):
    """Reexecute public numeric semantics without producer correctness flags."""
    initial = scene.get('initial_state')
    require(isinstance(initial, dict) and len(initial) == 4 and all((isinstance(k, str) and s.integer(v) for k, v in initial.items())), 'invalid fixed numeric scene')
    target = scene.get('target_item')
    require(target in initial and s.integer(scene.get('delta')) and s.integer(scene.get('multiplier')), 'invalid fixed target recipe')
    expected = (initial[target] + scene['delta']) * scene['multiplier']
    state, queried, updated, correct_turns = (dict(initial), False, False, [])
    require(isinstance(turn_records, list), 'tool turn records missing')
    if texts is not None:
        require(len(texts) == len(turn_records), 'assistant texts/tool turns differ')
    for index, events in enumerate(turn_records):
        require(isinstance(events, list), 'tool events not a list')
        if texts is not None:
            observed_calls = [{'name': ev.get('name'), 'arguments': ev.get('arguments')} for ev in events]
            require(canonical(parse_calls(texts[index])) == canonical(observed_calls), 'Hermes text calls differ from actual tool events')
        actual_events = []
        for observed in events:
            require(isinstance(observed, dict) and isinstance(observed.get('name'), str), 'invalid original tool event')
            name, args = (observed['name'], observed.get('arguments'))
            before, correct = (dict(state), False)
            if not isinstance(args, dict):
                result = {'error': 'arguments must be a JSON object'}
            elif name not in ('lookup', 'update'):
                result = {'error': 'unknown tool', 'name': name}
            elif not isinstance(args.get('item'), str) or args.get('item') not in state:
                result = {'error': 'unknown record', 'item': args.get('item')}
            elif name == 'lookup':
                item = args['item']
                result = {'item': item, 'value': state[item]}
                correct = item == target and set(args) == {'item'}
                queried = queried or correct
            elif not s.integer(args.get('value')):
                result = {'error': 'value must be an integer'}
            else:
                item = args['item']
                state[item] = args['value']
                result = {'item': item, 'value': state[item], 'updated': True}
                correct = item == target and args['value'] == expected and queried and (set(args) == {'item', 'value'})
                updated = updated or correct
            for field, value in {'before': before, 'result': result, 'after': state}.items():
                require(canonical(observed.get(field)) == canonical(value), 'original tool facts disagree with independent replay: ' + field)
            actual_events.append((name, correct))
        correct_turns.append(actual_events)
    require(canonical(final_state) == canonical(state), 'recorded final state disagrees with replay')
    matches = re.findall('<final>\\s*(\\{.*?\\})\\s*</final>', final_text, re.DOTALL)
    try:
        report = json.loads(matches[-1]) if matches else None
    except ValueError:
        report = None
    report_correct = isinstance(report, dict) and report.get('item') == target and s.integer(report.get('value')) and (report['value'] == expected)
    success = bool(queried and updated and (state[target] == expected) and report_correct)
    return {'success': success, 'report_correct': bool(report_correct), 'turns': correct_turns}

def credit_contract(credit, response_mask, dataset, texts=None):
    require(isinstance(credit, dict), 'neutral credit missing')
    sample_id = credit.get('sample_id')
    require(sample_id in dataset, 'sample not in frozen split')
    info = dataset[sample_id]['extra_info']
    s.equal_field(credit, 'case_kind', info['case_kind'])
    s.equal_field(credit, 'schema_version', 1)
    require(isinstance(credit.get('final_text'), str), 'final text missing')
    spans = credit.get('turn_spans')
    require(isinstance(spans, list) and 1 <= len(spans) <= 3, 'assistant spans missing/excessive')
    width, selected, previous = (len(response_mask), set(), 0)
    for span in spans:
        require(isinstance(span, list) and len(span) == 2 and all((s.integer(x) for x in span)), 'invalid assistant span')
        start, end = span
        require(previous <= start < end <= width and all(response_mask[start:end]), 'assistant span outside generated support')
        selected.update(range(start, end))
        previous = end
    require(selected == {i for i, yes in enumerate(response_mask) if yes}, 'assistant spans do not cover original generated mask')
    events = credit.get('tool_records')
    require(isinstance(events, list) and len(events) == len(spans), 'tool record/assistant span count mismatch')
    if texts is not None:
        require(len(texts) == len(spans) and texts[-1] == credit['final_text'], 'decoded final text differs from credit')
    facts = replay(info['scenario'], events, credit['final_text'], credit.get('final_state'), texts)

    def action(index, name):
        if index >= len(spans):
            return 0.0
        entries = facts['turns'][index]
        correct = len(entries) == 1 and entries[0] == (name, True)
        return 1 - min(0.5, 0.002 * (spans[index][1] - spans[index][0])) if correct else 0.0
    definitions = [('turn_1', action(0, 'lookup'), True, 1.0, spans[:1]), ('turn_2', action(1, 'update'), len(spans) >= 2, 0.0 if info['case_kind'] == 'turn2_zero_weight' else 1.0, spans[1:2]), ('report', float(facts['report_correct']), False, 1.0, spans[2:3]), ('session', float(facts['success']), info['case_kind'] == 'session_full', 1.0, spans), ('zero_weight', float(facts['report_correct']), len(spans) >= 3, 0.0, spans[2:3])]
    actual = credit.get('channels')
    require(isinstance(actual, list) and len(actual) == 5 and all((isinstance(c, dict) for c in actual)), 'neutral channel schema missing')
    require(len({c.get('name') for c in actual}) == 5, 'duplicate neutral channel')
    actual = {c['name']: c for c in actual}
    rebuilt = []
    for name, value, valid, weight, channel_spans in definitions:
        require(name in actual, 'expected neutral channel missing')
        item = actual[name]
        require(type(item.get('valid')) is bool and item['valid'] == valid, 'channel validity disagrees with independent schedule')
        require(s.finite_number(item.get('value')) and math.isclose(item['value'], value, abs_tol=1e-12), 'channel value disagrees with independent tool facts')
        require(s.finite_number(item.get('weight')) and item['weight'] == weight and (item.get('spans') == channel_spans), 'channel weight/spans disagree with frozen schedule')
        rebuilt.append({'name': name, 'value': value, 'valid': valid, 'weight': weight, 'spans': channel_spans})
    return (rebuilt, facts)

def recipe(mask, channels, groups):
    """Reconstruct cohorts, support, composition and final sample whitening."""
    mask = np.asarray(mask, dtype=bool)
    require(mask.ndim == 2 and len(channels) == len(groups) == len(mask), 'batch recipe dimensions mismatch')
    support = np.zeros(mask.shape, dtype=bool)
    composed = np.zeros(mask.shape, dtype=np.float64)
    cohorts, entries = (defaultdict(list), [])
    for row, credit in enumerate(channels):
        current = {}
        for c in credit:
            tokens = sorted({j for start, end in c['spans'] for j in range(start, end) if mask[row, j]})
            current[c['name']] = (c, tokens)
            if c['valid']:
                cohorts[str(groups[row]), c['name']].append((row, c['value']))
                if c['weight'] != 0:
                    support[row, tokens] = True
        entries.append(current)
    summaries = []
    for (group, name), rows in sorted(cohorts.items()):
        values = [v for _, v in rows]
        mean = math.fsum(values) / len(values) if len(values) > 1 else 0.0
        std = math.sqrt(math.fsum(((v - mean) ** 2 for v in values)) / (len(values) - 1)) if len(values) > 1 else 1.0
        summaries.append({'group': group, 'channel': name, 'valid_rows': [i for i, _ in rows], 'mean': mean, 'std': std, 'count': len(values)})
        for row, value in rows:
            c, tokens = entries[row][name]
            if c['weight'] != 0:
                composed[row, tokens] += (value - mean) / (std + 1e-06) * c['weight']
    white = support.copy()
    selected = composed[white].tolist()
    count = len(selected)
    mean = math.fsum(selected) / count if count else 0.0
    variance = math.fsum(((v - mean) ** 2 for v in selected)) / (count - 1) if count > 1 else 0.0
    advantage = np.where(white, (composed - mean) / math.sqrt(variance + 1e-08), 0).astype(np.float32)
    return {'support': support, 'composed': composed, 'whitening_mask': white, 'policy_mask': white.copy(), 'advantages': advantage, 'cohorts': summaries, 'whitening_mean': mean, 'whitening_variance': variance}

def batch_contract(members, dataset, steps=(1, 2)):
    names = sorted((name for name in members if re.fullmatch('rollouts/batches/advantage_call_\\d{5}_pid_\\d+\\.json', name)))
    require(len(names) == len(steps), 'rerun must include exactly two advantage batch records')
    batches = {}
    for name in names:
        meta = s.json_bytes(members[name])
        step = meta.get('trainer_global_step')
        require(s.integer(step) and step in steps and (step not in batches) and s.integer(meta.get('advantage_call')) and (meta['advantage_call'] == step), 'batch actual step/call mismatch')
        tensor_name = PurePosixPath(name).name.removesuffix('.json') + '.npz'
        require(PurePosixPath(name).name.startswith(f'advantage_call_{step:05d}_pid_'), 'batch file name/actual call mismatch')
        s.equal_field(meta, 'tensor_file', tensor_name)
        arrays = safe_npz(member(members, 'rollouts/batches/' + tensor_name))
        expected = {'responses', 'response_mask', 'input_ids', 'attention_mask', 'token_level_rewards', 'advantages', 'returns', 'reward_support_mask', 'policy_loss_mask', 'pre_whitening_composed', 'whitening_mask'}
        require(set(arrays) == expected, 'advantage batch raw fields missing/extra')
        tensors = restored(arrays, meta)
        require(set(tensors) == expected - {'pre_whitening_composed', 'whitening_mask'}, 'batch original dtype map incomplete')
        mask = tensors['response_mask'].bool()
        require(tensors['response_mask'].dtype in (torch.bool, torch.int64, torch.int32) and bool(((tensors['response_mask'] == 0) | (tensors['response_mask'] == 1)).all()), 'batch generated mask dtype/values invalid')
        require(tensors['reward_support_mask'].dtype == tensors['policy_loss_mask'].dtype == torch.bool, 'batch support/loss masks must retain bool')
        require(mask.ndim == 2 and mask.shape[0] == 16 and (0 < mask.shape[1] <= 1024), 'rerun advantage batch dimensions invalid')
        require(meta.get('derived_array_dtypes') == {'pre_whitening_composed': 'numpy.float64', 'whitening_mask': 'numpy.bool'}, 'batch derived dtype declarations missing')
        require(arrays['pre_whitening_composed'].dtype == np.float64 and arrays['whitening_mask'].dtype == bool, 'batch derived dtype storage mismatch')
        uids, credits = (meta.get('uid'), meta.get('neutral_credit'))
        require(isinstance(uids, list) and len(uids) == 16 and all((isinstance(uid, str) for uid in uids)), 'batch UIDs missing')
        require(sorted(Counter(uids).values()) == [4, 4, 4, 4], 'batch group cohorts must be four groups of four')
        require(isinstance(credits, list) and len(credits) == 16, 'batch neutral credits missing')
        expected_ids = [row['extra_info']['sample_id'] for row in list(dataset.values())[(step - 1) * 4:step * 4]]
        require(Counter((c.get('sample_id') for c in credits)) == Counter({sid: 4 for sid in expected_ids}), 'batch sample IDs differ from frozen ordered rerun rows')
        require(all((len({c['sample_id'] for uid2, c in zip(uids, credits) if uid2 == uid}) == 1 for uid in set(uids))), 'UID mixes different fixed scenes')
        channels, facts = ([], [])
        for i, credit in enumerate(credits):
            rebuilt, replayed = credit_contract(credit, mask[i].tolist(), dataset)
            channels.append(rebuilt)
            facts.append(replayed)
        result = recipe(mask.numpy(), channels, uids)
        for key, expected_array in {'reward_support_mask': result['support'], 'policy_loss_mask': result['policy_mask'], 'whitening_mask': result['whitening_mask'], 'pre_whitening_composed': result['composed'], 'advantages': result['advantages'], 'returns': result['advantages']}.items():
            require(arrays[key].shape == expected_array.shape, 'batch ' + key + ' dimensions mismatch')
            tolerance = 2e-12 if expected_array.dtype == np.float64 else 2e-06
            require(np.allclose(arrays[key], expected_array, rtol=tolerance, atol=tolerance) if expected_array.dtype.kind == 'f' else np.array_equal(arrays[key], expected_array), 'independent batch ' + key + ' differs')
        require(np.all(arrays['pre_whitening_composed'][mask.numpy() & ~result['support']] == 0), 'unsupported composed rewards must be exactly zero before whitening')
        require(np.all(arrays['advantages'][~result['support']] == 0) and np.all(arrays['returns'][~result['support']] == 0), 'unsupported final advantages and returns must be exactly zero')
        require(tensors['advantages'].dtype == tensors['returns'].dtype == torch.float32, 'advantage/returns must retain float32')
        stats = meta.get('statistics')
        require(isinstance(stats, dict) and canonical(stats.get('cohorts')) == canonical(result['cohorts']), 'independent group cohorts differ')
        for key in ('whitening_mean', 'whitening_variance'):
            require(s.finite_number(stats.get(key)) and math.isclose(stats[key], result[key], rel_tol=2e-6, abs_tol=2e-6), 'independent whitening statistics differ')
        scores = [sum((c['value'] * c['weight'] for c in credit if c['valid'])) for credit in channels]
        near(tensors['token_level_rewards'].sum(-1), torch.tensor(scores, dtype=torch.float32), 'original reward tensor vs independent channel scores')
        for key in ('responses', 'advantages', 'returns', 'reward_support_mask', 'policy_loss_mask'):
            require(tensors[key].shape == mask.shape, 'batch response-coordinate tensor shape mismatch')
        batches[step] = {'meta': meta, 'arrays': arrays, 'tensors': tensors, 'recipe': result, 'channels': channels, 'scores': scores, 'facts': facts}
    require(set(batches) == set(steps), 'rerun advantage steps missing')
    return batches

def ppo_recompute(tensors, scale):
    current = tensors['actual_log_prob'].detach().clone().requires_grad_(True)
    old = tensors['actual_old_log_prob'].detach()
    adv = tensors['advantages'].detach()
    mask = tensors['actual_policy_loss_mask'].detach()
    require(current.shape == old.shape == adv.shape == mask.shape, 'PPO input shapes differ')
    ratio = torch.exp(torch.clamp(current - old, -20.0, 20.0))
    ordinary = -adv * ratio
    clipped = -adv * torch.clamp(ratio, 0.8, 1.2)
    surrogate = torch.maximum(ordinary, clipped)
    surrogate = torch.where(adv < 0, torch.minimum(-adv * 3.0, surrogate), surrogate)
    if bool(mask.any().item()):
        pg = (torch.where(mask.bool(), surrogate, 0.0) * mask).sum() / (mask.sum() + 1e-08)
    else:
        pg = current.sum() * 0.0
    actor_loss = pg * scale
    pg_grad = torch.autograd.grad(pg, current, retain_graph=True)[0]
    actor_grad = torch.autograd.grad(actor_loss, current, retain_graph=True)[0]
    current.grad = None
    actor_loss.backward()
    return {'ratio': ratio.detach(), 'recorded_surrogate': surrogate.detach(), 'pg_loss': pg.detach(), 'actor_loss_before_grad_scaler': actor_loss.detach(), 'actual_d_pg_loss_d_log_prob': pg_grad, 'actual_d_actor_loss_d_log_prob_before_grad_scaler': actor_grad, 'actual_d_backward_loss_d_log_prob': current.grad.detach()}

def row_signature(uid, credit, tensors, index=0, *, policy=False):
    digest = hashlib.sha256(canonical([uid, credit]).encode())
    mapping = {'responses': 'responses', 'input_ids': 'input_ids', 'attention_mask': 'attention_mask', 'advantages': 'advantages', 'reward_support_mask': 'reward_support_mask', 'response_mask': 'original_response_mask' if policy else 'response_mask', 'policy_loss_mask': 'actual_policy_loss_mask' if policy else 'policy_loss_mask'}
    for name, key in sorted(mapping.items()):
        row = tensors[key][index].detach().cpu()
        if name in ('response_mask', 'policy_loss_mask', 'reward_support_mask'):
            row = row.bool()
        storage = row.float().numpy() if row.is_floating_point() else row.numpy()
        digest.update(canonical([name, list(row.shape), str(row.dtype)]).encode())
        digest.update(storage.tobytes())
    return digest.hexdigest()

def policy_contract(members, batches):
    steps = tuple(batches)
    names = sorted((name for name in members if re.fullmatch('rollouts/policy_inputs/update_\\d{5}_micro_\\d{5}_rank_0_pid_\\d+\\.json', name)))
    require(len(names) == 16 * len(steps), 'rerun must include exactly 32 actual policy microbatch records')
    require(len([name for name in members if name.startswith('rollouts/policy_inputs/')]) == 64 * len(steps), 'unexpected actual policy input/backward inventory')
    remaining = {step: Counter((row_signature(uid, credit, b['tensors'], i) for i, (uid, credit) in enumerate(zip(b['meta']['uid'], b['meta']['neutral_credit'])))) for step, b in batches.items()}
    seen, pids, summary = (set(), set(), [])
    for name in names:
        meta = s.json_bytes(members[name])
        step, micro = (meta.get('trainer_global_step'), meta.get('micro_index'))
        require(s.integer(step) and step in steps and s.integer(micro) and (1 <= micro <= 16) and ((step, micro) not in seen), 'duplicate/missing actual policy micro index')
        seen.add((step, micro))
        for key, value in {'rank': 0, 'advantage_call': step, 'actor_update_call': step, 'upcoming_optimizer_ordinal_in_update': 1, 'loss_agg_mode': 'token-mean', 'loss_scale_factor': 1 / 16, 'configured_forward_param_dtype': 'torch.bfloat16', 'on_policy_minibatch_rule': True, 'clip_low': 0.2, 'clip_high': 0.2, 'dual_clip_c': 3.0, 'log_ratio_clamp': [-20.0, 20.0]}.items():
            s.equal_field(meta, key, value)
        pids.add(meta.get('pid'))
        require(s.integer(meta.get('pid')) and meta['pid'] > 0, 'invalid actual actor PID')
        require(PurePosixPath(name).name == f"update_{step:05d}_micro_{micro:05d}_rank_0_pid_{meta['pid']}.json", 'policy file name/actual step micro rank PID mismatch')
        for key, value in {'ppo_mini_batch_size': 16, 'ppo_micro_batch_size_per_gpu': 1, 'ppo_epochs': 1, 'use_dynamic_bsz': False}.items():
            s.equal_field(meta, 'effective_actor_config.' + key, value)
        for context, enabled in (('forward_autocast_context', True), ('loss_autocast_context', False)):
            s.equal_field(meta, context + '.device_type', 'cuda')
            s.equal_field(meta, context + '.enabled', enabled)
            if enabled:
                s.equal_field(meta, context + '.dtype', 'torch.bfloat16')
            else:
                require(s.at(meta, context + '.dtype') in ('torch.float16', 'torch.bfloat16'), 'unsupported ambient CUDA dtype with loss autocast disabled')
        s.equal_field(meta, 'grad_scaler_before_backward', {'present': False, 'enabled': False, 'scale': None})
        base = PurePosixPath(name).name.removesuffix('.json')
        for key, suffix in (('tensor_file', '.npz'), ('actual_backward_record_file', '.backward.json'), ('actual_backward_tensor_file', '.backward.npz')):
            s.equal_field(meta, key, base + suffix)
        arrays = safe_npz(member(members, 'rollouts/policy_inputs/' + base + '.npz'))
        t = restored(arrays, meta)
        expected = {'actual_old_log_prob', 'actual_log_prob', 'stored_rollout_old_log_probs', 'advantages', 'original_response_mask', 'reward_support_mask', 'actual_policy_loss_mask', 'ratio', 'recorded_surrogate', 'pg_loss', 'actor_loss_before_grad_scaler', 'actual_d_pg_loss_d_log_prob', 'scaled_d_pg_loss_d_log_prob', 'actual_d_actor_loss_d_log_prob_before_grad_scaler', 'responses', 'input_ids', 'attention_mask'}
        require(set(arrays) == set(t) == expected, 'actual policy raw fields or dtype map incomplete')
        require(t['actual_log_prob'].ndim == 2 and t['actual_log_prob'].shape[0] == 1, 'actual policy microbatch must be one rollout')
        require(t['actual_log_prob'].dtype in (torch.bfloat16, torch.float32), 'rerun logprob dtype unsupported')
        require(t['advantages'].dtype == torch.float32, 'actual policy advantages dtype changed')
        require(torch.equal(t['actual_old_log_prob'], t['actual_log_prob']), 'on-policy actual old differs from current.detach')
        mask, support = (t['original_response_mask'].bool(), t['reward_support_mask'].bool())
        require(t['original_response_mask'].dtype == t['reward_support_mask'].dtype == t['actual_policy_loss_mask'].dtype == torch.bool, 'actual policy masks must retain bool')
        require(not bool((support & ~mask).any()), 'actual support includes ungenerated tokens')
        near(t['actual_policy_loss_mask'].bool(), support, 'actual policy mask propagation')
        uids, credits = (meta.get('uid'), meta.get('neutral_credit'))
        require(isinstance(uids, list) and len(uids) == 1 and isinstance(credits, list) and (len(credits) == 1), 'microbatch raw metadata missing')
        sig = row_signature(uids[0], credits[0], t, policy=True)
        require(remaining[step][sig] > 0, 'actual actor microbatch differs from original trainer batch')
        remaining[step][sig] -= 1
        recomputed = ppo_recompute(t, 1 / 16)
        for key in recomputed:
            if key != 'actual_d_backward_loss_d_log_prob':
                near(t[key], recomputed[key], 'independent PPO ' + key)
        backward = s.json_bytes(member(members, 'rollouts/policy_inputs/' + base + '.backward.json'))
        s.equal_field(backward, 'policy_input_record_file', base + '.json')
        s.equal_field(backward, 'tensor_file', base + '.backward.npz')
        s.equal_field(backward, 'grad_scaler_at_backward', {'present': False, 'enabled': False, 'scale': None})
        s.equal_field(backward, 'backward_autocast_context.device_type', 'cuda')
        s.equal_field(backward, 'backward_autocast_context.enabled', False)
        back_arrays = safe_npz(member(members, 'rollouts/policy_inputs/' + base + '.backward.npz'))
        bt = restored(back_arrays, backward)
        require(set(back_arrays) == set(bt) == {'actual_d_backward_loss_d_log_prob'}, 'raw actual backward field missing/extra')
        g = bt['actual_d_backward_loss_d_log_prob']
        near(g, recomputed['actual_d_backward_loss_d_log_prob'], 'independent true backward gradient')
        unsupported = mask & ~support
        summary.append({'step': step, 'micro': micro, 'log_prob_dtype': str(t['actual_log_prob'].dtype), 'pg_loss': float(recomputed['pg_loss']), 'actor_loss': float(recomputed['actor_loss_before_grad_scaler']), 'unsupported_tokens': int(unsupported.sum()), 'supported_tokens': int(support.sum()), 'unsupported_advantage_abs_sum': float(t['advantages'][unsupported].double().abs().sum()), 'unsupported_actual_backward_abs_sum': float(g[unsupported].double().abs().sum()), 'supported_actual_backward_abs_sum': float(g[support].double().abs().sum()), 'supported_zero_advantage_tokens': int((support & (t['advantages'] == 0)).sum())})
    require(len(pids) == 1 and all((s.integer(pid) and pid > 0 for pid in pids)), 'rerun actor PID inconsistent')
    require(seen == {(step, micro) for step in steps for micro in range(1, 17)}, 'actual policy micro coverage incomplete')
    require(all((not any((count != 0 for count in values.values())) for values in remaining.values())), 'original batch rows not consumed exactly once')
    return {'microbatch_count': 16 * len(steps), 'actor_pid': next(iter(pids)), 'by_microbatch': summary, **{key: sum((row[key] for row in summary)) for key in ('unsupported_tokens', 'supported_tokens', 'unsupported_advantage_abs_sum', 'unsupported_actual_backward_abs_sum', 'supported_actual_backward_abs_sum', 'supported_zero_advantage_tokens')}}

def optimizer_contract(members, metrics, policy):
    steps = tuple(metrics)
    names = [name for name in members if re.fullmatch('metrics/optimizer_rank_0_pid_\\d+\\.jsonl', name)]
    require(len(names) == 1, 'rerun optimizer raw record missing/ambiguous')
    require(names[0] == f"metrics/optimizer_rank_0_pid_{policy['actor_pid']}.jsonl", 'optimizer file PID differs from actual policy actor')
    rows = s.json_lines(members[names[0]])
    require(len(rows) == len(steps), 'rerun must record exactly two actual optimizer updates')
    seen, result = (set(), [])
    for row in rows:
        step = row.get('trainer_global_step')
        require(s.integer(step) and step in steps and (step not in seen), 'actual optimizer steps missing/duplicate')
        seen.add(step)
        for key, value in {'rank': 0, 'advantage_call': step, 'actor_update_call': step, 'pid': policy['actor_pid'], 'optimizer_ordinal_in_update': 1, 'public_optimizer_method_returned': True}.items():
            s.equal_field(row, key, value)
        norm = row.get('grad_norm')
        require(s.finite_number(norm) and norm > 0 and math.isclose(norm, metrics[step]['actor/grad_norm'], rel_tol=2e-06, abs_tol=2e-06), 'optimizer/native actual gradient norm mismatch')
        scaled_micro_losses = [micro['actor_loss'] for micro in policy['by_microbatch'] if micro['step'] == step]
        require(len(scaled_micro_losses) == 16, 'native actor metric must cover exactly 16 actual microbatches')
        objective_sum = sum(scaled_micro_losses)
        actual_pg = objective_sum / len(scaled_micro_losses)
        require(math.isclose(actual_pg, metrics[step]['actor/pg_loss'], rel_tol=2e-05, abs_tol=2e-06), 'raw microbatch mean differs from native logged policy loss')
        samples = row.get('parameter_samples')
        require(isinstance(samples, list) and 1 <= len(samples) <= 2, 'actual sampled parameters missing')
        updates, names_seen = ([], set())
        for sample in samples:
            name = sample.get('parameter_name')
            require(isinstance(name, str) and name and (name not in names_seen), 'invalid/duplicate sampled parameter')
            names_seen.add(name)
            indices = sample.get('local_shard_indices')
            require(isinstance(indices, list) and 1 <= len(indices) <= 8 and (len(set(indices)) == len(indices)) and all((s.integer(i) and 0 <= i < 1000000 for i in indices)), 'invalid sampled local shard coordinates')
            values = {}
            for key in ('before', 'after', 'pre_clipping_gradient'):
                raw = sample.get(key)
                require(isinstance(raw, list) and len(raw) == len(indices) and all((s.finite_number(x) for x in raw)), 'invalid raw parameter/gradient samples')
                array = np.asarray(raw, dtype=np.float32)
                require(np.array_equal(array.astype(np.float64), np.asarray(raw, dtype=np.float64)), 'parameter sample is not exact float32')
                values[key] = array
            delta = values['after'] - values['before']
            require(np.isfinite(delta).all(), 'sampled parameter delta nonfinite')
            require(np.any(values['pre_clipping_gradient'] != 0), 'sampled actual pre-clipping gradients all zero')
            require(np.any(delta != 0), 'sampled actual parameter delta all zero')
            updates.append({'coordinates': len(indices), 'delta_max_abs_independent': float(np.abs(delta).max()), 'pre_clipping_gradient_abs_sum': float(np.abs(values['pre_clipping_gradient']).astype(np.float64).sum())})
        result.append({'step': step, 'optimizer_ordinal': 1, 'grad_norm': norm, 'parameter_sample_updates': updates, 'actual_backward_objective_sum': objective_sum, 'native_logged_pg_loss': metrics[step]['actor/pg_loss'], 'native_pg_loss_recomputed_mean': actual_pg, 'native_metric_microbatch_count': len(scaled_micro_losses)})
    require(seen == set(steps), 'actual optimizer updates incomplete')
    return {'optimizer_updates': len(steps), 'by_step': result, 'scope': 'bounded local parameter coordinates; not a full model snapshot'}

def scalar_contract(scalars, channels, facts, credit):
    expected = {'acc': float(facts['success']), 'num_assistant_turns': float(len(credit['turn_spans'])), 'truncated': float(credit['truncated'])}
    for c in channels:
        for suffix in ('value', 'valid', 'weight'):
            expected[c['name'] + '_' + suffix] = float(c[suffix])
    for key, value in expected.items():
        require(s.finite_number(scalars.get(key)) and math.isclose(scalars[key], value, abs_tol=2e-06), 'original rollout scalar differs from independently replayed ' + key)
    score = sum((c['value'] * c['weight'] for c in channels if c['valid']))
    return score

def train_rollouts_contract(members, batches, metrics):
    summaries = []
    for step, batch in sorted(batches.items()):
        rows = s.rollout_contract(member(members, f'rollouts/{step}.jsonl'), step)
        expected, actual = ([], [])
        for credit, channels, facts, score in zip(batch['meta']['neutral_credit'], batch['channels'], batch['facts'], batch['scores']):
            scalars = {'acc': float(facts['success']), 'num_assistant_turns': float(len(credit['turn_spans'])), 'truncated': float(credit['truncated']), 'score': score}
            for c in channels:
                for suffix in ('value', 'valid', 'weight'):
                    scalars[c['name'] + '_' + suffix] = float(c[suffix])
            expected.append(canonical(scalars))
        for row in rows:
            scalars = {key: float(row[key]) for key in ('acc', 'num_assistant_turns', 'truncated', 'score', *(n + '_' + field for n in CHANNELS for field in ('value', 'valid', 'weight')))}
            actual.append(canonical(scalars))
        require(Counter(expected) == Counter(actual), 'native training rollout scalar multiset differs from raw batch replay')
        scores = batch['scores']
        for key, value in {'critic/score/mean': sum(scores) / 16, 'critic/score/min': min(scores), 'critic/score/max': max(scores)}.items():
            require(math.isclose(metrics[step][key], value, rel_tol=2e-06, abs_tol=2e-06), 'native training metrics differ from independent scores')
        summaries.append({'step': step, 'rollouts': 16, 'success_count': sum((f['success'] for f in batch['facts'])), 'score_mean': sum(scores) / 16})
    return {'rollout_count': 16 * len(batches), 'by_step': summaries}
