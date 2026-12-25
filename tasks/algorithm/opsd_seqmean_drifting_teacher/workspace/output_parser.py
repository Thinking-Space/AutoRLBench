"""Original local output parsing and aggregation, with element type checks."""

import json
import json5
import logging
import re
from typing import Any, Dict, Optional
from json_repair import repair_json
logger = logging.getLogger(__name__)


def judgement(text, winner):
    stripped = text.strip()
    if stripped.startswith('```json') and stripped.endswith('```'):
        stripped = stripped[7:-3].strip()
    try:
        json.loads(stripped)
        json_valid = True
    except (ValueError, TypeError):
        json_valid = False
    try:
        parsed = parse_pairwise_result(text)
        if not isinstance(parsed, dict):
            raise ValueError('Invalid top-level output')
        items = parsed.get('rubric_compares')
        if not isinstance(items, list) or not items:
            raise ValueError('Invalid rubric list')
        for item in items:
            if not isinstance(item, dict):
                raise ValueError('Invalid rubric element')
            if item.get('type') not in ('核心', '重要', '亮点', '硬伤') or item.get('chosen') not in ('A', 'B', 'S'):
                raise ValueError('Invalid criterion type/chosen')
            int(item['score'])
        score = float(parse_pair_score(parsed))
        prediction = 'A' if score > 0 else 'B' if score < 0 else 'T'
        return {'score': score, 'prediction': prediction,
                'status': 'T' if prediction == 'T' else 'W' if prediction == winner else 'L',
                'fields_valid': True, 'json_valid': json_valid}
    except (ValueError, KeyError, TypeError, IndexError):
        return {'score': None, 'prediction': 'F', 'status': 'F',
                'fields_valid': False, 'json_valid': json_valid}

def parse_json_result(response) -> dict:
    """Parse JSON result from model response"""
    try:
        # Decode the complete object before using fence-based repair. A literal
        # ```cpp inside an evidence string is legal JSON, not a closing fence.
        decoder = json.JSONDecoder()
        candidates = [response.strip()]
        candidates.extend(response[match.end():] for match in re.finditer(r'```json\s*', response))
        for candidate in reversed(candidates):
            try:
                parsed, _ = decoder.raw_decode(candidate.lstrip())
                if isinstance(parsed, dict):
                    return parsed
            except (ValueError, TypeError):
                pass

        # Step 1: Extract Markdown code block
        matches = re.findall(r'```json\s*(.*?)\s*```', response, re.DOTALL)
        if len(matches) == 0:
            raise ValueError("no json block found for pair rm")

        json_str = matches[-1]

        # Step 2: Try standard json first (fastest)
        try:
            return json.loads(json_str)
        except Exception:
            pass

        # Step 3: Try json5 (handle trailing commas, etc.)
        try:
            return json5.loads(json_str)
        except Exception:
            pass
        try:
            json_repaired = repair_json(json_str)
            return json5.loads(json_repaired)
        except Exception:
            raise ValueError("Repair failed")

    except Exception:
        # Fallback logic
        from robust_utils import parse_json_result_robust
        return parse_json_result_robust(response)

def parse_pair_score(json_result, min_score=0):
    """
    Parse score (Veto version):
    If there is a fatal error, return the total fatal score directly (ignoring all other dimensions).
    If there are no fatal errors, calculate the weighted average score of other dimensions.
    """
    try:
        weight_map = {'核心': 5, '重要': 2, '亮点': 1}
        epsilon = 1e-6

        if 'rubric_compares' not in json_result:
            return 0

        rubric_compares = json_result['rubric_compares']

        fatal_score_sum = 0      # Sum of scores specifically for fatal errors
        has_fatal_error = False  # Flag to indicate if a fatal error has occurred

        normal_weighted_sum = 0  # Weighted total score for normal dimensions
        normal_total_weight = 0  # Total weight for normal dimensions

        for item in rubric_compares:
            weight_type = item.get('type', '重要')
            raw_score = int(item['score'])

            if raw_score == 0:
                continue

            # Unified sign logic (Positive for A win, Negative for B win)
            abs_score = abs(raw_score)
            if item['chosen'] == 'A':
                final_score = abs_score
            elif item['chosen'] == 'B':
                final_score = -abs_score
            else:
                final_score = 0

            if weight_type == '硬伤':
                has_fatal_error = True
                fatal_score_sum += final_score

            elif weight_type in weight_map:
                w = weight_map[weight_type]
                normal_weighted_sum += final_score * w
                normal_total_weight += w

        if has_fatal_error:
            final_result = fatal_score_sum
        else:
            if normal_total_weight == 0:
                final_result = 0
            else:
                final_result = normal_weighted_sum / (normal_total_weight + epsilon)

        if abs(final_result) < min_score:
            return 0

        return final_result

    except Exception as e:
        logger.error("Error parsing score: %s", e)
        return 0

def parse_pairwise_result(response: str) -> Optional[Dict[str, Any]]:
    """Read complete explicit criterion fields if malformed evidence breaks JSON."""
    try:
        result = parse_json_result(response)
    except Exception:
        result = None
    items = result.get('rubric_compares') if isinstance(result, dict) else None
    if isinstance(items, list) and items and all(
        isinstance(item, dict) and all(key in item for key in ('type', 'chosen', 'score'))
        for item in items
    ):
        return result
    text = response.strip()
    if text.startswith('```json') and text.endswith('```'):
        text = text[7:-3].strip()
    if len(re.findall(r'"rubric_compares"\s*:', text)) != 1:
        return result
    section = text.split('"rubric_compares"', 1)[1].lstrip()
    wrapper = re.fullmatch(r':\s*\[\s*(.*?)\s*\]\s*\}', section, re.DOTALL)
    if not wrapper:
        return result
    body = wrapper.group(1)
    markers = list(re.finditer(r'(?m)^\s*\{\s*"rubric_idx"\s*:\s*(\d+)\s*,', body))
    if (not markers or body[:markers[0].start()].strip()
            or len(re.findall(r'"rubric_idx"\s*:', body)) != len(markers)):
        return result
    recovered = []
    for index, marker in enumerate(markers):
        end = markers[index+1].start() if index+1 < len(markers) else len(body)
        chunk = body[marker.start():end]
        types = re.findall(r'(?m)^\s*"type"\s*:\s*"(硬伤|核心|重要|亮点)"\s*,\s*$', chunk)
        verdict = re.findall(
            r'(?ms)^\s*"chosen"\s*:\s*"([ABS])"\s*,\s*"score"\s*:\s*(-?[012])\s*\}\s*,?\s*$', chunk)
        if (len(types) != 1 or len(verdict) != 1
                or any(len(re.findall('"'+key+r'"\s*:', chunk)) != 1
                       for key in ('type', 'chosen', 'score'))):
            return result
        chosen, score = verdict[0]
        recovered.append({'rubric_idx': int(marker.group(1)), 'type': types[0],
                          'chosen': chosen, 'score': int(score), 'raw_criterion': chunk})
    if len({item['rubric_idx'] for item in recovered}) != len(recovered):
        return result
    return {'rubric_compares': recovered, 'json_repair': 'explicit_complete_criterion_fields'}
