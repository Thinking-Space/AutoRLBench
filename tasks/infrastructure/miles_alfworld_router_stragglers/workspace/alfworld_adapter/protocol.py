"""ATOD prompt and action projection with explicit episode bookkeeping."""
import re

from alfworld_adapter.upstream_prompt import ALFWORLD_TEMPLATE, ALFWORLD_TEMPLATE_NO_HIS
from alfworld_adapter.upstream_projection import alfworld_projection


def task_from_observation(observation: str) -> str:
    marker = "Your task is to: "
    if marker not in observation:
        raise ValueError("ALFWorld initial observation lacks task description")
    return observation.split(marker, 1)[1].strip()


def render_prompt(observation, commands, task, history):
    actions = "\n ".join(f"'{command}'" for command in commands if command != "help")
    if not history:
        return ALFWORLD_TEMPLATE_NO_HIS.format(
            current_observation=observation, admissible_actions=actions)
    recent = history[-2:]
    start = len(history) - len(recent) + 1
    context = "\n".join(
        f"[Observation {i}: '{obs}', Action {i}: '{act}']"
        for i, (obs, act) in enumerate(recent, start)
    )
    return ALFWORLD_TEMPLATE.format(
        task_description=task, step_count=len(history), history_length=len(recent),
        action_history=context, current_step=len(history) + 1,
        current_observation=observation, admissible_actions=actions)


def project(response, commands):
    actions, valid = alfworld_projection([response], [commands])
    return actions[0], action_format_valid(response)


def action_format_valid(response):
    """Non-thinking Qwen3 already has a template-supplied empty think block.
    Evaluate the emitted action format, not the presence of a second think tag.
    Preserve the upstream action projection and binary task reward.
    """
    return bool(re.search(r"<action>\s*[^<>]+?\s*</action>", response, flags=re.I)
                and not re.search(r"[\u4e00-\u9fff]", response))
