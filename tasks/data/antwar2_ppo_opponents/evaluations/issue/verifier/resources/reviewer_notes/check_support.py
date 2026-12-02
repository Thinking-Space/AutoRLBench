"""Check the public CNN policy vocabulary against a legal AntWar2 upgrade."""

import json
from SDK.backend.state import create_python_backend_state
from SDK.backend.model import Operation
from SDK.utils.constants import OperationType, TowerType
from SDK.ppo_antwar import FixedActionMapper

mapper = FixedActionMapper()
ops = [mapper.action_to_operation(i) for i in range(mapper.action_dim)]
state = create_python_backend_state(seed=98301)
# A controlled tower-and-funds fixture, not a claim about a natural replay.
build = next(
    op
    for op in ops
    if op
    and op.op_type == OperationType.BUILD_TOWER
    and state.can_apply_operation(0, op)
)
state.apply_operation(0, build)
state.coins[0] = 200
upgrade = Operation(
    OperationType.UPGRADE_TOWER, state.towers_of(0)[0].tower_id, int(TowerType.HEAVY)
)
families = sorted({op.op_type.name for op in ops if op})
print(
    json.dumps(
        dict(
            action_count=len(ops),
            non_hold_families=families,
            fixture_upgrade_legal=state.can_apply_operation(0, upgrade),
            upgrade_representable=OperationType.UPGRADE_TOWER.name in families,
        )
    )
)
