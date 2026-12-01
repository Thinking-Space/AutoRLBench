"""Install the task adapters through veRL's documented external_lib hook.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import os


def install() -> None:
    mode = os.environ.get("ARLB_MODE", "experiment")
    from platform_support import install as install_platform

    install_platform()
    if mode != "experiment":
        raise ValueError("ARLB_MODE must be experiment")
    if not os.environ.get("ARLB_RUN_DIR"):
        raise ValueError("ARLB_RUN_DIR is required")
    from advantage import install_trainer_bridge
    from actor_support import install_actor_support

    install_trainer_bridge()
    install_actor_support()


install()
