import logging
from typing import Any

logger = logging.getLogger("desktopenv.metrics.website")


def check_website_localStorage_evaluation(result: Any) -> float:
    if result is None:
        return 0.0
    if isinstance(result, dict):
        result = result.get("result", 0.0)
    if isinstance(result, (int, float)):
        return max(0.0, min(1.0, float(result)))
    if isinstance(result, bool):
        return 1.0 if result else 0.0
    return 0.0
