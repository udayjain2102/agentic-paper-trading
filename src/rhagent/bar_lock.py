"""Irreversible failures under the forward paper-trading bar."""

MAX_DRAWDOWN = -0.03
EXCLUDED_LIMIT = 0.10


def locked(criterion_key: str, *, max_drawdown: float | None = None,
           days: int = 0, required_days: int = 0, excluded: int = 0,
           candidate: int = 0, remaining_bdays: int = 0,
           drawdown_tolerance: float = 1e-9) -> bool:
    """Check whether a criterion is impossible to meet even with every remaining weekday."""
    if criterion_key == "maxdd":
        # Compound returns can land slightly below the exact boundary.
        return (max_drawdown is not None
                and max_drawdown < MAX_DRAWDOWN - drawdown_tolerance)
    if criterion_key == "days":
        return days + remaining_bdays < required_days
    if criterion_key == "excluded":
        possible = candidate + remaining_bdays
        return possible > 0 and excluded >= EXCLUDED_LIMIT * possible
    return False
