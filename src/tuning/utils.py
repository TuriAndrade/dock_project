from ..config import (
    CUTOFFS,
    DECISION_TIME,
    MAX_CONFIRMATION_DELAY,
    PREDICTION_HORIZON,
)


def eligible_cutoffs() -> list[int]:
    cutoffs = sorted(
        c
        for c in CUTOFFS
        if c + PREDICTION_HORIZON + MAX_CONFIRMATION_DELAY <= DECISION_TIME
    )

    if len(cutoffs) < 2:
        raise ValueError("At least two eligible cutoffs are required.")

    return cutoffs
