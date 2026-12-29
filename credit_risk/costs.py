"""Decision costs in arbitrary units. Positive means flagged for risk."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Errors:
    fp: int
    fn: int
    n: int

    def cost(self, fp_cost=1.0, fn_cost=5.0) -> float:
        if any(not isfinite(c) or c < 0 for c in (fp_cost, fn_cost)):
            raise ValueError("Costs must be nonnegative and finite")
        return self.fp * fp_cost + self.fn * fn_cost


def count_errors(labels, probabilities, threshold: float) -> Errors:
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    fp = fn = n = 0
    for y, p in zip(labels, probabilities, strict=True):
        if y not in (0, 1) or not 0 <= p <= 1:
            raise ValueError("Expected binary labels and finite probabilities")
        flagged = p >= threshold
        fp += int(flagged and y == 0)
        fn += int(not flagged and y == 1)
        n += 1
    if not n:
        raise ValueError("Empty evaluation set")
    return Errors(fp, fn, n)
