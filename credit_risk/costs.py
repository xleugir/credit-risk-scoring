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


@dataclass(frozen=True)
class Decision:
    """Confusion counts for a numeric cutoff or an explicit constant policy."""

    policy: str
    threshold: float | None
    tn: int
    fp: int
    fn: int
    tp: int

    def flagged(self, probability):
        if not 0 <= probability <= 1:
            raise ValueError("Invalid probability")
        if self.policy == "threshold":
            return probability >= self.threshold
        if self.policy not in ("always", "never"):
            raise ValueError("Invalid policy")
        return self.policy == "always"

    @property
    def n(self):
        return self.tn + self.fp + self.fn + self.tp

    def cost(self, fp_cost=1, fn_cost=5):
        return Errors(self.fp, self.fn, self.n).cost(fp_cost, fn_cost)

    def summary(self, weight):
        flags = self.fp + self.tp
        defaults = self.tp + self.fn
        loss = self.cost(1, weight)
        return {
            "policy": self.policy,
            "threshold": self.threshold,
            "tn": self.tn,
            "fp": self.fp,
            "fn": self.fn,
            "tp": self.tp,
            "flag_rate": flags / self.n,
            "precision": self.tp / flags if flags else None,
            "recall": self.tp / defaults if defaults else None,
            "cost": loss,
            "cost_1000": 1000 * loss / self.n,
        }


def at_threshold(y, p, threshold):
    y = list(y)
    err = count_errors(y, p, threshold)
    positives = int(sum(y))
    return Decision(
        "threshold", threshold, err.n - positives - err.fp, err.fp, err.fn, positives - err.fn
    )


def sweep(labels, probabilities):
    """Enumerate policies in descending cutoff order, moving tied scores together."""
    from itertools import groupby

    pairs = sorted(zip(probabilities, labels, strict=True), reverse=True)
    if not pairs or any(y not in (0, 1) or not 0 <= p <= 1 for p, y in pairs):
        raise ValueError("Expected binary labels and finite probabilities")
    positives = sum(int(y) for _, y in pairs)
    negatives = len(pairs) - positives
    yield Decision("never", None, negatives, 0, positives, 0)
    fp = tp = 0
    for p, group in groupby(pairs, key=lambda pair: pair[0]):
        for _, y in group:
            tp += int(y)
            fp += 1 - int(y)
        yield Decision("threshold", float(p), negatives - fp, fp, positives - tp, tp)
    yield Decision("always", None, 0, negatives, 0, positives)


def optimal(points, fp_cost=1, fn_cost=5):
    """The first minimum in sweep order prefers never, then the largest cutoff."""
    return min(points, key=lambda row: row.cost(fp_cost, fn_cost))


def relative_reduction(reference, cost):
    return (reference - cost) / reference if reference else None
