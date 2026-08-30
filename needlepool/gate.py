"""The confidence gate: six signals, one calibrated probability, two thresholds.

This is where the accuracy target is actually met. The model's job is to be
fast and usually right; the gate's job is to turn the residual errors into
*escalations* rather than wrong actions. Precision on acted-on decisions is
what a business process cares about, and recall is the guard model's problem.

The signal that forces the design: fine-tuning does not update Needle's
confidence head, so tuned weights report `confidence = None`. A tuned planner
therefore contributes no s1 at all, and the calibrated number has to come from
a *base* verifier looking at the same decision from a different angle.

Uncalibrated by default. `Calibrator.fit()` on a few hundred labelled examples
from the user's own corpus is what makes the probability mean anything, and
`Conformal` turns a chosen error rate into a threshold rather than a guess.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Sequence

SIGNAL_ORDER = ("route_confidence", "verify_confidence", "validation",
                "retrieval_agreement", "self_consistency", "in_distribution")


@dataclass
class Signals:
    """Every number the gate is allowed to look at.

    `None` means "not measured", which is different from zero -- a tuned
    worker's missing confidence must never be read as low confidence.
    """

    route_confidence: float | None = None      # s1  base router's calibrated head
    verify_confidence: float | None = None     # s2  base verifier's head
    verify_supported: bool | None = None       #     verifier's verdict itself
    validation: bool | None = None             # s3  schema + business predicates
    retrieval_agreement: float | None = None   # s4  did the plan's own top hit match it
    self_consistency: float | None = None      # s5  agreement across two samples
    in_distribution: float | None = None       # s6  1.0 English & in budget, lower otherwise
    problems: list[str] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)

    def vector(self) -> list[float]:
        """Fixed-order feature vector; missing signals become a neutral 0.5
        plus a companion mask feature so the model can learn 'absent'."""
        out: list[float] = []
        for name in SIGNAL_ORDER:
            value = getattr(self, name)
            out.append(0.5 if value is None else float(value))
            out.append(0.0 if value is None else 1.0)
        out.append(0.0 if self.verify_supported is None else float(self.verify_supported))
        return out


@dataclass
class Decision:
    action: str            # act | act_flagged | escalate | refuse
    p: float
    signals: Signals
    reason: str = ""

    @property
    def acted(self) -> bool:
        return self.action in ("act", "act_flagged")


# --------------------------------------------------------------------------
# Calibrator
# --------------------------------------------------------------------------


class Calibrator:
    """Maps signals to p(correct).

    Before fitting, it uses a transparent hand-weighted rule so the system is
    usable on day one and its behaviour is inspectable. After fitting on
    labelled data it uses logistic regression, which is the only version whose
    probabilities should be trusted.
    """

    def __init__(self, weights: Sequence[float] | None = None, bias: float = 0.0,
                 fitted: bool = False):
        self.weights = list(weights) if weights else None
        self.bias = bias
        self.fitted = fitted

    # ---- untrained behaviour

    @staticmethod
    def _heuristic(s: Signals) -> float:
        # Hard vetoes first: these are not probabilistic.
        if s.validation is False:
            return 0.02
        if s.verify_supported is False:
            return 0.08
        if s.in_distribution is not None and s.in_distribution < 0.5:
            return 0.15

        parts: list[tuple[float, float]] = []          # (value, weight)
        if s.verify_confidence is not None:
            parts.append((s.verify_confidence, 3.0))   # the calibrated head we still have
        if s.route_confidence is not None:
            parts.append((s.route_confidence, 1.5))
        if s.retrieval_agreement is not None:
            parts.append((s.retrieval_agreement, 2.0))
        if s.self_consistency is not None:
            parts.append((s.self_consistency, 2.0))
        if s.validation is True:
            parts.append((0.9, 1.0))
        if not parts:
            return 0.4                                  # nothing measured: do not act
        total = sum(w for _, w in parts)
        return max(0.0, min(1.0, sum(v * w for v, w in parts) / total))

    # ---- trained behaviour

    def predict(self, s: Signals) -> float:
        if not self.fitted or self.weights is None:
            return self._heuristic(s)
        z = self.bias + sum(w * x for w, x in zip(self.weights, s.vector()))
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def fit(self, samples: Sequence[tuple[Signals, bool]], *, epochs: int = 400,
            lr: float = 0.15, l2: float = 1e-3) -> dict:
        """Fit logistic regression on (signals, was_correct) pairs.

        Plain gradient descent, no dependency: a few hundred rows and 17
        features do not need scikit-learn, and one less optional install is
        one less thing to fail on a user's laptop.
        """
        if len(samples) < 30:
            raise ValueError(
                f"need at least 30 labelled examples to fit a gate, got {len(samples)}; "
                f"until then the heuristic is the honest choice")
        X = [s.vector() for s, _ in samples]
        y = [1.0 if ok else 0.0 for _, ok in samples]
        n_features = len(X[0])
        w = [0.0] * n_features
        b = 0.0
        for _ in range(epochs):
            gw = [0.0] * n_features
            gb = 0.0
            for xi, yi in zip(X, y):
                z = b + sum(wj * xj for wj, xj in zip(w, xi))
                p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
                err = p - yi
                for j, xj in enumerate(xi):
                    gw[j] += err * xj
                gb += err
            m = len(X)
            w = [wj - lr * (gwj / m + l2 * wj) for wj, gwj in zip(w, gw)]
            b -= lr * gb / m
        self.weights, self.bias, self.fitted = w, b, True

        preds = [self.predict(s) for s, _ in samples]
        brier = sum((p - yi) ** 2 for p, yi in zip(preds, y)) / len(y)
        acc = sum(1 for p, yi in zip(preds, y) if (p >= 0.5) == (yi >= 0.5)) / len(y)
        return {"n": len(samples), "brier": round(brier, 4), "train_accuracy": round(acc, 4)}

    # ---- persistence

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(
            {"weights": self.weights, "bias": self.bias, "fitted": self.fitted,
             "signal_order": list(SIGNAL_ORDER)}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Calibrator":
        p = Path(path)
        if not p.exists():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(data.get("weights"), data.get("bias", 0.0), data.get("fitted", False))


# --------------------------------------------------------------------------
# Conformal thresholds
# --------------------------------------------------------------------------


class Conformal:
    """Split-conformal wrapper: pick a threshold with a guaranteed error rate.

    Given calibration scores for known-correct decisions and a target error
    rate alpha, `threshold` is the score above which the long-run error rate on
    exchangeable future data is at most alpha. That is a claim you can put in
    front of a stakeholder, unlike "we tuned it until it felt right".
    """

    def __init__(self, alpha: float = 0.02):
        self.alpha = alpha
        self.threshold: float | None = None
        self.n = 0

    def fit(self, scores_of_correct: Sequence[float]) -> float:
        scores = sorted(float(s) for s in scores_of_correct)
        self.n = len(scores)
        if self.n < 20:
            raise ValueError(f"conformal calibration needs >=20 correct examples, got {self.n}")
        # Finite-sample corrected quantile of the nonconformity score (1 - p).
        k = math.ceil((self.n + 1) * (1 - self.alpha))
        k = min(max(k, 1), self.n)
        self.threshold = scores[self.n - k]
        return self.threshold

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "threshold": self.threshold, "n": self.n}


# --------------------------------------------------------------------------
# Gate
# --------------------------------------------------------------------------


@dataclass
class GateConfig:
    tau_high: float = 0.80
    tau_low: float = 0.45
    require_validation: bool = True
    require_verifier_for_side_effects: bool = True


class Gate:
    def __init__(self, config: GateConfig | None = None,
                 calibrator: Calibrator | None = None,
                 conformal: Conformal | None = None):
        self.config = config or GateConfig()
        self.calibrator = calibrator or Calibrator()
        self.conformal = conformal

    @property
    def tau_high(self) -> float:
        """A fitted conformal threshold overrides the hand-picked one."""
        if self.conformal and self.conformal.threshold is not None:
            return max(self.config.tau_high, self.conformal.threshold)
        return self.config.tau_high

    def decide(self, signals: Signals, *, side_effects: bool = False) -> Decision:
        p = self.calibrator.predict(signals)

        if self.config.require_validation and signals.validation is False:
            return Decision("escalate", p, signals,
                            "failed schema or business validation: "
                            + "; ".join(signals.problems[:2]))

        if side_effects and self.config.require_verifier_for_side_effects:
            if signals.verify_supported is not True:
                return Decision("escalate", p, signals,
                                "a side-effecting call needs an explicit supporting verdict")

        if p >= self.tau_high:
            return Decision("act", p, signals, "above the acting threshold")
        if p >= self.config.tau_low:
            return Decision("act_flagged", p, signals,
                            "acting, but saying so -- confidence is mid-band")
        if signals.in_distribution is not None and signals.in_distribution < 0.5:
            return Decision("escalate", p, signals,
                            "out of distribution for the small model "
                            "(non-English input, or over the window budget)")
        return Decision("escalate", p, signals, "below the escalation threshold")

    def to_dict(self) -> dict:
        out = {"config": asdict(self.config), "calibrated": self.calibrator.fitted,
               "tau_high_effective": self.tau_high}
        if self.conformal:
            out["conformal"] = self.conformal.to_dict()
        return out


# --------------------------------------------------------------------------
# Signal helpers
# --------------------------------------------------------------------------


def score_in_distribution(text: str, *, budget_tokens: int = 224,
                          english_only: bool = True) -> float:
    """s6. Two known failure modes for the base model, both cheap to detect.

    The docs record *correct* Spanish calls scoring confidence 0.0, and
    non-English text fragments into ~1.7x more tokens. So off-English input is
    not "slightly worse", it is a different regime -- and the honest move is to
    route it to the heavy tier rather than trust a meaningless score.
    """
    from .budget import count_tokens

    if not text.strip():
        return 0.0
    non_ascii = sum(1 for c in text if ord(c) > 127)
    ratio = non_ascii / max(len(text), 1)
    score = 1.0
    if english_only and ratio > 0.08:
        score = min(score, 0.2)
    elif ratio > 0.02:
        score = min(score, 0.7)
    tokens = count_tokens(text)
    if tokens > budget_tokens:
        score = min(score, 0.3)
    elif tokens > budget_tokens * 0.75:
        score = min(score, 0.75)
    return score


def score_self_consistency(calls: Sequence[dict | None]) -> float:
    """s5. Agreement across repeated samples of the same turn.

    Two identical calls is a strong signal; two different tool names is a
    strong counter-signal. Cheap at ~120 ms and worth it on any decision that
    is about to have a side effect.
    """
    real = [c for c in calls if c]
    if len(real) < 2:
        return 0.5
    names = {c.get("name") for c in real}
    if len(names) > 1:
        return 0.1
    serialised = {json.dumps(c.get("arguments") or {}, sort_keys=True) for c in real}
    if len(serialised) == 1:
        return 1.0
    # Same tool, differing arguments: score by field-level agreement.
    dicts = [c.get("arguments") or {} for c in real]
    keys = set().union(*(d.keys() for d in dicts))
    if not keys:
        return 0.6
    agree = sum(1 for k in keys if len({json.dumps(d.get(k), sort_keys=True) for d in dicts}) == 1)
    return round(0.3 + 0.6 * agree / len(keys), 3)


def score_retrieval_agreement(plan, hits) -> float:
    """s4. Does the plan's own top result satisfy the plan's own filters?

    A plan whose best hit contradicts its filters is usually a grounding
    failure -- a hallucinated sender, an invented date window -- and it is
    detectable without a model.
    """
    from .kb.base import plan_matches_hit

    if not hits:
        return 0.25          # a plan that matches nothing is suspicious, not fatal
    top = hits[:3]
    matching = sum(1 for h in top if plan_matches_hit(plan, h))
    return round(0.35 + 0.65 * matching / len(top), 3)
