import random

import pytest

from needlepool.gate import (Calibrator, Conformal, Gate, GateConfig, Signals,
                             score_in_distribution, score_self_consistency)


def test_missing_confidence_is_not_read_as_zero():
    """A tuned worker returns confidence=None. If that were read as 0.0 the
    gate would escalate every tuned decision -- the exact trap in Needle's
    fine-tuning behaviour."""
    tuned = Signals(route_confidence=None, verify_confidence=0.9, validation=True,
                    verify_supported=True, retrieval_agreement=0.9)
    certain_wrong = Signals(route_confidence=0.0, verify_confidence=0.9, validation=True,
                            verify_supported=True, retrieval_agreement=0.9)
    gate = Gate()
    assert gate.decide(tuned).p > gate.decide(certain_wrong).p


def test_validation_failure_vetoes_regardless_of_confidence():
    gate = Gate()
    decision = gate.decide(Signals(validation=False, verify_confidence=0.99,
                                   verify_supported=True, problems=["bad date"]))
    assert decision.action == "escalate"
    assert "validation" in decision.reason


def test_side_effect_without_a_supporting_verdict_escalates():
    gate = Gate()
    signals = Signals(verify_confidence=0.95, validation=True, verify_supported=None,
                      retrieval_agreement=1.0, self_consistency=1.0)
    assert gate.decide(signals, side_effects=True).action == "escalate"
    signals.verify_supported = True
    assert gate.decide(signals, side_effects=True).acted


def test_three_bands():
    gate = Gate(GateConfig(tau_high=0.8, tau_low=0.45))
    high = Signals(verify_confidence=0.97, verify_supported=True, validation=True,
                   retrieval_agreement=1.0, self_consistency=1.0, route_confidence=0.95)
    mid = Signals(verify_confidence=0.6, verify_supported=True, validation=True,
                  retrieval_agreement=0.6, self_consistency=0.6)
    low = Signals(verify_confidence=0.2, verify_supported=True, validation=True,
                  retrieval_agreement=0.3, self_consistency=0.2)
    assert gate.decide(high).action == "act"
    assert gate.decide(mid).action == "act_flagged"
    assert gate.decide(low).action == "escalate"


def test_nothing_measured_means_do_not_act():
    assert Gate().decide(Signals()).action == "escalate"


def test_non_english_is_treated_as_a_different_regime():
    """The docs record correct Spanish calls scoring confidence 0.0. Off-English
    input must route to the heavy tier rather than trust a meaningless score."""
    assert score_in_distribution("when did Ramesh send the lease") == 1.0
    assert score_in_distribution("रमेश ने पट्टा कब भेजा था") < 0.5


def test_over_window_input_is_downgraded():
    assert score_in_distribution("word " * 400) < 0.5


def test_self_consistency_signal():
    a = {"name": "mail_query", "arguments": {"terms": "lease", "sender": "Ramesh"}}
    assert score_self_consistency([a, dict(a)]) == 1.0
    b = {"name": "mail_query", "arguments": {"terms": "lease", "sender": "Asha"}}
    assert 0.1 < score_self_consistency([a, b]) < 1.0
    c = {"name": "note_write", "arguments": {}}
    assert score_self_consistency([a, c]) < 0.2


def test_calibrator_fit_and_roundtrip(tmp_path):
    rng = random.Random(7)
    samples = []
    for _ in range(240):
        good = rng.random() < 0.6
        base = 0.85 if good else 0.3
        s = Signals(verify_confidence=min(1, max(0, base + rng.gauss(0, .12))),
                    route_confidence=min(1, max(0, base + rng.gauss(0, .15))),
                    retrieval_agreement=min(1, max(0, base + rng.gauss(0, .1))),
                    self_consistency=1.0 if good else 0.4,
                    validation=True, verify_supported=good)
        samples.append((s, good))

    cal = Calibrator()
    report = cal.fit(samples)
    assert report["train_accuracy"] > 0.8
    assert report["brier"] < 0.2

    path = tmp_path / "gate.json"
    cal.save(path)
    assert Calibrator.load(path).fitted


def test_calibrator_refuses_to_pretend_on_thin_data():
    with pytest.raises(ValueError, match="at least 30"):
        Calibrator().fit([(Signals(), True)] * 5)


def test_conformal_threshold_bounds_the_error_rate():
    scores = [i / 100 for i in range(30, 100)]
    conformal = Conformal(alpha=0.05)
    threshold = conformal.fit(scores)
    below = sum(1 for s in scores if s < threshold) / len(scores)
    assert below <= 0.10
    assert Gate(GateConfig(tau_high=0.5), conformal=conformal).tau_high >= threshold
