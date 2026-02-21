"""Tests for standard Solomonoff induction."""

import pytest
from esi.solomonoff import SolomonoffEngine


@pytest.fixture
def engine():
    e = SolomonoffEngine()
    e.build(max_body_length=8, max_steps=200)
    return e


class TestPrior:
    def test_total_mass_leq_one(self, engine):
        assert engine.total_prior_mass() <= 1.0

    def test_total_mass_positive(self, engine):
        assert engine.total_prior_mass() > 0.0

    def test_residual_nonnegative(self, engine):
        assert engine.residual_mass() >= 0.0

    def test_all_priors_positive(self, engine):
        for h in engine.hypotheses:
            assert h.prior > 0

    def test_shorter_program_higher_prior(self, engine):
        # Find a short and a long hypothesis
        short = [h for h in engine.hypotheses if len(h.body) == 4]
        long = [h for h in engine.hypotheses if len(h.body) == 8]
        if short and long:
            assert short[0].prior > long[0].prior


class TestConditioning:
    def test_matching_empty_evidence(self, engine):
        # Every program matches empty evidence
        assert len(engine.matching("")) == len(engine.hypotheses)

    def test_evidence_probability_positive(self, engine):
        assert engine.evidence_probability("") > 0

    def test_posterior_sums_to_one(self, engine):
        evidence = "0"
        post = engine.posterior(evidence)
        if post:
            total = sum(p for _, p in post)
            assert abs(total - 1.0) < 1e-10

    def test_posterior_empty_evidence(self, engine):
        post = engine.posterior("")
        total = sum(p for _, p in post)
        assert abs(total - 1.0) < 1e-10


class TestPrediction:
    def test_prediction_sums_to_one(self, engine):
        p0, p1 = engine.predict_next_bit("")
        assert abs(p0 + p1 - 1.0) < 1e-10

    def test_prediction_with_evidence(self, engine):
        p0, p1 = engine.predict_next_bit("0")
        assert p0 >= 0
        assert p1 >= 0
        assert abs(p0 + p1 - 1.0) < 1e-10
