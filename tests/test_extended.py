"""Tests for Extended Solomonoff Induction."""

import pytest
from esi.delta_field import DeltaReal
from esi.extended_solomonoff import ESIEngine


@pytest.fixture
def engine():
    e = ESIEngine()
    e.build(max_body_length=8, max_steps=200, residual_classes=3)
    return e


class TestBuild:
    def test_has_explicit_hypotheses(self, engine):
        assert len(engine.explicit_hypotheses) > 0

    def test_has_residual_classes(self, engine):
        assert len(engine.residual_classes) == 3

    def test_explicit_priors_are_standard(self, engine):
        for h in engine.explicit_hypotheses:
            assert h.prior.standard_part > 0
            assert not h.prior.is_infinitesimal()

    def test_residual_priors_are_infinitesimal(self, engine):
        for rc in engine.residual_classes:
            assert rc.aggregate_prior.is_infinitesimal()
            assert rc.aggregate_prior.is_positive()


class TestDominance:
    """Test the paper's key result: finite dominates infinite."""

    def test_finite_posterior_is_standard(self, engine):
        """When explicit hypotheses match, their posteriors have
        nonzero standard parts."""
        evidence = "0"
        post = engine.posterior(evidence)
        if post:
            total_std = sum(p.standard_part for _, p in post)
            assert total_std > 0

    def test_residual_posterior_is_infinitesimal_when_finite_matches(self, engine):
        """When explicit hypotheses match, the residual posterior
        should be infinitesimal."""
        evidence = "0"
        explicit_matches = engine.explicit_matching(evidence)
        if explicit_matches:
            res = engine.residual_posterior(evidence)
            assert res.is_infinitesimal()

    def test_evidence_probability_has_standard_part_when_matched(self, engine):
        evidence = ""  # every program matches empty evidence
        p_e = engine.evidence_probability(evidence)
        assert p_e.standard_part > 0


class TestTriviality:
    """Test that ESI avoids the triviality problem."""

    def test_long_evidence_nonzero_probability(self, engine):
        """Even if no explicit hypothesis matches long evidence,
        P(E) should be nonzero (infinitesimal) in ESI."""
        long_evidence = "0110100110010110"
        p_e = engine.evidence_probability(long_evidence)
        # Should be positive (possibly infinitesimal)
        assert p_e.is_positive()

    def test_long_evidence_prediction_defined(self, engine):
        """Prediction should work even when only residuals match."""
        long_evidence = "0110100110010110"
        p0, p1 = engine.predict_next_bit(long_evidence)
        # Both should be positive
        assert p0.is_positive()
        assert p1.is_positive()


class TestPrediction:
    def test_prediction_with_evidence(self, engine):
        p0, p1 = engine.predict_next_bit("0")
        total = p0 + p1
        # Total should be close to 1 (in standard part)
        assert abs(total.standard_part - 1.0) < 1e-10

    def test_empty_evidence(self, engine):
        p0, p1 = engine.predict_next_bit("")
        total = p0 + p1
        assert abs(total.standard_part - 1.0) < 1e-10
