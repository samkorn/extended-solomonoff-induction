"""
Extended Solomonoff Induction (ESI).

This module extends standard Solomonoff induction (solomonoff.py) with
the key innovation from the paper: using the extended ordered field δR
(delta_field.py) so that hypotheses beyond the model's finite capacity
receive *infinitesimal* credences rather than zero.

Key properties demonstrated:
1. A finitely complex hypothesis always dominates an infinitely complex
   one after conditioning on evidence (paper Section 5).
2. Among infinitely complex hypotheses, shorter ones dominate longer
   ones — the infinitesimal ordering is preserved through Bayesian
   updating.
3. The "triviality" problem of finite models (Section 6) is avoided:
   even when a hypothesis cannot be explicitly represented, it retains
   a positive (infinitesimal) credence that can grow if the model is
   later expanded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from esi.delta_field import DeltaReal
from esi.turing import (
    ExecutionResult,
    enumerate_programs,
    prefix_free_length,
    run,
)


@dataclass
class ESIHypothesis:
    """A hypothesis with a DeltaReal-valued prior."""
    body: str
    encoded_length: int
    prior: DeltaReal
    result: ExecutionResult
    is_explicit: bool  # False for residual/placeholder hypotheses


@dataclass
class ResidualClass:
    """Represents the aggregate of all unenumerated programs at a given
    body length (or length range).

    Since we cannot run these programs, we track only their aggregate
    prior mass as a DeltaReal infinitesimal, and a conservative estimate
    of how many could match any given evidence string.
    """
    body_length: int  # the body length this class represents
    count: int  # number of programs at this length (2^body_length)
    per_program_prior: DeltaReal  # infinitesimal prior for each program
    aggregate_prior: DeltaReal  # count * per_program_prior
    # Fraction of programs at this length expected to match evidence of
    # length n bits: heuristically 2^{-n} (random program produces any
    # given n-bit prefix with probability ~2^{-n}).
    match_fraction: float = 1.0


@dataclass
class ESIEngine:
    """Extended Solomonoff Induction engine."""

    explicit_hypotheses: List[ESIHypothesis] = field(default_factory=list)
    residual_classes: List[ResidualClass] = field(default_factory=list)
    _built: bool = False

    def build(
        self,
        max_body_length: int = 12,
        max_steps: int = 1000,
        residual_classes: int = 3,
    ) -> None:
        """Enumerate explicit programs and set up residual classes.

        Args:
            max_body_length: enumerate all programs up to this body length.
            max_steps: step limit for program execution.
            residual_classes: how many additional body-length classes to
                track as infinitesimal residuals beyond max_body_length.
        """
        self.explicit_hypotheses = []
        self.residual_classes = []

        # --- Explicit hypotheses ---
        for body in enumerate_programs(max_body_length):
            enc_len = prefix_free_length(len(body))
            # Explicit programs get a standard (real) prior
            prior = DeltaReal(2.0 ** (-enc_len))
            result = run(body, max_steps=max_steps)
            self.explicit_hypotheses.append(ESIHypothesis(
                body=body,
                encoded_length=enc_len,
                prior=prior,
                result=result,
                is_explicit=True,
            ))

        # --- Residual (infinitesimal) classes ---
        # Programs with body lengths beyond max_body_length are
        # unrepresentable.  We group them by body length and assign
        # infinitesimal priors.
        #
        # The key idea: each program of body length L has real prior
        # 2^{-(2L+1)}, but since we cannot enumerate them, we represent
        # this as an infinitesimal.  We use ε^k for the k-th residual
        # class, with a coefficient proportional to the actual prior.
        for k in range(1, residual_classes + 1):
            body_len = max_body_length + k * 4  # next instruction-aligned lengths
            enc_len = prefix_free_length(body_len)
            count = 2 ** body_len
            # Each program's prior as an infinitesimal: coefficient * ε^k
            # The coefficient captures the real-valued prior magnitude
            coeff = 2.0 ** (-enc_len)
            per_program = DeltaReal.epsilon(power=k) * coeff
            aggregate = per_program * count
            self.residual_classes.append(ResidualClass(
                body_length=body_len,
                count=count,
                per_program_prior=per_program,
                aggregate_prior=aggregate,
            ))

        self._built = True

    # -- querying -----------------------------------------------------------

    def explicit_matching(self, evidence: str) -> List[ESIHypothesis]:
        """Explicit hypotheses whose output starts with *evidence*."""
        return [
            h for h in self.explicit_hypotheses
            if h.result.output.startswith(evidence)
        ]

    def residual_matching_mass(self, evidence: str) -> DeltaReal:
        """Estimated aggregate infinitesimal mass of residual programs
        that could match *evidence*.

        Heuristic: a random program of sufficient length produces any
        particular n-bit prefix with probability ~2^{-n}.
        """
        n = len(evidence)
        total = DeltaReal.zero()
        for rc in self.residual_classes:
            frac = 2.0 ** (-n) if n > 0 else 1.0
            total = total + rc.aggregate_prior * frac
        return total

    def evidence_probability(self, evidence: str) -> DeltaReal:
        """P(E) as a DeltaReal, including both explicit and residual terms."""
        explicit = sum(
            (h.prior for h in self.explicit_matching(evidence)),
            start=DeltaReal.zero(),
        )
        residual = self.residual_matching_mass(evidence)
        return explicit + residual

    def posterior(self, evidence: str) -> List[Tuple[ESIHypothesis, DeltaReal]]:
        """Posterior credences for explicit hypotheses given evidence.

        Returns (hypothesis, P(H|E)) pairs where P(H|E) = P(H) / P(E),
        with both values in δR.
        """
        p_e = self.evidence_probability(evidence)
        if p_e.is_zero():
            return []
        matches = self.explicit_matching(evidence)
        return [(h, h.prior / p_e) for h in matches]

    def residual_posterior(self, evidence: str) -> DeltaReal:
        """Total posterior credence assigned to all residual (infinitesimal)
        hypotheses, given evidence.

        This is the "humility" term: how much credence the model assigns
        to hypotheses it cannot explicitly represent.
        """
        p_e = self.evidence_probability(evidence)
        if p_e.is_zero():
            return DeltaReal.zero()
        return self.residual_matching_mass(evidence) / p_e

    def predict_next_bit(self, evidence: str) -> Tuple[DeltaReal, DeltaReal]:
        """Predict P(next=0|E) and P(next=1|E) as DeltaReals."""
        p_e = self.evidence_probability(evidence)
        if p_e.is_zero():
            half = DeltaReal(0.5)
            return (half, half)
        p_0 = self.evidence_probability(evidence + "0")
        p_1 = self.evidence_probability(evidence + "1")
        total = p_0 + p_1
        if total.is_zero():
            half = DeltaReal(0.5)
            return (half, half)
        return (p_0 / total, p_1 / total)

    # -- analysis -----------------------------------------------------------

    def dominance_report(self, evidence: str, top_k: int = 10) -> str:
        """Show how finite hypotheses dominate infinitesimal ones.

        This demonstrates the paper's key result from Section 5:
        if any finitely-complex hypothesis matches the evidence, it will
        have a standard (real-valued) posterior that dominates all
        infinitesimal posteriors.
        """
        lines = [
            f"=== ESI Dominance Report ===",
            f"Evidence: '{evidence}'",
            f"",
        ]

        p_e = self.evidence_probability(evidence)
        lines.append(f"P(E) = {p_e}")
        lines.append(f"  Standard part: {p_e.standard_part:.6g}")
        lines.append(f"  Infinitesimal? {p_e.is_infinitesimal()}")
        lines.append("")

        # Explicit posteriors
        post = self.posterior(evidence)
        post.sort(key=lambda hp: hp[1], reverse=True)
        has_finite_match = any(
            not hp[1].is_infinitesimal() and not hp[1].is_zero()
            for hp in post
        )

        lines.append(f"Explicit hypotheses matching: {len(post)}")
        for h, p in post[:top_k]:
            lines.append(
                f"  body={h.body!r:20s}  len={h.encoded_length:2d}  "
                f"prior={h.prior}  posterior={p}"
            )

        # Residual posterior
        res_post = self.residual_posterior(evidence)
        lines.append(f"")
        lines.append(f"Residual (infinitesimal) posterior: {res_post}")
        lines.append(f"  Standard part: {res_post.standard_part:.6g}")
        lines.append(f"  Infinitesimal? {res_post.is_infinitesimal()}")

        lines.append("")
        if has_finite_match:
            lines.append(
                "RESULT: Finite hypotheses dominate. Residual posterior "
                "is infinitesimal relative to explicit posteriors."
            )
        else:
            lines.append(
                "RESULT: No finite hypothesis matches. All posterior mass "
                "is infinitesimal — model should consider expanding its "
                "hypothesis space."
            )

        return "\n".join(lines)

    def triviality_comparison(self, evidence: str) -> str:
        """Demonstrate the triviality problem and how ESI avoids it.

        Standard (naive) finite Solomonoff: if no enumerated program
        matches, P(E) = 0 and no prediction is possible.

        ESI: the residual infinitesimal mass means P(E) > 0 (though
        infinitesimal) and predictions remain well-defined.
        """
        lines = ["=== Triviality Comparison ===", ""]

        # Standard approach
        explicit_pe = sum(
            h.prior.standard_part
            for h in self.explicit_matching(evidence)
        )
        lines.append(f"Standard Solomonoff P(E) = {explicit_pe:.6g}")
        if explicit_pe == 0:
            lines.append("  -> TRIVIAL: P(E) = 0, cannot condition on E!")
        else:
            lines.append("  -> OK: can condition on E")

        # ESI approach
        esi_pe = self.evidence_probability(evidence)
        lines.append(f"")
        lines.append(f"ESI P(E) = {esi_pe}")
        if esi_pe.is_zero():
            lines.append("  -> Zero even in ESI (shouldn't happen with residuals)")
        elif esi_pe.is_infinitesimal():
            lines.append(
                "  -> Infinitesimal: no finite hypothesis matches, but "
                "conditioning is still well-defined in δR!"
            )
        else:
            lines.append("  -> Standard (real-valued): finite hypotheses match.")

        return "\n".join(lines)
