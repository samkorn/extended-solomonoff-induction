"""
Standard Solomonoff Induction over a finite hypothesis space.

Given a universal language (esi.turing), this module:
1. Enumerates all programs up to a maximum body length.
2. Assigns the algorithmic prior  P(H) = 2^{-ℓ(H)}  where ℓ(H) is the
   prefix-free encoded length of program H.
3. Runs each program to record its output.
4. Computes posterior credences given observed evidence via Bayes' rule.
5. Predicts the next bit of a sequence.

This serves as the "standard" baseline that ESI extends.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from esi.turing import (
    ExecutionResult,
    enumerate_programs,
    prefix_free_length,
    run,
)


@dataclass
class Hypothesis:
    """A single hypothesis (program) with cached execution."""
    body: str  # raw program body (binary string)
    encoded_length: int  # prefix-free encoded length
    prior: float  # 2^{-encoded_length}
    result: ExecutionResult  # cached execution result


@dataclass
class SolomonoffEngine:
    """Standard Solomonoff induction engine over a finite program space."""

    hypotheses: List[Hypothesis] = field(default_factory=list)
    _built: bool = False

    # -- construction -------------------------------------------------------

    def build(
        self,
        max_body_length: int = 12,
        max_steps: int = 1000,
    ) -> None:
        """Enumerate and execute all programs up to *max_body_length*."""
        self.hypotheses = []
        for body in enumerate_programs(max_body_length):
            enc_len = prefix_free_length(len(body))
            prior = 2.0 ** (-enc_len)
            result = run(body, max_steps=max_steps)
            self.hypotheses.append(Hypothesis(
                body=body,
                encoded_length=enc_len,
                prior=prior,
                result=result,
            ))
        self._built = True

    # -- querying -----------------------------------------------------------

    def matching(self, evidence: str) -> List[Hypothesis]:
        """Return hypotheses whose output starts with *evidence*."""
        assert self._built, "Call build() first"
        return [
            h for h in self.hypotheses
            if h.result.output.startswith(evidence)
        ]

    def evidence_probability(self, evidence: str) -> float:
        """P(E) = Σ P(H) for H compatible with evidence."""
        return sum(h.prior for h in self.matching(evidence))

    def posterior(self, evidence: str) -> List[Tuple[Hypothesis, float]]:
        """Return (hypothesis, posterior) pairs given evidence.

        P(H|E) = P(H) / P(E)  for each H compatible with E.
        """
        matches = self.matching(evidence)
        p_e = sum(h.prior for h in matches)
        if p_e == 0:
            return []
        return [(h, h.prior / p_e) for h in matches]

    def predict_next_bit(self, evidence: str) -> Tuple[float, float]:
        """Predict the probability of the next bit being 0 or 1.

        Returns (P(next=0 | evidence), P(next=1 | evidence)).
        """
        p_e = self.evidence_probability(evidence)
        if p_e == 0:
            return (0.5, 0.5)  # no information
        p_0 = self.evidence_probability(evidence + "0")
        p_1 = self.evidence_probability(evidence + "1")
        total = p_0 + p_1
        if total == 0:
            return (0.5, 0.5)
        return (p_0 / total, p_1 / total)

    def total_prior_mass(self) -> float:
        """Sum of priors over all enumerated hypotheses (should be ≤ 1)."""
        return sum(h.prior for h in self.hypotheses)

    def residual_mass(self) -> float:
        """Prior mass not accounted for by enumerated hypotheses.

        This is the probability mass belonging to programs longer than
        our max_body_length.  ESI represents this as an infinitesimal.
        """
        return 1.0 - self.total_prior_mass()

    # -- display ------------------------------------------------------------

    def summary(self, evidence: str = "", top_k: int = 10) -> str:
        """Human-readable summary of posteriors given evidence."""
        lines = [f"Evidence: '{evidence}'"]
        p_e = self.evidence_probability(evidence)
        lines.append(f"P(E) = {p_e:.6g}")
        lines.append(f"Matching hypotheses: {len(self.matching(evidence))}")
        lines.append(f"Total enumerated prior mass: {self.total_prior_mass():.6g}")
        lines.append(f"Residual (unenumerated) mass: {self.residual_mass():.6g}")
        lines.append("")

        post = self.posterior(evidence)
        post.sort(key=lambda hp: hp[1], reverse=True)
        lines.append(f"Top {min(top_k, len(post))} posteriors:")
        for h, p in post[:top_k]:
            lines.append(
                f"  body={h.body!r:20s}  len={h.encoded_length:2d}  "
                f"prior={h.prior:.4g}  posterior={p:.4g}  "
                f"output={h.result.output!r:.40s}"
            )
        return "\n".join(lines)
