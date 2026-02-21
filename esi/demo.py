#!/usr/bin/env python3
"""
Demonstrations of Extended Solomonoff Induction.

Run with:  python -m esi.demo
"""

from __future__ import annotations

from esi.delta_field import DeltaReal
from esi.solomonoff import SolomonoffEngine
from esi.extended_solomonoff import ESIEngine


def demo_delta_field():
    """Demonstrate basic δR arithmetic and ordering."""
    print("=" * 60)
    print("DEMO 1: The Extended Ordered Field δR")
    print("=" * 60)
    print()

    one = DeltaReal.one()
    eps = DeltaReal.epsilon(1)
    eps2 = DeltaReal.epsilon(2)
    zero = DeltaReal.zero()

    print(f"1   = {one}")
    print(f"ε   = {eps}")
    print(f"ε²  = {eps2}")
    print(f"0   = {zero}")
    print()

    # Ordering
    print("Ordering (lexicographic on coefficients):")
    print(f"  0 < ε²  ? {zero < eps2}")
    print(f"  ε² < ε  ? {eps2 < eps}")
    print(f"  ε < 1   ? {eps < one}")
    print(f"  ε > 0   ? {eps > zero}")
    print()

    # A real number plus infinitesimal
    x = DeltaReal(0.5) + eps * 3
    print(f"0.5 + 3ε = {x}")
    print(f"  Standard part: {x.standard_part}")
    print(f"  Is infinitesimal? {x.is_infinitesimal()}")
    print()

    # Infinitesimal vs infinitesimal
    a = eps * 5
    b = eps * 3 + eps2 * 100
    print(f"5ε         = {a}")
    print(f"3ε + 100ε² = {b}")
    print(f"  5ε > 3ε + 100ε²  ? {a > b}")
    print(f"  (because ε dominates ε² regardless of coefficients)")
    print()

    # Division
    p = DeltaReal(0.25) + eps * 2
    q = DeltaReal(0.5) + eps
    r = p / q
    print(f"({p}) / ({q}) = {r}")
    print(f"  Standard part: {r.standard_part}")
    print()


def demo_standard_solomonoff():
    """Standard Solomonoff induction over small program space."""
    print("=" * 60)
    print("DEMO 2: Standard Solomonoff Induction")
    print("=" * 60)
    print()

    engine = SolomonoffEngine()
    engine.build(max_body_length=8, max_steps=200)

    print(f"Enumerated {len(engine.hypotheses)} programs")
    print(f"Total prior mass: {engine.total_prior_mass():.6f}")
    print(f"Residual mass:    {engine.residual_mass():.6f}")
    print()

    # Show what programs produce
    print("Programs producing non-empty output:")
    producers = [h for h in engine.hypotheses if h.result.output]
    producers.sort(key=lambda h: len(h.result.output))
    for h in producers[:20]:
        print(
            f"  body={h.body!r:20s}  len={h.encoded_length:2d}  "
            f"prior={h.prior:.4g}  output={h.result.output!r}"
        )
    print()

    # Condition on evidence
    for evidence in ["0", "1", "00", "01"]:
        p_e = engine.evidence_probability(evidence)
        matches = len(engine.matching(evidence))
        print(f"P('{evidence}') = {p_e:.6g}  ({matches} matching programs)")

    print()

    # Prediction
    evidence = "0"
    p0, p1 = engine.predict_next_bit(evidence)
    print(f"Given evidence '{evidence}':")
    print(f"  P(next=0) = {p0:.4f}")
    print(f"  P(next=1) = {p1:.4f}")
    print()


def demo_esi_dominance():
    """Demonstrate how ESI handles finite vs infinite complexity."""
    print("=" * 60)
    print("DEMO 3: ESI — Finite Dominates Infinite")
    print("=" * 60)
    print()

    engine = ESIEngine()
    engine.build(max_body_length=8, max_steps=200, residual_classes=3)

    print(f"Explicit hypotheses: {len(engine.explicit_hypotheses)}")
    print(f"Residual classes:    {len(engine.residual_classes)}")
    for rc in engine.residual_classes:
        print(
            f"  Body length {rc.body_length}: {rc.count} programs, "
            f"aggregate prior = {rc.aggregate_prior}"
        )
    print()

    # Case 1: evidence that matches some explicit hypothesis
    evidence = "0"
    print(engine.dominance_report(evidence))
    print()

    # Case 2: evidence that probably matches no explicit hypothesis
    # (a long, specific sequence)
    long_evidence = "01010101010101"
    print(engine.dominance_report(long_evidence))
    print()


def demo_triviality():
    """Demonstrate the triviality problem and ESI's solution."""
    print("=" * 60)
    print("DEMO 4: Triviality in Finite Models (Section 6)")
    print("=" * 60)
    print()

    engine = ESIEngine()
    engine.build(max_body_length=8, max_steps=200, residual_classes=3)

    # A short evidence string (likely has explicit matches)
    print("--- Short evidence (likely has explicit matches) ---")
    print(engine.triviality_comparison("0"))
    print()

    # A long evidence string (unlikely to match any 8-bit program)
    print("--- Long evidence (unlikely to match any short program) ---")
    print(engine.triviality_comparison("0110100110010110"))
    print()

    # ESI prediction even when no explicit hypothesis matches
    long_ev = "0110100110010110"
    p0, p1 = engine.predict_next_bit(long_ev)
    print(f"ESI prediction given '{long_ev}':")
    print(f"  P(next=0) = {p0}")
    print(f"  P(next=1) = {p1}")
    print(f"  (Both infinitesimal in magnitude, but well-defined ratio!)")
    print()


def demo_esi_prediction():
    """Compare standard vs ESI next-bit prediction."""
    print("=" * 60)
    print("DEMO 5: Predictive Comparison — Standard vs ESI")
    print("=" * 60)
    print()

    std_engine = SolomonoffEngine()
    std_engine.build(max_body_length=8, max_steps=200)

    esi_engine = ESIEngine()
    esi_engine.build(max_body_length=8, max_steps=200, residual_classes=3)

    sequence = "01010"
    print(f"Predicting next bit after each prefix of '{sequence}':")
    print(f"{'Prefix':<12} {'Std P(0)':<12} {'Std P(1)':<12} {'ESI P(0) std':<14} {'ESI P(1) std':<14}")
    print("-" * 64)

    for i in range(len(sequence) + 1):
        prefix = sequence[:i]
        s0, s1 = std_engine.predict_next_bit(prefix)
        e0, e1 = esi_engine.predict_next_bit(prefix)
        print(
            f"'{prefix}'{'': <{10 - len(prefix)}} "
            f"{s0:<12.4f} {s1:<12.4f} "
            f"{e0.standard_part:<14.4f} {e1.standard_part:<14.4f}"
        )
    print()
    print(
        "Note: ESI's standard parts match standard Solomonoff when finite "
        "hypotheses dominate. The difference is in the infinitesimal "
        "corrections that keep the model epistemically honest about "
        "unrepresented hypotheses."
    )
    print()


def main():
    demo_delta_field()
    print("\n")
    demo_standard_solomonoff()
    print("\n")
    demo_esi_dominance()
    print("\n")
    demo_triviality()
    print("\n")
    demo_esi_prediction()


if __name__ == "__main__":
    main()
