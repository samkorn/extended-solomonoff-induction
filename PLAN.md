# Implementation Plan: Finite Approximation of Extended Solomonoff Induction

## Overview

The paper defines ESI as an extension of Solomonoff Induction that uses an
extended ordered field (δR) instead of the reals, allowing infinitesimal credences
for infinitely complex hypotheses. Section 6 discusses the challenge of finite
models: a finite machine can only represent finitely many hypotheses, and the
naive approach trivially assigns credence 0 to all unrepresentable hypotheses.

The goal is to build a computational approximation that:
1. Implements standard Solomonoff induction over a finite hypothesis space
2. Extends it with the ESI infinitesimal bookkeeping so that unrepresentable
   hypotheses retain non-trivial (infinitesimal) credences and ordering information
3. Demonstrates the key theoretical result: finitely complex hypotheses dominate
   infinitely complex ones, and among infinitely complex hypotheses the less
   complex one dominates

## Architecture

Python project with the following modules:

### 1. `esi/delta_field.py` — The Extended Field δR

Implement the extended ordered field from Section 4:
- Each element is represented as a pair `(standard: float, non_standard: float)`
  where `non_standard` is a coefficient on ε (the base infinitesimal)
- More precisely, represent elements as `(s, n)` where the value means `s + n*ε`
  and ε is understood to be smaller than any positive real
- Lexicographic ordering: compare standard parts first, then non-standard parts
- Arithmetic: addition, multiplication, division all defined component-wise
  following the paper's field construction
- Special constants:
  - `ε = (0, 1)` — the base infinitesimal (representing ⟨2^{-1}, 2^{-2}, ...⟩)
  - `0 = (0, 0)`, `1 = (1, 0)`
- Support higher-order infinitesimals for different complexity classes:
  `ε^k` for programs of "effective infinite length" proportional to k

### 2. `esi/turing.py` — Minimal Program Interpreter

Rather than a full UTM, use a simple but Turing-complete language (BF-like
or a minimal binary instruction set) as the program space:
- Programs are binary strings interpreted as instructions
- Provide `run(program, max_steps) -> output_bits | None`
- Timeout/step-limit to handle non-halting programs
- Track whether a program halted, is still running, or produced output
- Prefix-free encoding: use a self-delimiting code scheme so no program is
  a prefix of another (e.g., length-prefixed binary strings)

### 3. `esi/solomonoff.py` — Standard Solomonoff Prior + Bayesian Update

Implement classical Solomonoff induction as the baseline:
- Enumerate all binary programs up to length `max_length`
- For each program, compute prior: `P(H) = 2^{-length(H)}`
- Run each program and record its output (with step limit)
- Given observed evidence string E, compute:
  - `P(E) = Σ P(H)` for all H whose output starts with E
  - `P(H|E) = P(H) / P(E)` for matching hypotheses (deterministic case)
- Predict next bit: `P(next=1|E) = P(E+"1") / P(E)`

### 4. `esi/extended_solomonoff.py` — ESI Extension

Extend the Solomonoff engine with ESI's infinitesimal accounting:
- Use `DeltaReal` values from `delta_field.py` instead of plain floats
- For representable hypotheses (length ≤ max_length): prior is `(2^{-len}, 0)`,
  a standard real value
- For the unrepresentable tail: compute a residual infinitesimal mass
  representing all programs longer than `max_length`. The aggregate prior
  mass of all programs of length `n` is exactly `1` (since there are `2^n` programs
  each with prior `2^{-n}`), but only programs that match evidence E contribute.
  The residual is tracked as an infinitesimal term `(0, c)` for some coefficient
  c derived from the fraction of the hypothesis space that could still match
- Bayesian update uses `DeltaReal` division, preserving infinitesimal terms
- Key demonstration: when at least one finite-length hypothesis matches,
  it dominates (its posterior ≈ 1 minus infinitesimal), matching the paper's
  result from Section 5
- When *no* finite-length hypothesis matches, the posterior is computed over
  infinitesimal terms, preserving relative ordering (the less complex infinite
  hypothesis wins)

### 5. `esi/demo.py` — Demonstrations and Examples

Reproduce the paper's examples computationally:

**Demo 1: Coin toss sequence (Section 4.1)**
- Define hypotheses S (direct print), C (compressed), P (finite program)
- Show that P(S|X) vs P(C|X) vs P(P|X) matches the paper's analysis
- Demonstrate infinitesimal ordering

**Demo 2: Triviality problem (Section 6)**
- Show naive Solomonoff: model with 4 representable states, rest get P=0
- Show ESI version: unrepresentable states get infinitesimal credences
- Expand model to include more states, show credences update consistently

**Demo 3: Predictive inference**
- Feed a simple binary sequence (e.g., 010101...) to both standard and
  ESI Solomonoff induction
- Show next-bit prediction accuracy
- Show how ESI's residual term affects confidence calibration (the model
  is slightly less than 100% confident in representable hypotheses, which
  is more epistemically honest)

### 6. `tests/` — Unit Tests

- `test_delta_field.py`: field axioms, ordering, arithmetic edge cases
- `test_turing.py`: program execution, halting, output correctness
- `test_solomonoff.py`: prior sums to ≤ 1, Bayes update correctness
- `test_extended.py`: ESI-specific properties (infinitesimal ordering,
  dominance of finite over infinite hypotheses)

## Implementation Order

1. `delta_field.py` — the foundation; everything else depends on it
2. `turing.py` — independent of delta_field, can be built in parallel
3. `solomonoff.py` — standard induction using the Turing interpreter
4. `extended_solomonoff.py` — ESI layer on top of solomonoff + delta_field
5. `demo.py` — tie it all together with the paper's examples
6. Tests throughout

## Key Design Decisions

**Why (standard, non_standard) pairs instead of full sequences?**
The paper represents δR elements as sequences ⟨r_1, r_2, ...⟩, but notes that
unlike hyperreals, only finitely many indices can be non-monotonic, so no
ultrafilter is needed. For computation, we can collapse this to a pair (s, n)
where s is the standard part (limit of the sequence) and n captures the
infinitesimal coefficient. For finer granularity (e.g., distinguishing ε from
ε^2), we can use a polynomial representation: `s + a_1*ε + a_2*ε^2 + ...`
truncated at some finite order.

**Program language choice:**
A minimal binary instruction set (e.g., simplified BF with binary encoding)
keeps program enumeration tractable. Programs up to length ~16-20 bits
give a space of 2^16 to 2^20 programs, which is feasible to enumerate and
run with timeouts.

**Prefix-free codes:**
Use a self-delimiting scheme: each program starts with its length in unary
(n ones followed by a zero), then n bits of content. This ensures the
Kraft inequality holds and priors sum to ≤ 1, matching the paper's
requirement.
