"""
Extended ordered field δR for ESI.

Elements of δR are represented as truncated formal power series in ε,
the base infinitesimal:

    a_0 + a_1·ε + a_2·ε² + ... + a_k·ε^k

where a_0 is the "standard part" (a real number) and higher-order terms
capture infinitesimal distinctions.  ε is understood to be positive but
smaller than every positive real.

Ordering is lexicographic on the coefficient tuple (a_0, a_1, a_2, ...):
compare a_0 first; if equal, compare a_1; etc.  This matches the paper's
construction where the sequence ⟨r_n⟩ is eventually monotonic and the
ordering is defined pointwise-eventually.

Arithmetic follows the rules of formal power series truncated at order k.
"""

from __future__ import annotations

import math
from functools import total_ordering
from typing import Sequence, Tuple, Union

# Default maximum order of infinitesimal tracked.
DEFAULT_ORDER = 4

Scalar = Union[int, float]


@total_ordering
class DeltaReal:
    """An element of the extended ordered field δR.

    Internally stored as a tuple of floats (a_0, a_1, ..., a_k) representing
    a_0 + a_1·ε + a_2·ε² + ... + a_k·ε^k.
    """

    __slots__ = ("_coeffs",)

    # -- construction --------------------------------------------------------

    def __init__(self, coeffs: Sequence[float] | float | int = 0.0, *, order: int | None = None):
        if isinstance(coeffs, (int, float)):
            n = (order or DEFAULT_ORDER) + 1
            c = [0.0] * n
            c[0] = float(coeffs)
            self._coeffs: Tuple[float, ...] = tuple(c)
        else:
            self._coeffs = tuple(float(x) for x in coeffs)
        # Pad to at least DEFAULT_ORDER+1 entries
        if len(self._coeffs) < DEFAULT_ORDER + 1:
            self._coeffs = self._coeffs + (0.0,) * (DEFAULT_ORDER + 1 - len(self._coeffs))

    @classmethod
    def epsilon(cls, power: int = 1, order: int | None = None) -> DeltaReal:
        """Return ε^power."""
        n = (order or DEFAULT_ORDER) + 1
        if power >= n:
            # Beyond our truncation — treated as zero
            return cls(0.0, order=order)
        c = [0.0] * n
        c[power] = 1.0
        return cls(c)

    @classmethod
    def zero(cls, order: int | None = None) -> DeltaReal:
        return cls(0.0, order=order)

    @classmethod
    def one(cls, order: int | None = None) -> DeltaReal:
        return cls(1.0, order=order)

    # -- helpers -------------------------------------------------------------

    @property
    def order(self) -> int:
        return len(self._coeffs) - 1

    @property
    def standard_part(self) -> float:
        """The real (standard) component a_0."""
        return self._coeffs[0]

    @property
    def coeffs(self) -> Tuple[float, ...]:
        return self._coeffs

    def _align(self, other: DeltaReal) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        """Pad the shorter coefficient tuple with zeros."""
        a, b = self._coeffs, other._coeffs
        if len(a) < len(b):
            a = a + (0.0,) * (len(b) - len(a))
        elif len(b) < len(a):
            b = b + (0.0,) * (len(a) - len(b))
        return a, b

    def _coerce(self, other) -> DeltaReal:
        if isinstance(other, DeltaReal):
            return other
        if isinstance(other, (int, float)):
            return DeltaReal(other, order=self.order)
        return NotImplemented

    def is_zero(self) -> bool:
        return all(c == 0.0 for c in self._coeffs)

    def is_positive(self) -> bool:
        for c in self._coeffs:
            if c > 0:
                return True
            if c < 0:
                return False
        return False

    def is_infinitesimal(self) -> bool:
        """True if the standard part is zero but the value is nonzero."""
        return self._coeffs[0] == 0.0 and not self.is_zero()

    def leading_order(self) -> int | None:
        """Return the index of the first nonzero coefficient, or None if zero."""
        for i, c in enumerate(self._coeffs):
            if c != 0.0:
                return i
        return None

    # -- arithmetic ----------------------------------------------------------

    def __add__(self, other) -> DeltaReal:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        a, b = self._align(other)
        return DeltaReal(tuple(x + y for x, y in zip(a, b)))

    __radd__ = __add__

    def __neg__(self) -> DeltaReal:
        return DeltaReal(tuple(-c for c in self._coeffs))

    def __sub__(self, other) -> DeltaReal:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        a, b = self._align(other)
        return DeltaReal(tuple(x - y for x, y in zip(a, b)))

    def __rsub__(self, other) -> DeltaReal:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return other.__sub__(self)

    def __mul__(self, other) -> DeltaReal:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        a, b = self._align(other)
        n = len(a)
        result = [0.0] * n
        for i in range(n):
            for j in range(n - i):
                result[i + j] += a[i] * b[j]
        return DeltaReal(tuple(result))

    __rmul__ = __mul__

    def __truediv__(self, other) -> DeltaReal:
        """Polynomial long division in the ε-series.

        Given self = A(ε) and other = B(ε), compute Q(ε) such that
        A = B·Q (truncated).  Requires the leading coefficient of B to
        be nonzero.
        """
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        a, b = self._align(other)
        n = len(a)

        # Find leading term of divisor
        lead_b = None
        for i, c in enumerate(b):
            if c != 0.0:
                lead_b = i
                break
        if lead_b is None:
            raise ZeroDivisionError("Division by zero in δR")

        q = [0.0] * n
        remainder = list(a)
        for i in range(n):
            if i + lead_b >= n:
                break
            # The coefficient q[i] satisfies: remainder[i + lead_b] = b[lead_b] * q[i]
            q[i] = remainder[i + lead_b] / b[lead_b]
            for j in range(lead_b, n - i):
                remainder[i + j] -= q[i] * b[j]
        return DeltaReal(tuple(q))

    def __rtruediv__(self, other) -> DeltaReal:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return other.__truediv__(self)

    def __pow__(self, exp: int) -> DeltaReal:
        if not isinstance(exp, int) or exp < 0:
            raise ValueError("Only non-negative integer exponents are supported")
        result = DeltaReal.one(order=self.order)
        base = self
        while exp > 0:
            if exp % 2 == 1:
                result = result * base
            base = base * base
            exp //= 2
        return result

    # -- ordering (lexicographic on coefficients) ----------------------------

    def __eq__(self, other) -> bool:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        a, b = self._align(other)
        return a == b

    def __lt__(self, other) -> bool:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        a, b = self._align(other)
        for x, y in zip(a, b):
            if x < y:
                return True
            if x > y:
                return False
        return False

    def __hash__(self) -> int:
        return hash(self._coeffs)

    def __bool__(self) -> bool:
        return not self.is_zero()

    # -- display -------------------------------------------------------------

    def __repr__(self) -> str:
        parts = []
        for i, c in enumerate(self._coeffs):
            if c == 0.0:
                continue
            if i == 0:
                parts.append(f"{c:g}")
            elif i == 1:
                parts.append(f"{c:g}·ε")
            else:
                parts.append(f"{c:g}·ε^{i}")
        if not parts:
            return "DeltaReal(0)"
        return "DeltaReal(" + " + ".join(parts) + ")"

    def __float__(self) -> float:
        """Collapse to real by taking the standard part."""
        return self.standard_part
