"""Tests for the extended ordered field δR."""

import pytest
from esi.delta_field import DeltaReal


class TestConstruction:
    def test_from_scalar(self):
        x = DeltaReal(3.0)
        assert x.standard_part == 3.0
        assert x.coeffs[0] == 3.0
        assert all(c == 0.0 for c in x.coeffs[1:])

    def test_from_int(self):
        x = DeltaReal(5)
        assert x.standard_part == 5.0

    def test_from_coeffs(self):
        x = DeltaReal([1.0, 2.0, 3.0])
        assert x.coeffs[0] == 1.0
        assert x.coeffs[1] == 2.0
        assert x.coeffs[2] == 3.0

    def test_epsilon(self):
        e = DeltaReal.epsilon(1)
        assert e.standard_part == 0.0
        assert e.coeffs[1] == 1.0

    def test_epsilon_power(self):
        e2 = DeltaReal.epsilon(2)
        assert e2.standard_part == 0.0
        assert e2.coeffs[1] == 0.0
        assert e2.coeffs[2] == 1.0

    def test_zero(self):
        z = DeltaReal.zero()
        assert z.is_zero()

    def test_one(self):
        o = DeltaReal.one()
        assert o.standard_part == 1.0


class TestOrdering:
    def test_equality(self):
        assert DeltaReal(1.0) == DeltaReal(1.0)
        assert DeltaReal.epsilon(1) == DeltaReal.epsilon(1)

    def test_real_ordering(self):
        assert DeltaReal(1.0) < DeltaReal(2.0)
        assert DeltaReal(2.0) > DeltaReal(1.0)

    def test_infinitesimal_positive(self):
        assert DeltaReal.epsilon(1) > DeltaReal.zero()

    def test_infinitesimal_less_than_real(self):
        eps = DeltaReal.epsilon(1)
        tiny = DeltaReal(1e-100)
        assert eps < tiny

    def test_epsilon_dominates_epsilon_squared(self):
        e1 = DeltaReal.epsilon(1)
        e2 = DeltaReal.epsilon(2) * 1000
        assert e1 > e2

    def test_same_order_comparison(self):
        a = DeltaReal.epsilon(1) * 5
        b = DeltaReal.epsilon(1) * 3
        assert a > b

    def test_zero_less_than_any_positive(self):
        z = DeltaReal.zero()
        assert z < DeltaReal(0.001)
        assert z < DeltaReal.epsilon(1)
        assert z < DeltaReal.epsilon(3)


class TestArithmetic:
    def test_addition(self):
        a = DeltaReal(1.0) + DeltaReal(2.0)
        assert a == DeltaReal(3.0)

    def test_addition_with_infinitesimals(self):
        a = DeltaReal(1.0) + DeltaReal.epsilon(1)
        assert a.standard_part == 1.0
        assert a.coeffs[1] == 1.0

    def test_subtraction(self):
        a = DeltaReal(3.0) - DeltaReal(1.0)
        assert a == DeltaReal(2.0)

    def test_negation(self):
        a = -DeltaReal(3.0)
        assert a == DeltaReal(-3.0)

    def test_scalar_addition(self):
        a = DeltaReal(1.0) + 2
        assert a == DeltaReal(3.0)

    def test_multiplication(self):
        a = DeltaReal(2.0) * DeltaReal(3.0)
        assert a == DeltaReal(6.0)

    def test_epsilon_times_epsilon(self):
        e = DeltaReal.epsilon(1)
        e2 = e * e
        assert e2.coeffs[0] == 0.0
        assert e2.coeffs[1] == 0.0
        assert e2.coeffs[2] == 1.0

    def test_scalar_multiplication(self):
        a = DeltaReal.epsilon(1) * 5
        assert a.coeffs[1] == 5.0

    def test_division_reals(self):
        a = DeltaReal(6.0) / DeltaReal(2.0)
        assert abs(a.standard_part - 3.0) < 1e-10

    def test_division_by_real(self):
        a = DeltaReal.epsilon(1) / DeltaReal(2.0)
        assert a.coeffs[1] == 0.5

    def test_division_infinitesimal_by_infinitesimal(self):
        a = DeltaReal.epsilon(1) * 6
        b = DeltaReal.epsilon(1) * 2
        c = a / b
        assert abs(c.standard_part - 3.0) < 1e-10

    def test_division_by_zero_raises(self):
        with pytest.raises(ZeroDivisionError):
            DeltaReal(1.0) / DeltaReal.zero()

    def test_power(self):
        a = DeltaReal(2.0)
        assert a ** 3 == DeltaReal(8.0)

    def test_power_zero(self):
        a = DeltaReal(42.0)
        assert a ** 0 == DeltaReal.one()


class TestPredicates:
    def test_is_infinitesimal(self):
        assert DeltaReal.epsilon(1).is_infinitesimal()
        assert not DeltaReal(1.0).is_infinitesimal()
        assert not DeltaReal.zero().is_infinitesimal()

    def test_is_positive(self):
        assert DeltaReal(1.0).is_positive()
        assert DeltaReal.epsilon(1).is_positive()
        assert not DeltaReal(-1.0).is_positive()
        assert not DeltaReal.zero().is_positive()

    def test_leading_order(self):
        assert DeltaReal(1.0).leading_order() == 0
        assert DeltaReal.epsilon(1).leading_order() == 1
        assert DeltaReal.epsilon(2).leading_order() == 2
        assert DeltaReal.zero().leading_order() is None

    def test_float_conversion(self):
        assert float(DeltaReal(3.14)) == 3.14
        assert float(DeltaReal.epsilon(1)) == 0.0


class TestFieldAxioms:
    """Spot-check field axioms on representative elements."""

    @pytest.fixture
    def elements(self):
        return [
            DeltaReal(2.0),
            DeltaReal.epsilon(1) * 3,
            DeltaReal(1.0) + DeltaReal.epsilon(1),
            DeltaReal(-0.5) + DeltaReal.epsilon(2) * 7,
        ]

    def test_additive_identity(self, elements):
        z = DeltaReal.zero()
        for a in elements:
            assert a + z == a

    def test_additive_inverse(self, elements):
        z = DeltaReal.zero()
        for a in elements:
            assert a + (-a) == z

    def test_multiplicative_identity(self, elements):
        one = DeltaReal.one()
        for a in elements:
            assert a * one == a

    def test_commutativity_addition(self, elements):
        for a in elements:
            for b in elements:
                assert a + b == b + a

    def test_commutativity_multiplication(self, elements):
        for a in elements:
            for b in elements:
                assert a * b == b * a

    def test_distributivity(self, elements):
        for a in elements:
            for b in elements:
                for c in elements:
                    lhs = a * (b + c)
                    rhs = a * b + a * c
                    # Check approximate equality due to floating point
                    for i in range(len(lhs.coeffs)):
                        assert abs(lhs.coeffs[i] - rhs.coeffs[i]) < 1e-10
