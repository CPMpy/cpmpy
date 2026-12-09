import pytest
import cpmpy as cp


@pytest.mark.requires_solver("hermax")
def test_hermax_objective_value_with_auxiliary_vars(solver):
    # constraints and objective share auxiliary variables (CSE) that are not user variables:
    # the objective value must still be computed (from the user's expression)
    d = cp.intvar(0, 5, shape=3, name="d")
    s = cp.SolverLookup.get(solver)
    s += [d[0] * d[0] >= 4, d[1] * d[1] <= 9]
    s.minimize(cp.sum(d * d))
    assert s.solve()
    assert s.objective_value() == sum(v.value() ** 2 for v in d) == 4

@pytest.mark.requires_solver("hermax")
def test_hermax_nested_ifthenelsenum(solver):
    # XCSP3's IfThenElseNum nested inside a sum must be decomposed (needs GlobalFunction.decompose)
    from cpmpy.tools.xcsp3.globals import IfThenElseNum
    b = cp.boolvar(name="b")
    x, y = cp.intvar(1, 5, name="x"), cp.intvar(3, 7, name="y")
    s = cp.SolverLookup.get(solver)
    s += b == (x < y)
    s.minimize(cp.sum([IfThenElseNum(b, x, y), x]))
    assert s.solve()
    assert s.objective_value() == 2  # x=1 < y: b true, ite = x = 1, plus x = 1
