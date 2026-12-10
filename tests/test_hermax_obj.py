import pytest
import cpmpy as cp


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
