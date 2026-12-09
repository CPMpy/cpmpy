import pytest
import cpmpy as cp

hermax_available = cp.SolverLookup.lookup("hermax").supported()


@pytest.mark.skipif(not hermax_available, reason="hermax not available")
def test_hermax_objective_value_with_auxiliary_vars():
    # constraints and objective share auxiliary variables (CSE) that are not user variables:
    # the objective value must still be computed (from the user's expression)
    d = cp.intvar(0, 5, shape=3, name="d")
    s = cp.SolverLookup.get("hermax")
    s += [d[0] * d[0] >= 4, d[1] * d[1] <= 9]
    s.minimize(cp.sum(d * d))
    assert s.solve()
    assert s.objective_value() == sum(v.value() ** 2 for v in d) == 4
