import pytest

from cpmpy.solvers.solver_interface import ExitStatus
from cpmpy.solvers.utils import SolverLookup
import cpmpy as cp
from cpmpy.expressions.utils import is_any_list
from cpmpy.exceptions import NotSupportedError
from utils import skip_on_missing_pblib

@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_empty_constructor(solver):
    solver_class = SolverLookup.lookup(solver)
    solver = solver_class()

    assert hasattr(solver, "status")
    assert solver.status() is not None
    assert solver.objective_value() is None
    assert solver.status().exitstatus == ExitStatus.NOT_RUN
    assert solver.status().solver_name != "dummy"


@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_constructor(solver):
    solver_class = SolverLookup.lookup(solver)
    
    bvar = cp.boolvar(shape=3)
    x, y, z = bvar

    m = cp.Model([x & y])
    solver = solver_class(m)

    assert solver.status() is not None
    assert solver.status().exitstatus == ExitStatus.NOT_RUN
    assert solver.status().solver_name != "dummy"


@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_native_model(solver):
    solver_class = SolverLookup.lookup(solver)
    
    bvar = cp.boolvar(shape=3)
    x, y, z = bvar

    m = cp.Model([x & y])
    solver = solver_class(m)
    assert solver.native_model is not None


@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_add_var(solver):
    solver_class = SolverLookup.lookup(solver)
    solver = solver_class()

    bvar = cp.boolvar(shape=3)
    x, y, z = bvar

    solver += x

    assert len(solver.user_vars) == 1


@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_add_constraint(solver):

    solver_class = SolverLookup.lookup(solver)
    solver = solver_class()

    bvar = cp.boolvar(shape=3)
    x, y, z = bvar

    solver += [x & y]
    assert len(solver.user_vars) == 2

    # Skip pysdd as it doesn't support sum
    if solver == "pysdd":
        return

    solver += [sum(bvar) == 2]
    assert len(solver.user_vars) == 3


@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_solve(solver):
    solver_class = SolverLookup.lookup(solver)
    solver = solver_class()

    bvar = cp.boolvar(shape=3)
    x, y, z = bvar

    solver += x.implies(y & z)
    solver += y | z
    solver += ~ z

    assert solver.solve()
    assert solver.status().exitstatus == ExitStatus.FEASIBLE

    assert [x.value(), y.value(), z.value()] == [0, 1, 0]


@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_solve_infeasible(solver):
    solver_class = SolverLookup.lookup(solver)
    solver = solver_class()

    bvar = cp.boolvar(shape=3)
    x, y, z = bvar

    solver += x.implies(y & z)

    assert solver.solve()
    assert solver.status().exitstatus == ExitStatus.FEASIBLE

    solver += ~ z
    solver += x

    assert not solver.solve()
    assert solver.status().exitstatus == ExitStatus.UNSATISFIABLE
    assert x.value() is None
    assert y.value() is None
    assert z.value() is None
    
@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_solve_infeasible_ivs(solver):
    solver_class = SolverLookup.lookup(solver)
    solver = solver_class()

    a = cp.intvar(1, 3, shape=1, name='a')

    solver += ((a == 1) | (a == 3))
    solver.solve()
    
    assert solver.solve()
    assert solver.status().exitstatus == ExitStatus.FEASIBLE

    solver += (a == 2)
    
    assert not solver.solve()
    assert solver.status().exitstatus == ExitStatus.UNSATISFIABLE
    assert a.value() is None

@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_minimize(solver):
    """Test minimize functionality"""
    solver_name = solver
    solver_class = SolverLookup.lookup(solver_name)
    solver = solver_class() if solver_name != "z3" else solver_class(subsolver="opt")

    assert solver.objective_value() is None

    ivar = cp.intvar(1, 10)

    try:
        solver.minimize(ivar)
    except (NotImplementedError, NotSupportedError):
        return

    assert hasattr(solver, "objective_value_")
    assert solver.solve()
    assert solver.objective_value() == 1
    assert solver.status().exitstatus == ExitStatus.OPTIMAL

    if solver_name == "choco":
        # pychoco crashes on a second find_optimal_solution (empty Solution / get_int_val).
        # Upstream: https://github.com/chocoteam/pychoco/issues/47
        pytest.skip("pychoco crashes when re-solving an optimisation problem")

    solver += ivar > 20

    assert solver.solve() is False
    assert solver.objective_value() is None
    assert solver.status().exitstatus == ExitStatus.UNSATISFIABLE

@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_maximize(solver):
    """Test maximize functionality"""
    solver_class = SolverLookup.lookup(solver)
    if solver == "z3":
        return
    solver = solver_class() if solver != "z3" else solver_class(subsolver="opt")

    ivar = cp.intvar(1, 10)    

    try:
        solver.maximize(ivar)
    except (NotImplementedError, NotSupportedError):
        return

    assert solver.solve()
    assert solver.objective_value() == 10
    assert solver.status().exitstatus == ExitStatus.OPTIMAL

@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_unsat_objective_value(solver):
    """No solution: objective_value() is None"""
    solver_name = solver
    solver_class = SolverLookup.lookup(solver_name)
    s = solver_class() if solver_name != "z3" else solver_class(subsolver="opt")

    x = cp.intvar(0, 3, shape=2, name="x")
    try:
        s += [x[0] >= 2, x[0] <= 1]
        s.minimize(3 * x[0] + 2 * x[1])
        has_sol = s.solve()
    except (NotImplementedError, NotSupportedError):
        pytest.skip(f"{solver_name} does not support this optimisation model")

    assert not has_sol
    assert s.objective_value() is None

@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_objective_value_with_auxiliary_vars(solver):
    """
    Constraints and the objective share subexpressions. Flattening introduces
    auxiliary variables for those, and those auxiliaries are not user variables,
    so they get no value after solve. A solver that stores the flattened objective
    then cannot evaluate it.
    """
    solver_name = solver
    solver_class = SolverLookup.lookup(solver_name)
    s = solver_class() if solver_name != "z3" else solver_class(subsolver="opt")

    d = cp.intvar(0, 5, shape=3, name="d")
    try:
        s += [d[0] * d[0] >= 4, d[1] * d[1] <= 9]
        s.minimize(cp.sum(d * d))
        has_sol = s.solve()
    except (NotImplementedError, NotSupportedError):
        pytest.skip(f"{solver_name} does not support this optimisation model")

    assert has_sol
    assert s.objective_value() == sum(v.value() ** 2 for v in d) == 4

# solver_var() tests
@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_solver_var(solver):
    """Test basic solver_var functionality with different variable types"""
    solver_name = solver
    solver_class = SolverLookup.lookup(solver_name)
    solver = solver_class()
    
    # Test with boolean variable
    bool_var = cp.boolvar(name="test_bool")
    solver_bool = solver.solver_var(bool_var)
    
    # Should return something (not None)
    assert solver_bool is not None
    
    # Test if it is cashed correctly    
    # Should return the same object/reference
    assert solver_bool is solver.solver_var(bool_var) if not is_any_list(solver_bool) else solver_bool == solver.solver_var(bool_var), f"Solver {solver} did not cache bool variable properly"

    # Test with negative boolean view
    neg_bool_var = ~bool_var    
    
    
    try:
        solver_bool = solver.solver_var(bool_var)
        assert solver_bool is not None

        solver_neg_bool = solver.solver_var(neg_bool_var)
        assert solver_neg_bool is not None
    
    except (NotSupportedError, ValueError) as e: # TODO: fix consistency among solvers
        # Some solvers might not support NegBoolView in solver_var
        # That's potentially OK if they handle it elsewhere
        print(f"Solver {solver} raised exception for NegBoolView: {e}")

    # Test with integer variable

    # SAT solvers encode integers to Booleans via int2bool, not via solver_var
    if solver_name in ("pysat", "pindakaas", "rc2", "pysdd"):
        return

    # Test with integer variable
    int_var = cp.intvar(1, 10, name="test_int")
    solver_int = solver.solver_var(int_var)
    
    # Should return something (not None)
    assert solver_int is not None

    # Test if it is cashed correctly    
    assert solver_int is solver.solver_var(int_var) if not is_any_list(solver_int) else solver_int == solver.solver_var(int_var), f"Solver {solver} did not cache int variable properly"    


@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_solver_vars(solver):
    """Test solver_vars (plural) function with arrays"""
    solver_class = SolverLookup.lookup(solver)
    solver = solver_class()
    
    # Test with array of boolean variables
    bool_array = cp.boolvar(shape=3, name="bool_array")
    solver_bool_array = solver.solver_vars(bool_array)
    
    # Should return list of same length
    assert len(solver_bool_array) == 3
    assert all(var is not None for var in solver_bool_array)
    
    # Test with nested arrays
    nested_array = cp.boolvar(shape=(2, 2), name="nested_array")
    solver_nested = solver.solver_vars(nested_array)
    
    # Should preserve structure
    assert len(solver_nested) == 2
    assert len(solver_nested[0]) == 2
    assert len(solver_nested[1]) == 2


@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_time_limit(solver):
    """Test time limit functionality"""
    solver_class = SolverLookup.lookup(solver)
    solver = solver_class()
    
    # Skip pysdd as it doesn't support time limits
    if solver == "pysdd":
        return
    
    bvar = cp.boolvar(shape=3)
    x, y, z = bvar
    solver += [x | y | z]
    
    # Test with positive time limit
    assert solver.solve(time_limit=1.0)
    assert solver.status().exitstatus == ExitStatus.FEASIBLE
    
    # Test with negative time limit should raise ValueError
    try:
        solver.solve(time_limit=-1)
        assert False, f"Solver {solver} should raise ValueError for negative time limit"
    except ValueError:
        pass  # Expected behavior


@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_has_objective(solver):
    """Test has_objective() method"""
    solver_class = SolverLookup.lookup(solver)
    slv = solver_class() if solver != "z3" else solver_class(subsolver="opt")
    
    # Initially should have no objective
    assert not slv.has_objective()
    
    # Add an objective if supported
    try:
        ivar = cp.intvar(1, 10)
        slv.minimize(ivar)
        assert slv.has_objective()

        if solver != "rc2": # rc2 can set obj only once
            slv.maximize(ivar)
            assert slv.has_objective()
    except NotImplementedError:
        # Solver doesn't support objectives
        assert not slv.has_objective()
    except NotSupportedError:
        # Solver doesn't support objectives
        assert not slv.has_objective()

@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_runtime_tracking(solver):
    """Test that solver tracks runtime correctly"""
    solver_class = SolverLookup.lookup(solver)
    solver = solver_class()
    
    bvar = cp.boolvar(shape=2)
    x, y = bvar
    
    solver += [x | y]
    
    # Before solving, runtime should be None
    assert solver.status().runtime is None
    
    # After solving, runtime should be recorded
    solver.solve()
    status = solver.status()
    assert status.runtime is not None
    assert status.runtime >= 0  # Should be non-negative


@pytest.mark.usefixtures("solver")
@skip_on_missing_pblib(skip_on_exception_only=True)
def test_solveall_basic(solver):
    """Test solveAll functionality if supported"""
    
    # Create a problem with multiple solutions
    x,y = cp.boolvar(shape=2)    
    model = cp.Model(x | y)

    try:
        # Test solveAll with solution limit
        solution_count = 0
        def count_solution():
            nonlocal solution_count
            solution_count += 1
        
        if solver == "pysdd": # pysdd doesn't support solution_limit
            total = model.solveAll(solver=solver,display=count_solution)
        elif solver == "hexaly":  # set time limit, hexaly cannot prove UNSAT at last call
            total = model.solveAll(display=count_solution, solution_limit=10, time_limit=3)
        else:
            total = model.solveAll(display=count_solution, solution_limit=10)
        
        assert total == 3  # Should find all 3 solutions
        assert solution_count == 3

    except NotSupportedError:
        # Solver doesn't support solveAll with objectives or other limitations
        pass
