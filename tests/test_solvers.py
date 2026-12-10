import inspect
import importlib
import itertools
import random

import re
import tempfile
import pytest
import numpy as np
from shutil import which
import cpmpy as cp
from cpmpy.exceptions import MinizincNameException, NotSupportedError
from cpmpy.expressions.core import Comparison
from cpmpy.expressions.globalconstraints import GlobalConstraint
from cpmpy.expressions.utils import argvals, eval_comparison

from cpmpy.solvers.pysat import CPM_pysat
from cpmpy.solvers.pindakaas import CPM_pindakaas
from cpmpy.solvers.pumpkin import CPM_pumpkin
from cpmpy.solvers.solver_interface import ExitStatus
from cpmpy.solvers.z3 import CPM_z3
from cpmpy.solvers.minizinc import CPM_minizinc
from cpmpy.solvers.gurobi import CPM_gurobi
from cpmpy.solvers.exact import CPM_exact
from cpmpy.solvers.choco import CPM_choco
from cpmpy.solvers.cplex import CPM_cplex
from cpmpy.solvers.scip import CPM_scip
from cpmpy.solvers.highs import CPM_highs
from cpmpy import SolverLookup

from test_constraints import numexprs
from utils import skip_on_missing_pblib

pysat_available = CPM_pysat.supported()
pblib_available = importlib.util.find_spec("pypblib") is not None

def assert_same_solutions_as_ortools(constraints, variables):
    """Assert that `solveAll` over `variables` finds the same solutions with pindakaas and with OR-Tools."""
    sols = {}
    for solver in ("ortools", "pindakaas"):
        found = []
        cp.Model(constraints).solveAll(solver=solver, display=lambda: found.append(tuple(argvals(variables))))
        sols[solver] = sorted(found)
    assert sols["pindakaas"] == sols["ortools"], f"Different solutions for {constraints}"


class TestSolvers:

    
    @pytest.mark.skip(reason="upstream bug, waiting on release for https://github.com/google/or-tools/issues/4640")
    def test_implied_linear(self):
        x,y,z = cp.intvar(0, 2, shape=3,name="xyz")
        p = cp.boolvar(name="p")
        user_vars = (x, y, z, p)
        test_solve(cp.Model(cp.BoolVal(True)).solveAll(), None, user_vars)

    # should move this test elsewhere later
    def test_tsp(self):
        N = 6
        np.random.seed(0)
        b = np.random.randint(1,100, size=(N,N))
        distance_matrix= ((b + b.T)/2).astype(int)
        x = cp.intvar(0, 1, shape=distance_matrix.shape) 
        constraint  = []
        constraint  += [sum(x[i,:])==1 for i in range(N)]
        constraint  += [sum(x[:,i])==1 for i in range(N)]
        constraint += [sum(x[i,i] for i in range(N))==0]

        # sum over all elements in 2D matrix
        objective = (x*distance_matrix).sum()

        model = cp.Model(constraint, minimize=objective)
        assert model.solve()
        assert model.objective_value() == 214
        assert x.value().tolist() == \
        [[0, 0, 0, 0, 0, 1],
         [0, 0, 1, 0, 0, 0],
         [0, 1, 0, 0, 0, 0],
         [0, 0, 0, 0, 1, 0],
         [0, 0, 0, 1, 0, 0],
         [1, 0, 0, 0, 0, 0]]

    def test_ortools(self):
        b = cp.boolvar()
        x = cp.intvar(1,13, shape=3)

        # reifiability (automatic handling in case of !=)
        # TODO, side-effect that his work...
        #self.assertTrue( cp.Model(b.implies((x[0]*x[1]) == x[2])).solve() )
        #self.assertTrue( cp.Model(b.implies((x[0]*x[1]) != x[2])).solve() )
        #self.assertTrue( cp.Model(((x[0]*x[1]) == x[2]).implies(b)).solve() )
        #self.assertTrue( cp.Model(((x[0]*x[1]) != x[2]).implies(b)).solve() )
        #self.assertTrue( cp.Model(((x[0]*x[1]) == x[2]) == b).solve() )
        #self.assertTrue( cp.Model(((x[0]*x[1]) != x[2]) == b).solve() )
        
        # table
        t = cp.Table([x[0],x[1]], [[2,6],[7,3]])

        m = cp.Model(t, minimize=x[0])
        assert m.solve()
        assert  m.objective_value() == 2

        m = cp.Model(t, maximize=x[0])
        assert m.solve()
        assert  m.objective_value() == 7

        # modulo
        assert  cp.Model([ x[0] == x[1] % x[2] ]).solve()

    def test_ortools_inverse(self):
        from cpmpy.solvers.ortools import CPM_ortools

        fwd = cp.intvar(0, 9, shape=10)
        rev = cp.intvar(0, 9, shape=10)

        # Fixed value for `fwd`
        fixed_fwd = [9, 4, 7, 2, 1, 3, 8, 6, 0, 5]
        # Inverse of the above
        expected_inverse = [8, 4, 3, 5, 1, 9, 7, 2, 6, 0]

        model = cp.Model(cp.Inverse(fwd, rev), fwd == fixed_fwd)

        solver = CPM_ortools(model)
        assert solver.solve()
        assert list(rev.value()) == expected_inverse


    def test_ortools_direct_solver(self):
        """
        Test direct solver access.

        If any of these tests break, update docs/advanced_solver_features.md accordingly
        """
        from cpmpy.solvers.ortools import CPM_ortools
        from ortools.sat.python import cp_model as ort

        # standard use
        x = cp.intvar(0,3, shape=2)
        m = cp.Model([x[0] > x[1]])
        assert m.solve()
        assert x.value()[0] > x.value()[1]


        # direct use
        o = CPM_ortools()
        o += x[0] > x[1]
        assert o.solve()
        o.minimize(x[0])
        o.solve()
        assert x[0].value() == 1
        o.maximize(x[1])
        o.solve()
        assert x[1].value() == 2


        # TODO: these tests our outdated, there are more
        # direct ways of setting params/sol enum now
        # advanced solver params
        x = cp.intvar(0,3, shape=2)
        m = cp.Model([x[0] > x[1]])
        s = CPM_ortools(m)
        s.ort_solver.parameters.linearization_level = 2 # more linearisation heuristics
        s.ort_solver.parameters.num_search_workers = 8 # nr of concurrent threads
        assert s.solve()
        assert x.value()[0] > x.value()[1]


        # all solution counting
        class ORT_solcount(ort.CpSolverSolutionCallback):
            def __init__(self):
                super().__init__()
                self.solcount = 0

            def on_solution_callback(self):
                self.solcount += 1
        cb = ORT_solcount()

        x = cp.intvar(0,3, shape=2)
        m = cp.Model([x[0] > x[1]])
        s = CPM_ortools(m)
        s.ort_solver.parameters.enumerate_all_solutions=True
        cpm_status = s.solve(solution_callback=cb)
        assert x[0].value() > x[1].value()
        assert cb.solcount == 6


        # all solution counting with printing
        # (not actually testing the printing)
        class ORT_myprint(ort.CpSolverSolutionCallback):
            def __init__(self, varmap, x):
                super().__init__()
                self.solcount = 0
                self.varmap = varmap
                self.x = x

            def on_solution_callback(self):
                # populate values before printing
                for cpm_var in self.x:
                    cpm_var._value = self.Value(self.varmap[cpm_var.name])
        
                self.solcount += 1
                print("x:",self.x.value())
        cb = ORT_myprint(s._varmap, x)

        x = cp.intvar(0,3, shape=2)
        m = cp.Model([x[0] > x[1]])
        s = CPM_ortools(m)
        s.ort_solver.parameters.enumerate_all_solutions=True
        cpm_status = s.solve(solution_callback=cb)
        assert x[0].value() > x[1].value()
        assert cb.solcount == 6


        # intermediate solutions
        m_opt = cp.Model([x[0] > x[1]], maximize=sum(x))
        s = CPM_ortools(m_opt)
        cpm_status = s.solve(solution_callback=cb)
        assert s.objective_value() == 5

        assert x[0].value() > x[1].value()


        # manually enumerating solutions
        x = cp.intvar(0,3, shape=2)
        m = cp.Model([x[0] > x[1]])
        s = CPM_ortools(m)
        solcount = 0
        while(s.solve()):
            solcount += 1
            # add blocking clause, to CPMpy solver directly
            s += [ cp.any(x != x.value()) ]
        assert solcount == 6

        # native all solutions
        s = CPM_ortools(m)
        n = s.solveAll()
        assert n == 6

        n = s.solveAll(display=x)
        assert n == 6

        n = s.solveAll(cp_model_probing_level=0)
        assert n == 6

        # assumptions
        bv = cp.boolvar(shape=3)
        iv = cp.intvar(0,9, shape=3)
        # circular 'bigger then', UNSAT
        m = cp.Model([
            bv[0].implies(iv[0] > iv[1]),
            bv[1].implies(iv[1] > iv[2]),
            bv[2].implies(iv[2] > iv[0])
        ])
        s = CPM_ortools(m)
        assert not s.solve(assumptions=bv)
        assert len(s.get_core()) > 0

    # this test fails on OR-tools version <9.6
    def test_ortools_version(self):

        a,b,c,d = [cp.intvar(0,3, name=n) for n in "abcd"]
        p,q,r,s = [cp.intvar(0,3, name=n) for n in "pqrs"]

        bv1, bv2, bv3 = [cp.boolvar(name=f"bv{i}") for i in range(1,4)]

        model = cp.Model()

        model += b != 1
        model += b != 2

        model += c != 0
        model += c != 3

        model += d != 0

        model += p != 2
        model += p != 3

        model += q != 1

        model += r != 1

        model += s != 2

        model += cp.AllDifferent([a,b,c,d])
        model += cp.AllDifferent([p,q,r,s])

        model += bv1.implies(a == 0)
        model += bv2.implies(r == 0)
        model += bv3.implies(a == 2)
        model += (~bv1).implies(p == 0)

        model += bv2 | bv3

        assert model.solve(solver="ortools")# this is a bug in ortools version 9.5, upgrade to version >=9.6 using pip install --upgrade ortools

    @pytest.mark.skipif(not CPM_pysat.supported(),
                        reason="PySAT not installed")
    def test_pysat(self):

        # Construct the model.
        (mayo, ketchup, curry, andalouse, samurai) = cp.boolvar(5)

        Nora = mayo | ketchup
        Leander = ~samurai | mayo
        Benjamin = ~andalouse | ~curry | ~samurai
        Behrouz = ketchup | curry | andalouse
        Guy = ~ketchup | curry | andalouse
        Daan = ~ketchup | ~curry | andalouse
        Celine = ~samurai
        Anton = mayo | ~curry | ~andalouse
        Danny = ~mayo | ketchup | andalouse | samurai
        Luc = ~mayo | samurai

        allwishes = [Nora, Leander, Benjamin, Behrouz, Guy, Daan, Celine, Anton, Danny, Luc]

        model = cp.Model(allwishes)

        # any solver
        assert model.solve()
        
        # direct solver
        ps = CPM_pysat(model)
        assert ps.solve()
        assert [False, True, False, True, False] == [v.value() for v in [mayo, ketchup, curry, andalouse, samurai]]

        indmodel = cp.Model()
        inds = cp.boolvar(shape=len(model.constraints))
        for i,c in enumerate(model.constraints):
            indmodel += [c | ~inds[i]] # implication
        ps2 = CPM_pysat(indmodel)

        # check get core, simple
        assert not ps2.solve(assumptions=[mayo,~mayo])
        assert set(ps2.get_core()) == set([mayo,~mayo])

        # check get core, more realistic
        assert not ps2.solve(assumptions=[mayo]+[v for v in inds])
        assert set(ps2.get_core()) == set([mayo,inds[6],inds[9]])

    @pytest.mark.skipif(not CPM_pysat.supported(),
                        reason="PySAT not installed")
    def test_pysat_subsolver(self):
        pysat = CPM_pysat(subsolver="pysat:cadical195")
        x, y = cp.boolvar(shape=2)
        pysat += x | y
        pysat += ~x | ~y
        assert pysat.solve()

    @pytest.mark.skipif(not (pysat_available and pblib_available), reason="`pysat` is not installed" if not pysat_available else "`pypblib` not installed")
    @skip_on_missing_pblib()
    def test_pysat_card(self):
        b = cp.boolvar()
        x = cp.boolvar(shape=5)

        cons = [sum(x) > 3, sum(x) <= 2, sum(x) == 4, (sum(x) <= 1) & (sum(x) != 2),
                b.implies(sum(x) > 3), b == (sum(x) != 2), (sum(x) >= 3).implies(b)]
        for c in cons:
            assert cp.Model(c).solve("pysat")
            assert c.value()

    @pytest.mark.skipif(not CPM_pindakaas.supported(),
                        reason="pindakaas not installed")
    def test_pindakaas(self):
        # Construct the model.

        b = cp.boolvar()
        x = cp.boolvar(shape=5)
        y = cp.intvar(0, 2, shape=3)
        model = cp.Model([
            cp.any((x[0], x[1])),
            cp.any((~x[0], ~x[1])),
            2*x[0] + 3*x[1] + 5*x[2] <= 6,
            b.implies(2*x[0] + 3*x[1] + 5*x[2] <= 6),
            2*y[0] + 3*y[1] + 5*y[2] <= 6,
            (cp.Xor([x[0], x[1], x[2]])) >= (cp.BoolVal(True))
        ])

        # any solver
        assert model.solve()
        
        # direct solver
        ps = CPM_pindakaas(model)
        assert ps.solve()

    @pytest.mark.skipif(not CPM_pindakaas.supported(),
                        reason="pindakaas not installed")
    def test_pindakaas_integer_variables(self):
        """Integer variables are native Pindakaas integer variables; compare solutions with OR-Tools."""
        x, y, z = cp.intvar(-3, 4, shape=3, name=tuple("xyz"))
        b = cp.boolvar(name="b")
        c = cp.intvar(2, 2, name="c")  # single value domain
        constraints = [
            [x + 2 * y - z <= 3, x != y],
            [b == (x == 3), y >= z],
            [b.implies(x + y == 2), (~b).implies(x - z >= 1)],
            [cp.AllDifferent([x, y, z])],
            [x * y == z],
            [cp.Element([x, y, z], y + 3) >= c],
            [(x != y) | (y != z), x + y + z + c <= 4],
        ]
        for cons in constraints:
            assert_same_solutions_as_ortools(cons, cp.transformations.get_variables.get_variables(cons))

    @pytest.mark.skipif(not CPM_pindakaas.supported(),
                        reason="pindakaas not installed")
    def test_pindakaas_integer_values(self):
        """Values of (unconstrained, trivially constrained, large domain) integer variables, and after UNSAT"""
        x = cp.intvar(-5, 5, name="x")
        y = cp.intvar(0, 10 ** 6, name="y")
        z = cp.intvar(3, 7, name="z")
        s = CPM_pindakaas()
        s += [x >= -5, y >= 10 ** 5, z <= 7]  # `x` and `z` constraints are trivially true
        assert s.solve()
        assert -5 <= x.value() <= 5 and y.value() >= 10 ** 5 and 3 <= z.value() <= 7

        assert s.solver_var(y) is s.solver_var(y)  # cached

        # variables added after the first solve call
        w = cp.intvar(0, 3, name="w")
        s += (w + z == 9)
        assert s.solve() and w.value() + z.value() == 9

        # unsatisfiable under assumptions; values are cleared
        a = cp.boolvar(name="a")
        s += [a.implies(w >= 3), a.implies(z <= 5)]
        assert not s.solve(assumptions=[a])
        assert x.value() is None and w.value() is None
        assert s.solve()  # still satisfiable without the assumption

    @pytest.mark.skipif(not CPM_pindakaas.supported(),
                        reason="pindakaas not installed")
    def test_pindakaas_unsatisfiable_during_encoding(self):
        """A constraint found unsatisfiable during encoding, sets `unsatisfiable`"""
        x, y = cp.intvar(0, 3, shape=2, name=tuple("xy"))
        s = CPM_pindakaas()
        s += (x + y >= 10)
        assert s.unsatisfiable
        assert not s.solve()
        assert s.status().exitstatus == ExitStatus.UNSATISFIABLE

    @pytest.mark.skipif(not CPM_pindakaas.supported(),
                        reason="pindakaas not installed")
    def test_pindakaas_implied_integer_linear(self):
        """Implied linear constraints over integer variables (regression test for the TEMPORARY workaround of a Pindakaas 0.6.1 bug)"""
        y = cp.intvar(0, 2, name="y")
        z, b = cp.boolvar(shape=2, name=["z", "b"])
        cons = [b.implies(y == 0), (~b).implies(y - 3 * z <= -1), (~b).implies(y - z >= 0), ~b]
        for solver in ("ortools", "pindakaas"):
            assert cp.Model(cons).solve(solver=solver), solver
            assert y.value() >= 1 and z.value()

    @pytest.mark.skipif(not CPM_pindakaas.supported(),
                        reason="pindakaas not installed")
    @pytest.mark.parametrize("seed", range(30))
    def test_pindakaas_implied_integer_linear_multiple_conditions(self, seed):
        """Implied integer linears with several (negated) conditions, negative coefficients and all comparators, against brute force"""
        rng = random.Random(seed)
        x, y = cp.intvar(-3, 3, name="x"), cp.intvar(-2, 4, name="y")
        a, c = cp.boolvar(shape=2, name=["a", "c"])
        terms = [x, y, a, ~c]
        weights = [rng.choice([-3, -2, -1, 1, 2, 3]) for _ in terms]
        op, rhs = rng.choice(["<=", ">=", "=="]), rng.randint(-12, 12)
        conditions = rng.choice([[a, ~c], [a, c], [~a, ~c]])
        constraint = Comparison(op, cp.sum([w * t for w, t in zip(weights, terms)]), rhs)

        s = CPM_pindakaas()
        s.user_vars.update([x, y, a, c])
        s._post_constraint(constraint, conditions=conditions)  # (private) to post with several conditions at once
        found = []
        s.solveAll(display=lambda: found.append(tuple(argvals([x, y, a, c]))), call_from_model=True)

        expected = []
        for values in itertools.product(range(-3, 4), range(-2, 5), [False, True], [False, True]):
            for var, val in zip([x, y, a, c], values):
                var._value = val
            if not all(cond.value() for cond in conditions) or constraint.value():
                expected.append(tuple(int(v) for v in values))
        assert sorted(found) == sorted(expected)

    @pytest.mark.skipif(not CPM_pindakaas.supported(),
                        reason="pindakaas not installed")
    def test_pindakaas_implied_linear_large_domain(self):
        """Implied and reified linear constraints over variables with a large domain (built on a binary encoding) and a small domain"""
        x = cp.intvar(0, 5000, name="x")
        w = cp.intvar(-300, 300, name="w")
        y = cp.intvar(0, 2, name="y")
        b = cp.boolvar(name="b")
        window = [x >= 2500, x <= 2503, w >= 199, w <= 202]  # few solutions, to enumerate them
        for cons in [b.implies(x + 2 * y >= 2503), (~b).implies(x - y == 2500), b == (x + w >= 2701),
                     (~b).implies(w - y != 200), b.implies(2 * x - w <= 5000)]:
            assert_same_solutions_as_ortools([cons] + window, [x, w, y, b])

    @pytest.mark.skipif(not CPM_pindakaas.supported(),
                        reason="pindakaas not installed")
    def test_pindakaas_zero_coefficients(self):
        """Terms with coefficient 0 (also arising from products with a variable domain containing 0) are accepted"""
        x, y = cp.intvar(0, 1, name="x"), cp.intvar(-3, 2, name="y")
        b = cp.boolvar(name="b")
        for cons in [cp.sum([0 * x, y]) <= 1, cp.sum([0 * x, 0 * y]) >= 1, cp.sum([0 * x, 0 * y]) <= 1,
                     x * y < 1, b.implies(cp.sum([0 * x, y]) >= 0), b.implies(cp.sum([0 * b, 0 * y]) >= 1)]:
            assert_same_solutions_as_ortools(cons, [x, y, b])

    @pytest.mark.skipif(not CPM_pindakaas.supported(),
                        reason="pindakaas not installed")
    @pytest.mark.parametrize("seed", range(25))
    def test_pindakaas_random_integer_models(self, seed):
        """Fuzz test: small random models over Boolean and integer variables have the same solutions as with OR-Tools"""
        rng = random.Random(seed)
        xs = [cp.intvar(rng.randint(-3, 0), rng.randint(1, 3), name=f"x{i}") for i in range(3)]
        bs = cp.boolvar(shape=2, name=["b0", "b1"])
        allvars = xs + list(bs)

        def comparison():
            lhs = cp.sum([rng.choice([-2, -1, 1, 2, 3]) * v for v in rng.sample(allvars, rng.randint(1, 4))])
            return eval_comparison(rng.choice(["==", "!=", "<", "<=", ">", ">="]), lhs, rng.randint(-4, 4))

        cons = []
        for _ in range(3):
            kind = rng.choice(["plain", "reified", "implied", "or", "alldiff", "element"])
            if kind == "plain":
                cons.append(comparison())
            elif kind == "reified":
                cons.append(rng.choice(bs) == comparison())
            elif kind == "implied":
                cons.append(rng.choice([bs[0], ~bs[1]]).implies(comparison()))
            elif kind == "or":
                cons.append(comparison() | comparison())
            elif kind == "alldiff":
                cons.append(cp.AllDifferent(xs[:2]))
            else:
                cons.append(cp.Element(xs, bs[0] + bs[1]) >= rng.randint(-2, 2))

        assert_same_solutions_as_ortools(cons, allvars)

    @pytest.mark.skipif(not CPM_pindakaas.supported(),
                        reason="pindakaas not installed")
    def test_pindakaas_assumptions_with_integers(self):
        """Assumption literals and cores still work when integer variables are present"""
        x = cp.intvar(0, 5, name="x")
        a, b = cp.boolvar(shape=2, name=["a", "b"])
        s = CPM_pindakaas()
        s += [a.implies(x >= 4), b.implies(x <= 2)]
        assert s.solve(assumptions=[a]) and x.value() >= 4
        assert not s.solve(assumptions=[a, b])
        assert set(s.get_core()) == {a, b}

    @pytest.mark.skipif(not CPM_minizinc.supported(),
                        reason="MiniZinc not installed")
    def test_minizinc(self):
        # (from or-tools)
        b = cp.boolvar()
        x = cp.intvar(1,13, shape=3)

        # reifiability (automatic handling in case of !=)
        assert  cp.Model(b.implies((x[0]*x[1]) == x[2])).solve(solver="minizinc")
        assert  cp.Model(b.implies((x[0]*x[1]) != x[2])).solve(solver="minizinc")
        assert  cp.Model(((x[0]*x[1]) == x[2]).implies(b)).solve(solver="minizinc")
        assert  cp.Model(((x[0]*x[1]) != x[2]).implies(b)).solve(solver="minizinc")
        assert  cp.Model(((x[0]*x[1]) == x[2]) == b).solve(solver="minizinc")
        assert  cp.Model(((x[0]*x[1]) != x[2]) == b).solve(solver="minizinc")
        
        # table
        t = cp.Table([x[0],x[1]], [[2,6],[7,3]])

        m = cp.Model(t, minimize=x[0])
        assert m.solve(solver="minizinc")
        assert  m.objective_value() == 2

        m = cp.Model(t, maximize=x[0])
        assert m.solve(solver="minizinc")
        assert  m.objective_value() == 7

        # modulo
        assert  cp.Model([ x[0] == x[1] % x[2] ]).solve(solver="minizinc")

        # nested arguments of div, mod and pow
        y = cp.intvar(0, 5, shape=2)
        assert  cp.Model([ y[0] // (y[1] + 1) == 2, y == [5, 1] ]).solve(solver="minizinc")
        assert  cp.Model([ (y[0] + 1) % (y[1] + 1) == 0, y == [5, 1] ]).solve(solver="minizinc")
        assert  cp.Model([ (y[0] + 1) ** 2 == 36, y == [5, 1] ]).solve(solver="minizinc")


    @pytest.mark.skipif(not CPM_minizinc.supported(),
                        reason="MiniZinc not installed")
    def test_minizinc_names(self):
        a = cp.boolvar(name='5var')#has to start with alphabetic character
        b = cp.boolvar(name='va+r')#no special characters
        c = cp.boolvar(name='solve')#no keywords
        with pytest.raises(MinizincNameException):
            cp.Model(a == 0).solve(solver="minizinc")
        with pytest.raises(MinizincNameException):
            cp.Model(b == 0).solve(solver="minizinc")
        with pytest.raises(MinizincNameException):
            cp.Model(c == 0).solve(solver="minizinc")

    @pytest.mark.skipif(not CPM_minizinc.supported(),
                        reason="MiniZinc not installed")
    def test_minizinc_inverse(self):
        from cpmpy.solvers.minizinc import CPM_minizinc

        fwd = cp.intvar(0, 9, shape=10)
        rev = cp.intvar(0, 9, shape=10)

        # Fixed value for `fwd`
        fixed_fwd = [9, 4, 7, 2, 1, 3, 8, 6, 0, 5]
        # Inverse of the above
        expected_inverse = [8, 4, 3, 5, 1, 9, 7, 2, 6, 0]

        model = cp.Model(cp.Inverse(fwd, rev), fwd == fixed_fwd)

        solver = CPM_minizinc(model)
        assert solver.solve()
        assert list(rev.value()) == expected_inverse

    @pytest.mark.skipif(not CPM_minizinc.supported(),
                        reason="MiniZinc not installed")
    def test_minizinc_gcc(self):
        from cpmpy.solvers.minizinc import CPM_minizinc

        iv = cp.intvar(-8, 8, shape=5)
        occ = cp.intvar(0, len(iv), shape=3)
        val = [1, 4, 5]
        model = cp.Model([cp.GlobalCardinalityCount(iv, val, occ)])
        solver = CPM_minizinc(model)
        assert solver.solve()
        assert cp.GlobalCardinalityCount(iv, val, occ).value()
        assert all(cp.Count(iv, val[i]).value() == occ[i].value() for i in range(len(val)))
        occ = [2, 3, 0]
        model = cp.Model([cp.GlobalCardinalityCount(iv, val, occ), cp.AllDifferent(val)])
        solver = CPM_minizinc(model)
        assert solver.solve()
        assert cp.GlobalCardinalityCount(iv, val, occ).value()
        assert all(cp.Count(iv, val[i]).value() == occ[i] for i in range(len(val)))
        assert cp.GlobalCardinalityCount([iv[0],iv[2],iv[1],iv[4],iv[3]], val, occ).value()

    @pytest.mark.skipif(not CPM_z3.supported(),
                        reason="Z3 not installed")
    def test_z3(self):
        bv = cp.boolvar(shape=3)
        iv = cp.intvar(0, 9, shape=3)
        # circular 'bigger then', UNSAT
        m = cp.Model([
            bv[0].implies(iv[0] > iv[1]),
            bv[1].implies(iv[1] > iv[2]),
            bv[2].implies(iv[2] > iv[0])
        ])
        s = cp.SolverLookup.get("z3", m)
        assert not s.solve(assumptions=bv)
        assert len(s.get_core()) > 0

        m = cp.Model(~(iv[0] != iv[1]))
        s = cp.SolverLookup.get("z3", m)
        assert s.solve()

        m = cp.Model((iv[0] == 0) & ((iv[0] != iv[1]) == 0))
        s = cp.SolverLookup.get("z3", m)
        assert s.solve()

        m = cp.Model([~bv, ~((iv[0] + abs(iv[1])) == sum(iv))])
        s = cp.SolverLookup.get("z3", m)
        assert s.solve()

        x = cp.intvar(0, 1)
        m = cp.Model((x > 0) & (x != 1))
        s = cp.SolverLookup.get("z3", m)
        assert not s.solve()

    @pytest.mark.requires_solver("z3")
    @pytest.mark.skip(reason="test is extremely slow on z3 v5.0.0")
    def test_z3_optimize_inconsistent_model_values(self, solver):
        # Minimal Golomb-ruler-style problem: Z3 proves objective 20 but returns x9=500.
        # issue tracked in: https://github.com/CPMpy/cpmpy/issues/1036
        # resolved in z3 version 5.0.0
        n = 10
        U = 500
        x = cp.intvar(0, U, shape=n)
        ds = [x[j] - x[i] for i in range(n) for j in range(i + 1, n)]
        m = cp.Model([
            x[0] == 0,
            cp.IncreasingStrict(x),
            cp.AllDifferent(ds),
        ])
        m.minimize(x[n - 1])

        s = cp.SolverLookup.get("z3:opt", m)
        assert s.solve()
        assert s.status().exitstatus == ExitStatus.OPTIMAL
        obj_bound = s.z3_solver.lower(s.obj_handle)
        assert s.z3_solver.lower(s.obj_handle) == s.z3_solver.upper(s.obj_handle)
        assert x[n - 1].value() == obj_bound

    def test_pow(self):
        iv1 = cp.intvar(2,9)
        for i in [0,1,2]:
            assert  cp.Model( iv1**i >= 0 ).solve()


    def test_only_objective(self):
        # from test_sum_unary and #95
        v = cp.intvar(1,9)
        model = cp.Model(minimize=sum([v]))
        assert model.solve()
        assert v.value() == 1


    @pytest.mark.skipif(not CPM_exact.supported(),
                        reason="Exact not installed")
    def test_exact(self):
        bv = cp.boolvar(shape=3)
        iv = cp.intvar(0, 9, shape=3)
        # circular 'bigger then', UNSAT
        m = cp.Model([
            bv[0].implies(iv[0] > iv[1]),
            bv[1].implies(iv[1] > iv[2]),
            bv[2].implies(iv[2] > iv[0])
        ])
        s = cp.SolverLookup.get("exact", m)
        assert not s.solve(assumptions=bv)
        assert {x for x in s.get_core()}=={x for x in bv}

        m = cp.Model(~(iv[0] != iv[1]))
        s = cp.SolverLookup.get("exact", m)
        assert s.solve()

        m = cp.Model((iv[0] == 0) & ((iv[0] != iv[1]) == 0))
        s = cp.SolverLookup.get("exact", m)
        assert s.solve()

        m = cp.Model([~bv, ~((iv[0] + abs(iv[1])) == sum(iv))])
        s = cp.SolverLookup.get("exact", m)
        assert s.solve()


        def _trixor_callback():
            assert (bv[0]+bv[1]+bv[2]).value() >= 1

        m = cp.Model([bv[0] | bv[1] | bv[2]])
        s = cp.SolverLookup.get("exact", m)
        assert s.solveAll(display=_trixor_callback) ==7

    @pytest.mark.skipif(not CPM_exact.supported(), 
                        reason="Exact not installed")
    def test_parameters_to_exact(self):
    
        # php with 5 pigeons, 4 holes
        p,h = 40,39
        x = cp.boolvar(shape=(p,h))
        m = cp.Model(x.sum(axis=1) >= 1, x.sum(axis=0) <= 1)

        # this should raise a warning
        with pytest.warns(UserWarning):
            assert not m.solve(solver="exact", verbosity=10)
        
        # can we indeed set a parameter? Try with prooflogging
        proof_file = tempfile.NamedTemporaryFile(delete=False).name
        
        # taken from https://gitlab.com/nonfiction-software/exact/-/blob/main/python_examples/proof_logging.py
        options = {"proof-log": proof_file, "proof-assumptions":"0"}
        exact = cp.SolverLookup.get("exact",m, **options)
        assert not exact.solve()

        with open(proof_file+".proof", "r") as f:
            assert f.readline()[:-1] == "pseudo-Boolean proof version 1.1"# check header of proof-file

    @staticmethod
    def _hard_random_3sat(n=250, ratio=4.5):
        # random 3-SAT near the phase transition, not decided by Exact within several seconds
        rng = np.random.default_rng(0)
        x = cp.boolvar(shape=n)
        return [cp.any([x[v] if rng.random() < .5 else ~x[v] for v in rng.choice(n, 3, replace=False)])
                for _ in range(int(n * ratio))]

    @pytest.mark.requires_solver("exact")
    def test_exact_timeout_no_stale_solution(self, solver):
        # Exact's hasSolution() remains True after an earlier solve,
        # a timeout without new solution should not report the old one
        o = cp.intvar(0, 10, name="o")
        s = cp.SolverLookup.get(solver)
        s.minimize(o)
        assert s.solve()
        assert s.status().exitstatus == ExitStatus.OPTIMAL

        s += self._hard_random_3sat()
        assert not s.solve(time_limit=1)
        assert s.status().exitstatus == ExitStatus.UNKNOWN
        assert o.value() is None
        assert s.objective_value() is None

    @pytest.mark.requires_solver("exact")
    def test_exact_timeout_objective_value(self, solver):
        # Exact's toOptimum() returns 0 as objective value on timeout
        b = cp.boolvar(name="b")
        o = cp.intvar(1, 10, name="o")
        cons = [b.implies(c) for c in self._hard_random_3sat()]  # b=1 not decided within time limit
        s = cp.SolverLookup.get(solver, cp.Model(cons, maximize=b + o))
        assert s.solve(time_limit=1)
        assert s.status().exitstatus == ExitStatus.FEASIBLE
        assert s.objective_value() == (b + o).value()
        assert s.objective_value() >= 1

    @pytest.mark.skipif(not CPM_choco.supported(),
                        reason="pychoco not installed")
    def test_choco(self):
        bv = cp.boolvar(shape=3)
        iv = cp.intvar(0, 9, shape=3)
        # circular 'bigger then', UNSAT
        m = cp.Model([
            bv[0].implies(iv[0] > iv[1]),
            bv[1].implies(iv[1] > iv[2]),
            bv[2].implies(iv[2] > iv[0])
        ])
        m += sum(bv) == len(bv)
        s = cp.SolverLookup.get("choco", m)

        assert not s.solve()

        m = cp.Model(~(iv[0] != iv[1]))
        s = cp.SolverLookup.get("choco", m)
        assert s.solve()

        m = cp.Model((iv[0] == 0) & ((iv[0] != iv[1]) == 0))
        s = cp.SolverLookup.get("choco", m)
        assert s.solve()

        m = cp.Model([~bv, ~((iv[0] + abs(iv[1])) == sum(iv))])
        s = cp.SolverLookup.get("choco", m)
        assert s.solve()

    @pytest.mark.skipif(not CPM_choco.supported(),
                        reason="pychoco not installed")
    def test_choco_element(self):

        # test 1-D
        iv = cp.intvar(-8, 8, 3)
        idx = cp.intvar(-8, 8)
        # test directly the constraint
        constraints = [cp.Element(iv, idx) == 8]
        model = cp.Model(constraints)
        s = cp.SolverLookup.get("choco", model)
        assert s.solve()
        assert iv.value()[idx.value()] == 8
        assert cp.Element(iv, idx).value() == 8
        # test through __get_item__
        constraints = [iv[idx] == 8]
        model = cp.Model(constraints)
        s = cp.SolverLookup.get("choco", model)
        assert s.solve()
        assert iv.value()[idx.value()] == 8
        assert cp.Element(iv, idx).value() == 8
        # test 2-D
        iv = cp.intvar(-8, 8, shape=(3, 3))
        idx = cp.intvar(0, 3)
        idx2 = cp.intvar(0, 3)
        constraints = [iv[idx, idx2] == 8]
        model = cp.Model(constraints)
        s = cp.SolverLookup.get("choco", model)
        assert s.solve()
        assert iv.value()[idx.value(), idx2.value()] == 8

    @pytest.mark.skipif(not CPM_choco.supported(),
                        reason="pychoco not installed")
    def test_choco_gcc_alldiff(self):

        iv = cp.intvar(-8, 8, shape=5)
        occ = cp.intvar(0, len(iv), shape=3)
        val = [1, 4, 5]
        model = cp.Model([cp.GlobalCardinalityCount(iv, val, occ)])
        solver = cp.SolverLookup.get("choco", model)
        assert solver.solve()
        assert cp.GlobalCardinalityCount(iv, val, occ).value()
        assert all(cp.Count(iv, val[i]).value() == occ[i].value() for i in range(len(val)))
        occ = [2, 3, 0]
        model = cp.Model([cp.GlobalCardinalityCount(iv, val, occ), cp.AllDifferent(val)])
        solver = cp.SolverLookup.get("choco", model)
        assert solver.solve()
        assert cp.GlobalCardinalityCount(iv, val, occ).value()
        assert all(cp.Count(iv, val[i]).value() == occ[i] for i in range(len(val)))
        assert cp.GlobalCardinalityCount([iv[0],iv[2],iv[1],iv[4],iv[3]], val, occ).value()

    @pytest.mark.skipif(not CPM_choco.supported(),
                        reason="pychoco not installed")
    def test_choco_inverse(self):
        from cpmpy.solvers.ortools import CPM_ortools

        fwd = cp.intvar(0, 9, shape=10)
        rev = cp.intvar(0, 9, shape=10)

        # Fixed value for `fwd`
        fixed_fwd = [9, 4, 7, 2, 1, 3, 8, 6, 0, 5]
        # Inverse of the above
        expected_inverse = [8, 4, 3, 5, 1, 9, 7, 2, 6, 0]

        model = cp.Model(cp.Inverse(fwd, rev), fwd == fixed_fwd)

        solver = cp.SolverLookup.get("choco", model)
        assert solver.solve()
        assert list(rev.value()) == expected_inverse

    @pytest.mark.skipif(not CPM_choco.supported(),
                        reason="pychoco not installed")
    def test_choco_objective(self):
        iv = cp.intvar(0,10, shape=2)
        m = cp.Model(iv >= 1, iv <= 5, maximize=sum(iv))
        s = cp.SolverLookup.get("choco", m)
        assert  s.solve()
        assert  s.objective_value() == 10

        m = cp.Model(iv >= 1, iv <= 5, minimize=sum(iv))
        s = cp.SolverLookup.get("choco", m)
        assert  s.solve()
        assert s.objective_value() == 2

    @pytest.mark.skipif(not CPM_gurobi.supported(),
                        reason="Gurobi not installed")
    def test_gurobi_element(self):
        # test 1-D
        iv = cp.intvar(-8, 8, 3)
        idx = cp.intvar(-8, 8)
        # test directly the constraint
        constraints = [cp.Element(iv,idx) == 8]
        model = cp.Model(constraints)
        s = cp.SolverLookup.get("gurobi", model)
        assert s.solve()
        assert iv.value()[idx.value()] == 8
        assert cp.Element(iv,idx).value() == 8
        # test through __get_item__
        constraints = [iv[idx] == 8]
        model = cp.Model(constraints)
        s = cp.SolverLookup.get("gurobi", model)
        assert s.solve()
        assert iv.value()[idx.value()] == 8
        assert cp.Element(iv, idx).value() == 8
        # test 2-D
        iv = cp.intvar(-8, 8, shape=(3, 3))
        idx = cp.intvar(0, 3)
        idx2 = cp.intvar(0, 3)
        constraints = [iv[idx,idx2] == 8]
        model = cp.Model(constraints)
        s = cp.SolverLookup.get("gurobi", model)
        assert s.solve()
        assert iv.value()[idx.value(), idx2.value()] == 8

    @pytest.mark.skipif(not CPM_cplex.supported(),
                        reason="cplex not installed")
    def test_cplex(self):
        bv = cp.boolvar(shape=3)
        iv = cp.intvar(0, 10, shape=3)
        # circular 'bigger then', UNSAT
        m = cp.Model([
            bv[0].implies(iv[0] > iv[1]),
            bv[1].implies(iv[1] > iv[2]),
            bv[2].implies(iv[2] > iv[0])
        ])
        m += sum(bv) == len(bv)
        s = cp.SolverLookup.get("cplex", m)
        assert not s.solve()

        m = cp.Model(~(iv[0] != iv[1]))
        s = cp.SolverLookup.get("cplex", m)
        assert s.solve()

        m = cp.Model((iv[0] == 0) & ((iv[0] != iv[1]) == 0))
        s = cp.SolverLookup.get("cplex", m)
        assert s.solve()

        m = cp.Model([~bv, ~((iv[0] + abs(iv[1])) == sum(iv))])
        s = cp.SolverLookup.get("cplex", m)
        assert s.solve()

        x, y = cp.intvar(0, 10, shape=2)
        m = cp.Model(x * y == 1)
        s = cp.SolverLookup.get("cplex", m)
        assert s.solve()
        assert x.value() * y.value() == 1


    @pytest.mark.skipif(not CPM_cplex.supported(),
                        reason="cplex not installed")
    def test_cplex_solve_all(self):
        iv = cp.intvar(0,5, shape=3)
        m = cp.Model(cp.AllDifferent(iv))
        s = cp.SolverLookup.get("cplex", m)
        sol_count = s.solveAll(solution_limit=10)
        assert sol_count == 10
        assert s.status().exitstatus == ExitStatus.FEASIBLE

    @pytest.mark.skipif(not CPM_cplex.supported(),
                        reason="cplex not installed")
    def test_cplex_objective(self):
        iv = cp.intvar(0,10, shape=2)
        m = cp.Model(iv >= 1, iv <= 5, maximize=sum(iv))
        s = cp.SolverLookup.get("cplex", m)
        assert  s.solve()
        assert  s.objective_value() == 10

        m = cp.Model(iv >= 1, iv <= 5, minimize=sum(iv))
        s = cp.SolverLookup.get("cplex", m)
        assert  s.solve()
        assert s.objective_value() == 2

    @pytest.mark.skipif(not CPM_minizinc.supported(),
                        reason="Minizinc not installed")
    def test_count_mzn(self):
        # bug #461
        from cpmpy.expressions.core import Operator

        iv = cp.intvar(0,10, shape=3)
        x = cp.intvar(0,1)
        y = cp.intvar(0,1)
        wsum = Operator("wsum", [[1,2,3],[x,y,cp.Count(iv,3)]])

        m = cp.Model([x + y == 2, wsum == 9])
        assert m.solve(solver="minizinc")

    @pytest.mark.requires_solver("pumpkin")
    def test_pumpkin_indomain_expression(self, solver):
        # InDomain on a non-variable expression (e.g. a sum) must be flattened 
        # into an auxiliary variable before handing it to Pumpkin's native Table encoding
        x = cp.intvar(0, 5, shape=3)
        m = cp.Model(cp.InDomain(cp.sum(x), [2, 4]))
        s = cp.SolverLookup.get(solver, m)
        assert s.solve()
        assert sum(xi.value() for xi in x) in (2, 4)
        

@pytest.mark.usefixtures("solver")
class TestSupportedSolvers:
    _floatsum_supported_solvers = frozenset({"ortools", "gurobi", "cplex", "scip", "z3", "hexaly", "minizinc", "highs"})

    def test_installed_solvers(self, solver):
        # basic model
        v = cp.boolvar(3)
        x, y, z = v

        model = cp.Model(
                    x.implies(y & z),
                    y | z,
                    ~ z
                )

        model.solve(solver=solver)
        assert [int(a) for a in v.value()] == [0, 1, 0]

        s = cp.SolverLookup.get(solver)
        s.solve()
        assert [int(a) for a in v.value()] == [0, 1, 0]

    def test_time_limit(self, solver):
        if solver == "pysdd": # pysdd does not support time limit
            pytest.skip("time limit not supported")
        
        x = cp.boolvar(shape=3)
        m = cp.Model(x[0] | x[1] | x[2])
        assert m.solve(solver=solver, time_limit=1)

        try:
            cp.SolverLookup.get(solver, m).solve(time_limit=-1)
            assert False
        except ValueError:
            pass

    def test_installed_solvers_solve_all(self, solver):
        # basic model
        v = cp.boolvar(3)
        x, y, z = v

        model = cp.Model(
                    x.implies(y & z),
                    y | z
                )

        time_limit, solution_limit = None, None
        if solver in ("gurobi", "cplex"):
            solution_limit = 5
        if solver == "hexaly":
            time_limit =2

        assert model.solveAll(solver=solver, time_limit=time_limit, solution_limit=solution_limit) == 4

    def test_objective(self, solver):
        iv = cp.intvar(0, 10, shape=2)
        m = cp.Model(iv >= 1, iv <= 5)

        try:
            m.maximize(sum(iv))
            assert m.solve(solver=solver)
            assert m.objective_value() == 10
        except NotSupportedError:
            return None
        
        if solver == "rc2":
            pytest.skip("does not support re-optimisation")

        # if the above works, so should everything below
        m.minimize(sum(iv))
        assert m.solve(solver=solver)
        assert m.objective_value() == 2

        # something slightly more exotic
        m.maximize(cp.min(iv))
        assert m.solve(solver=solver)
        assert m.objective_value() == 5

    def test_floatsum_objective(self, solver):
        if solver not in self._floatsum_supported_solvers:
            pytest.skip(f"{solver} does not support FloatSum objective")
        if solver == "z3":
            solver = "z3:opt"
        s = cp.SolverLookup.get(solver)

        x, y, z = cp.boolvar(shape=3, name=tuple("xyz"))
        fs = cp.FloatSum([0.3, 0.5, 0.6], [x, y, z], const=1)
        s.maximize(fs)
        assert s.solve()
        assert fs.value() == pytest.approx(2.4, abs=1e-05)
        assert len(s.user_vars) == 3
        assert s.objective_value() is None # should be None, read from FloatSum.value()

    def test_floatsum_negboolview(self, solver):
        if solver not in self._floatsum_supported_solvers:
            pytest.skip(f"{solver} does not support FloatSum objective")
        if solver == "z3":
            solver = "z3:opt"
        s = cp.SolverLookup.get(solver)

        x, y, z = cp.boolvar(shape=3, name=tuple("xyz"))
        fs = cp.FloatSum([0.3, 0.5, 0.6], [~x, y, ~z], const=1)
        s.maximize(fs)
        assert s.solve()
        assert (x.value(), y.value(), z.value()) == (False, True, False)
        assert fs.value() == pytest.approx(2.4, abs=1e-05)
        assert len(s.user_vars) == 3

    def test_value_cleared(self, solver):
        x, y, z = cp.boolvar(shape=3)
        sat_model = cp.Model(cp.any([x,y,z]))
        unsat_model = cp.Model([x | y | z, ~x, ~y,~z])

        assert sat_model.solve(solver=solver)
        for v in (x,y,z):
            assert v.value() is not None
        assert not unsat_model.solve(solver=solver)
        for v in (x,y,z):
            assert v.value() is None

    def test_incremental_objective(self, solver):
        x = cp.intvar(0,10,shape=3)

        if solver == "choco":
            """
            Choco does not support first optimizing and then adding a constraint.
            During optimization, additional constraints get added to the solver,
            which removes feasible solutions.
            No straightforward way to resolve this for now.
            """
            return
        if solver == "gcs":
            return
        s = cp.SolverLookup.get(solver)
        try:
            s.minimize(cp.sum(x))
        except (NotSupportedError, NotImplementedError): # solver does not support optimization
            return

        assert s.solve()
        assert s.objective_value() == 0
        if solver == "rc2":
            return # RC2 only supports setting obj once
        s += x[0] == 5
        s.solve()
        assert s.objective_value() == 5
        s.maximize(cp.sum(x))
        assert s.solve()
        assert s.objective_value() == 25

    def test_incremental(self, solver):
        x, y, z = cp.boolvar(shape=3, name="x")
        s = cp.SolverLookup.get(solver)
        s += [x]
        s += [y | z]
        assert s.solve()
        assert x.value(), (y | z).value()
        s += ~y | ~z
        assert s.solve()
        assert x.value()
        assert y.value() + z.value() == 1


    def test_incremental_assumptions(self, solver):
        x, y, z = cp.boolvar(shape=3, name=["x","y","z"])
        s = cp.SolverLookup.get(solver)
        if "assumptions" not in inspect.signature((s.solve)).parameters:
            return # solver does not support solving under assumptions
        
        if solver == "pysdd":
            return # not implemented in pysdd
        
        s += x | y
        assert s.solve(assumptions=[x])
        assert x.value()
        assert (s.solve(assumptions=[~x]))
        assert not (x.value())
        assert (y.value())

        s += ~x | z
        assert s.solve(assumptions=[x,~y])
        assert z.value()

        s += y | ~z
        assert not s.solve(assumptions=[~x, ~y])

        core = s.get_core()
        assert len(core) > 0
        assert ~y in core
        assert cp.Model([x | y, ~x | z, y | ~z] + core).solve() is False # ensure it is indeed unsat

        assert s.solve(assumptions=[])

        # better for user experience: allow to use set of assumptions too
        assert s.solve(assumptions={x,y})

    def test_vars_not_removed(self, solver):
        bvs = cp.boolvar(shape=3)
        m = cp.Model([cp.any(bvs) <= 2])

        # reset value for vars
        bvs.clear()
        assert m.solve(solver=solver)
        for v in bvs:
            assert v.value() is not None
        #test solve_all
        sols = set()
        time_limit, solution_limit = None, None
        if solver in ("gurobi", "cplex"):
            solution_limit = 10
        if solver == "hexaly":
            time_limit = 2
        # test number of solutions is valid
        assert m.solveAll(solver=solver, time_limit=time_limit, solution_limit=solution_limit,
                          display=lambda: sols.add(tuple([x.value() for x in bvs]))) == 8
        #test number of solutions is valid, no display
        assert m.solveAll(solver=solver, solution_limit=solution_limit, time_limit=time_limit) == 8
        #test unique sols, should be same number
        assert len(sols) == 8

    def test_solution_callback(self, solver, capsys):
        
        n = 10
        kwargs = dict(time_limit=3)
        solver_obj = cp.SolverLookup.get(solver)
        if "display" not in inspect.signature(solver_obj.solve).parameters:
            pytest.skip(f"{solver} does not support solution callbacking")
        if solver in ("z3", "hexaly"):
            kwargs['time_limit'] = 10 # z3 is too slow otherwise, cannot find more than one solution in time limit


        model, (vars,) = _get_golomb_model(n)

        # model, vars = _get_tsp_model(n)
        obj = model.objective_

        # collect solutions using callback
        collector = list()
        res = model.solve(solver=solver, display=lambda :  collector.append(argvals(vars)), **kwargs)
        if model.status().exitstatus != ExitStatus.UNKNOWN:
            assert res is True
            assert len(collector) > 1
        
        # print solutions using default display
        solution_line_pattern = r"\[\d+(?:,? \d+)*\]"

        res = model.solve(solver=solver, display=vars, **kwargs)
        if model.status().exitstatus != ExitStatus.UNKNOWN:
            assert res is True
            captured = capsys.readouterr().out
            assert len(captured) > 0
            assert re.match(solution_line_pattern, captured.splitlines()[-1])


        # print some more information using callback
        from time import time
        t0 = time()
        def display():
            print("Time elapsed:", time() - t0, "Obj:", obj.value(),  "Sol:", argvals(vars))

        display_line_pattern = r"Time elapsed: \d+\.\d+ Obj: \d+ Sol: \[\d+(?:,? \d+)*\]"

        res = model.solve(solver=solver, display=display, **kwargs)
        if model.status().exitstatus != ExitStatus.UNKNOWN:
            assert res is True
            captured = capsys.readouterr().out
            assert len(captured) > 0
            assert re.match(display_line_pattern, captured.splitlines()[-1])


    # minizinc: ignore inconsistency warning when deliberately testing unsatisfiable model
    @pytest.mark.filterwarnings("ignore:model inconsistency detected")
    def test_false(self, solver):
        assert not cp.Model([cp.boolvar(), False]).solve(solver=solver)

    def test_partial_div_mod(self, solver):
        if solver in ("pysdd", "rc2"):  # pysdd: div/mod; rc2: no decision problems (solveAll)
            pytest.skip("solver does not support this test context")
        if solver == 'cplex':
            pytest.skip("skip for cplex, cplex supports solveall only for MILPs, and this is not linear.")

        kwargs = dict()
        if solver == "hexaly":
            kwargs["time_limit"] = 2
        else:
            kwargs["solution_limit"] = 15
            
        x,y,d,r = cp.intvar(-5, 5, shape=4,name=['x','y','d','r'])
        vars = [x,y,d,r]
        m = cp.Model()
        # modulo toplevel
        m += x // y == d
        m += x % y == r
        sols = set()
        m.solveAll(solver=solver, **kwargs, display=lambda: sols.add(tuple(argvals(vars))))
        for sol in sols:
            xv, yv, dv, rv = sol
            assert dv * yv + rv == xv
            assert (cp.Division(xv, yv)).value() == dv
            assert (cp.Modulo(xv, yv)).value() == rv


    def test_div_towards_zero(self, solver):
        
        x,y,z = cp.intvar(-10,10, shape=3)
        cons = x // y == z
        m = cp.Model(cons, x == -10, y == 3, z == -3)
        assert m.solve(solver=solver)
        
        m = cp.Model(cons, x == 10, y == -3, z == -3)
        assert m.solve(solver=solver)

        m = cp.Model(cons, x == -10, y == -3, z == 3)
        assert m.solve(solver=solver)
        

    def test_status(self, solver):

        bv = cp.boolvar(shape=3, name="bv")
        m = cp.Model(cp.any(bv))

        assert m.status().exitstatus == ExitStatus.NOT_RUN
        assert m.solve(solver=solver)
        assert m.status().exitstatus == ExitStatus.FEASIBLE

        try: # now try optimization, not supported for all solvers
            m.maximize(cp.sum(bv))
            assert m.solve(solver=solver)
            assert m.status().exitstatus == ExitStatus.OPTIMAL
        except NotSupportedError:
            return

        # now making a tricky problem to solve
        np.random.seed(0)
        start = cp.intvar(0,50, shape=20)
        dur = np.random.randint(1,5, size=20)
        end = cp.intvar(0,50, shape=20)
        demand  = np.random.randint(10,15, size=20)

        m += cp.Cumulative(start, dur, end,demand, 20)
        m.minimize(cp.max(end))
        m.solve(solver=solver, time_limit=1)
        # normally, should not be able to solve within 1s...
        assert m.status().exitstatus in (ExitStatus.OPTIMAL, ExitStatus.FEASIBLE, ExitStatus.UNKNOWN)

        s = cp.SolverLookup.get(solver, m)
        s.solve(time_limit=1)
        # normally, should not be able to solve within 1s, ensure status is set by solver interface here
        assert s.status().exitstatus in (ExitStatus.OPTIMAL, ExitStatus.FEASIBLE, ExitStatus.UNKNOWN)

        # now trivally unsat
        m += cp.sum(bv) <= 0
        m.solve(solver=solver)
        assert m.status().exitstatus == ExitStatus.UNSATISFIABLE


    def test_status_runtime(self, solver):
        
        n = 500
        seed = 42
        np.random.seed(seed)

        bv = cp.boolvar(shape=n)
        model = cp.Model()
        for _ in range(round(4.26 * n)):
            lits = [x if np.random.random() < 0.5 else ~x for x in np.random.choice(bv, size=3)]
            model += cp.any(lits)

        model.solve(solver=solver, time_limit=3) # enough to not time-out the transformations
        assert model.status().runtime is not None
        assert model.status().runtime > 0

        assert model.status().solve_time is not None
        assert model.status().solve_time > 0
        
        assert model.status().runtime > model.status().solve_time # model overrides runttime with wallclock time

        # test via solver interface
        s = cp.SolverLookup.get(solver, model)
        s.solve(time_limit=1)
        assert s.status().runtime is not None
        assert s.status().runtime > 0

        assert s.status().solve_time is not None
        assert s.status().solve_time > 0
        
        assert s.status().runtime == s.status().solve_time # solver interfce patches runtime to solve time for backwards compatibility



    def test_hidden_user_vars(self, solver):
        """
        Tests whether decision variables which are part of a constraint that never gets posted to the underlying solver
        still get correctly captured and posted.
        """
        if solver == 'pysdd':
            pytest.skip(reason=f"{solver} does not support integer decision variables")

        class DummyConstraint(GlobalConstraint):
            def __init__(self, args):
                super().__init__("dummy_constraint", tuple(args))

            def decompose(self):
                return [], []
        
        x = cp.intvar(1, 4, shape=1)
        # Dubious constraint which enforces nothing, gets decomposed to empty list
        # -> resulting CP model is empty
        m = cp.Model(DummyConstraint([x]))
        s = cp.SolverLookup().get(solver, m)
        assert len(s.user_vars) == 1 # check if var captured as a user_var

        kwargs = dict()
        if solver in ("gurobi", "cplex"):
            kwargs['solution_limit'] = 5
        if solver == "hexaly":
            kwargs['time_limit'] = 2
        assert s.solveAll(**kwargs ) == 4   # check if still correct number of solutions, even though empty model

    def test_model_no_vars(self, solver):

        kwargs = dict()
        if solver in ("gurobi", "cplex"):
            kwargs['solution_limit'] = 10
        elif solver == "hexaly":
            kwargs['time_limit'] = 2

        # empty model
        num_sols = cp.Model().solveAll(solver=solver, **kwargs)
        assert num_sols == 1    

        # model with one True constant
        num_sols = cp.Model(cp.BoolVal(True)).solveAll(solver=solver,**kwargs)
        assert num_sols == 1        

        # model with two True constants
        num_sols = cp.Model(cp.BoolVal(True), cp.BoolVal(True)).solveAll(solver=solver, **kwargs)
        assert num_sols == 1

        # model with one False constant
        num_sols = cp.Model(cp.BoolVal(False)).solveAll(solver=solver, **kwargs)
        assert num_sols == 0

    def test_version(self, solver):
        solver_version = SolverLookup.lookup(solver).version()
        assert solver_version is not None
        assert isinstance(solver_version, str)

    def test_optimisation_direction(self, solver):
        x = cp.intvar(0, 10, shape=1)
        m = cp.Model(x >= 5)

        # TODO: in the future this might be simplified to a filter using pytest markers, first #780 needs to be merged
        # 1) Maximisation - model
        try: # one try-except to detect if the solver supports optimisation
            m.maximize(x)
            assert m.solve(solver=solver)
        except (NotImplementedError, NotSupportedError):
            pytest.skip(reason=f"{solver} does not support optimisation")
            return
        assert m.objective_value() == 10

        # 2) Maximisation - solver
        s = cp.SolverLookup.get(solver, m)
        assert s.solve()
        assert s.objective_value() == 10

        # 3) Minimisation - model
        m.minimize(x)
        assert m.solve(solver=solver)
        assert m.objective_value() == 5

        # 4) Minimisation - solver
        s = cp.SolverLookup.get(solver, m)
        assert s.solve()
        assert s.objective_value() == 5

    @skip_on_missing_pblib()
    def test_bug810(self, solver):
        if solver == "pysdd":  # non-supported constraint
            pytest.skip(reason=f"{solver} does not support int*boolvar")

        kwargs = {}
        if solver in ("gurobi", "cplex"):
            kwargs["solution_limit"] = 10
        if solver == "hexaly":
            kwargs["time_limit"] = 2
        p, q = cp.boolvar(2)
        model = cp.Model(p.implies(3 * q == 2))
        assert model.solve(solver)
        assert model.solveAll(solver, **kwargs) == 2

    def test_prooflogging(self, solver):

        cls = cp.SolverLookup.lookup(solver)
        args = inspect.signature(cls.__init__)
        if "proof" not in args.parameters.keys():
            pytest.skip(reason=f"{solver} does not support prooflogging")

        basename = solver.split(":")[0]
        if basename == "gcs" and which("veripb") is None:
            pytest.skip(reason="veripb not on path")
        if basename == "pysat" and which("drat-trim") is None:
            pytest.skip(reason="drat-trim not on path")
        
        a,b,c,d = cp.intvar(1,3,shape=4)
        m = cp.Model(a != b, a != c, a != d, b != c, b != d, c != d)
    
        prooffile = tempfile.NamedTemporaryFile(delete=False).name
        s = cp.SolverLookup.get(solver, m, proof=prooffile)
        assert s.solve() is False
        assert s._proof is not None

        for file in s.get_proof_files():
            with open(file, "r") as f:
                proof = f.read()
                assert len(proof) > 0, f"proof file {file} is empty"

        print(basename)
        if basename != "pumpkin": # does not support external verification
            assert s.verify() is True
            assert hasattr(s, "verify_status"), "verify() should set verify_status on solver interface"

@pytest.mark.generate_constraints.with_args(numexprs)
@pytest.mark.flaky(reruns=3)
def test_objective_numexprs(solver, constraint):

    if constraint.name.startswith("reservoir") and solver == "z3":
        pytest.skip("Decomposition of reservoir triggers upstream z3 bug: https://github.com/Z3Prover/z3/issues/11024")

    model = cp.Model(cp.intvar(0, 10, shape=3) >= 1) # just to have some constraints
    lb, ub = constraint.get_bounds()
    try:
        # Minimization
        model.minimize(constraint)
        res = model.solve(solver=solver, time_limit=3)
        if res is True: # we found a solution
            assert constraint.value() < ub # assume solver finds feasible sol with value lower than ub

        # Maximization
        model.maximize(constraint)
        res = model.solve(solver=solver, time_limit=3)
        if res is True: # we found a solution
            assert constraint.value() > lb # assume solver finds a feasible sol with value higher than lb
    
    except NotSupportedError:
        pytest.skip(reason=f"{solver} does not support optimisation")


@pytest.mark.skipif(not CPM_scip.supported(), reason="Scip not installed")
def test_scip_special_cardinality():
    bvs = cp.boolvar(shape=4)
    sos1 = cp.sum(bvs) <= 1

    model = cp.Model(sos1)
    s = cp.SolverLookup.get("scip", model)
    constraints = s.scip_model.getConss()
    assert constraints[0].getConshdlrName() == "SOS1"  # translated to native SOS1
    assert s.solve()
    assert bvs.value().sum() <= 1

    card = cp.sum(bvs) <= 3
    model = cp.Model(card)
    s = cp.SolverLookup.get("scip", model)
    constraints = s.scip_model.getConss()
    assert constraints[0].getConshdlrName() == "cardinality"  # translated to native cardinality
    assert s.solve()
    assert bvs.value().sum() <= 3


@pytest.mark.skipif(not CPM_scip.supported(), reason="Scip not installed")
def test_scip_cumulative_native():
    if not hasattr(CPM_scip().scip_model, "addConsCumulative"):
        pytest.skip("PySCIPOpt without addConsCumulative")

    start = cp.intvar(0, 10, shape=3)
    model = cp.Model(cp.Cumulative(start, [3, 2, 2], demand=[2, 3, 1], capacity=3))
    s = cp.SolverLookup.get("scip", model)
    assert any(c.getConshdlrName() == "cumulative" for c in s.scip_model.getConss())
    assert s.solve()


@pytest.mark.skipif(not CPM_scip.supported(), reason="Scip not installed")
def test_scip_no_overlap_native():
    if not hasattr(CPM_scip().scip_model, "addConsCumulative"):
        pytest.skip("PySCIPOpt without addConsCumulative")

    start = cp.intvar(0, 10, shape=3)
    model = cp.Model(cp.NoOverlap(start, [2, 1, 1]))
    s = cp.SolverLookup.get("scip", model)
    assert any(c.getConshdlrName() == "cumulative" for c in s.scip_model.getConss())
    assert s.solve()


@pytest.mark.skipif(not CPM_highs.supported(), reason="HiGHS (highspy) not installed")
def test_highs_basic_ilp():
    # simple ILP: 0 <= x <= 10, 0 <= y <= 10, x + 2y >= 10, minimize x + y
    x = cp.intvar(0, 10, name="x")
    y = cp.intvar(0, 10, name="y")

    m = cp.Model([x + 2 * y >= 10], minimize=x + y)

    s = SolverLookup.get("highs", m)
    assert s.solve()

    # unique optimum
    assert x.value() == 0
    assert y.value() == 5
    assert s.objective_value_ == 5


@pytest.mark.requires_solver("gurobi", "cplex", "scip", "highs", "hexaly")
class TestRound:
    def test_gurobi_read_integers_issue_858(self, solver):
        x = cp.intvar(1, 3, name="x")
        p = cp.intvar(0, 1, shape=3, name="p")
        q = cp.intvar(0, 1, shape=3, name="q")
        m = cp.Model()
        m += cp.sum([p[0], p[1], p[2]]) == 1
        m += cp.sum([3, 3, 1, -1] * cp.cpm_array([q[0], q[1], q[2], x])) == 0
        m += cp.sum([q[0], q[1], q[2]]) == 1

        def check():
            print(x, x.value())
            assert (x.value() >= 1), f"{x}={x.value()}"

        m.solveAll(solver=solver, solution_limit=1000, time_limit=10, display=check)


def _get_golomb_model(size):
    """copied from examples/csplib/prob006_golomb.py"""
    marks = cp.intvar(0, size*size, shape=size, name="marks")

    model = cp.Model()
    model += (marks[0] == 0)
    model += marks[:-1] < marks[1:]
    diffs = [marks[j] - marks[i] for i in range(0, size-1)
                                 for j in range(i+1, size)]
    model += cp.AllDifferent(diffs)

    model.minimize(marks[-1])

    return model, (marks,)
