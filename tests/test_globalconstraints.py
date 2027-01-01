import copy

import numpy as np
import pytest

import cpmpy as cp
from cpmpy.expressions.globalconstraints import GlobalConstraint
from cpmpy.expressions.variables import _BoolVarImpl, _IntVarImpl
from cpmpy.expressions.globalfunctions import GlobalFunction
from cpmpy.exceptions import TypeError, NotSupportedError, IncompleteFunctionError
from cpmpy.expressions.utils import STAR, argvals, argval
from cpmpy.solvers import CPM_minizinc
from cpmpy.transformations.decompose_global import decompose_in_tree
from cpmpy.transformations.safening import no_partial_functions
from cpmpy.transformations.linearize import decompose_linear

from utils import skip_on_missing_pblib, inclusive_range, lambda_assert


@skip_on_missing_pblib(skip_on_exception_only=True)
class TestGlobal:

    def setup_method(self):
        _BoolVarImpl.counter = 0
        _IntVarImpl.counter = 0

    def test_alldifferent(self):
        """Test all different constraint with a set of
        unit cases.
        """
        lb = 1
        start = 2
        nTests = 10
        for i in range(start, start + nTests):
            # construct the model vars = lb..i
            vars = cp.intvar(lb, i, i)

            # CONSTRAINTS
            constraint = [ cp.AllDifferent(vars) ]

            # MODEL Transformation to default solver specification
            model = cp.Model(constraint)

            # SOLVE
            if True:
                _ = model.solve()
                vals = [x.value() for x in vars]

                # ensure all different values
                assert len(vals) ==len(set(vals)), f"solver does provide solution validating given constraints."
    
    def test_alldifferent2(self):
        # test known input/outputs
        tuples = [
                  ((1,2,3), True),
                  ((1,2,1), False),
                  ((0,1,2), True),
                  ((2,0,3), True),
                  ((2,0,2), False),
                  ((0,0,2), False),
                 ]
        iv = cp.intvar(0,4, shape=3)
        c = cp.AllDifferent(iv)
        for (vals, oracle) in tuples:
            ret = cp.Model(c, iv == vals).solve()
            assert (ret == oracle), f"Mismatch solve for {vals,oracle}"
            # don't try this at home, forcibly overwrite variable values (so even when ret=false)
            for (var,val) in zip(iv,vals):
                var._value = val
            assert (c.value() == oracle), f"Wrong value function for {vals,oracle}"

    def test_not_alldifferent(self):
        # from fuzztester of Ruben Kindt, #143
        pos = cp.intvar(lb=0, ub=5, shape=3, name="positions")
        m = cp.Model()
        m += ~cp.AllDifferent(pos)
        assert m.solve("ortools")
        assert not cp.AllDifferent(pos).value()

    def test_alldifferent_except0(self):
        # test known input/outputs
        tuples = [
                  ((1,2,3), True),
                  ((1,2,1), False),
                  ((0,1,2), True),
                  ((2,0,3), True),
                  ((2,0,2), False),
                  ((0,0,2), True),
                 ]
        iv = cp.intvar(0,4, shape=3)
        c = cp.AllDifferentExcept0(iv)
        for (vals, oracle) in tuples:
            ret = cp.Model(c, iv == vals).solve()
            assert (ret == oracle), f"Mismatch solve for {vals,oracle}"
            # don't try this at home, forcibly overwrite variable values (so even when ret=false)
            for (var,val) in zip(iv,vals):
                var._value = val
            assert (c.value() == oracle), f"Wrong value function for {vals,oracle}"

        # and some more
        iv = cp.intvar(-8, 8, shape=3)
        assert cp.Model([cp.AllDifferentExcept0(iv)]).solve()
        assert cp.AllDifferentExcept0(iv).value()
        assert cp.Model([cp.AllDifferentExcept0(iv), iv == [0,0,1]]).solve()
        assert cp.AllDifferentExcept0(iv).value()

        #test with mixed types
        bv = cp.boolvar()
        assert cp.Model([cp.AllDifferentExcept0(iv[0], bv)]).solve()

    def test_alldifferent_except_n(self):
        # test known input/outputs
        tuples = [
            ((1, 2, 3), True),
            ((1, 2, 1), False),
            ((0, 1, 2), True),
            ((2, 0, 3), True),
            ((2, 0, 2), True),
            ((0, 0, 2), False),
        ]
        iv = cp.intvar(0, 4, shape=3)
        c = cp.AllDifferentExceptN(iv, 2)
        for (vals, oracle) in tuples:
            ret = cp.Model(c, iv == vals).solve()
            assert (ret == oracle), f"Mismatch solve for {vals, oracle}"
            # don't try this at home, forcibly overwrite variable values (so even when ret=false)
            for (var, val) in zip(iv, vals):
                var._value = val
            assert (c.value() == oracle), f"Wrong value function for {vals, oracle}"

        # and some more
        iv = cp.intvar(-8, 8, shape=3)
        assert cp.Model([cp.AllDifferentExceptN(iv,2)]).solve()
        assert cp.AllDifferentExceptN(iv,2).value()
        assert cp.Model([cp.AllDifferentExceptN(iv,7), iv == [7, 7, 1]]).solve()
        assert cp.AllDifferentExceptN(iv,7).value()

        # test with mixed types
        bv = cp.boolvar()
        assert cp.Model([cp.AllDifferentExceptN([iv[0], bv],4)]).solve()

        # test with list of n
        iv = cp.intvar(0, 4, shape=7)
        assert not cp.Model([cp.AllDifferentExceptN(iv, [7, 8])]).solve()
        assert cp.Model([cp.AllDifferentExceptN(iv, [4, 1])]).solve()

    def test_not_alldifferentexcept0(self):
        iv = cp.intvar(-8, 8, shape=3)
        assert cp.Model([~cp.AllDifferentExcept0(iv)]).solve()
        assert not cp.AllDifferentExcept0(iv).value()
        assert not cp.Model([~cp.AllDifferentExcept0(iv), iv == [0, 0, 1]]).solve()

    def test_alldifferent_onearg(self):
        iv = cp.intvar(0,10)
        for s, cls in cp.SolverLookup.base_solvers():
            print(s)
            if cls.supported():
                try:
                    assert cp.Model(cp.AllDifferent([iv])).solve(solver=s)
                except (NotImplementedError, NotSupportedError):
                    pass

    def test_constants_decompose(self):
        # comparing constants gives Expressions too
        for c in (cp.AllDifferent(1, 2), cp.AllEqual(1, 1), cp.AllDifferentExcept0(1, 2), cp.AllEqualExceptN([1, 2], 3),
                  cp.Circuit(1, 0), cp.Increasing(1, 2), cp.Decreasing(2, 1), cp.IncreasingStrict(1, 2), cp.DecreasingStrict(2, 1)):
            assert all(isinstance(e, cp.expressions.core.Expression) for e in c.decompose()[0])
        for cons, _ in (cp.AllDifferent(1, 2).decompose_linear(), cp.Circuit(1, 0).decompose_linear_positive()):
            assert all(isinstance(e, cp.expressions.core.Expression) for e in cons)

    def test_varargs(self):
        # stored as a flat tuple of expressions and Python ints
        a, b, c = x = cp.intvar(0, 9, shape=3, name="x")
        for args in [(a, b, c), (x,), ([a, b, c],)]:
            for cls in (cp.AllDifferent, cp.AllEqual, cp.Circuit, cp.Increasing, cp.Decreasing, cp.IncreasingStrict, cp.DecreasingStrict):
                assert str(cls(*args).args) == "(x[0], x[1], x[2])"
            assert str(cp.AllDifferentExcept0(*args).args) == "((x[0], x[1], x[2]), (0,))"
        assert str(cp.AllDifferent(v for v in x).args) == "(x[0], x[1], x[2])"
        m = cp.intvar(0, 9, shape=(2, 2), name="m")
        assert str(cp.AllDifferent(m).args) == "(m[0,0], m[0,1], m[1,0], m[1,1])"
        assert str(cp.AllDifferent(a, True, np.int64(2)).args) == "(x[0], 1, 2)"
        assert all(type(v) is int for v in cp.AllDifferent(np.array([1, 2])).args)
        for n in (3, np.int64(3), [3], np.array([3])):
            assert str(cp.AllDifferentExceptN(x, n).args) == str(cp.AllEqualExceptN(x, n).args) == "((x[0], x[1], x[2]), (3,))"

    def test_varargs_nested_list(self):
        a, b, c = x = cp.intvar(0, 9, shape=3)
        for args in [(a, [b, c]), ([[a, b], [c]],), ([x[:2], c],)]:
            for cls in (cp.AllDifferent, cp.AllDifferentExcept0, cp.AllEqual, cp.Circuit, cp.Increasing):
                with pytest.raises(TypeError):
                    cls(*args)
        with pytest.raises(TypeError):
            cp.AllDifferentExceptN([x], 3)

    def test_circuit(self):
        """
        Circuit constraint unit tests the hamiltonian circuit on a
        successor array. For example, if

            arr = [3, 0, 5, 4, 2, 1]

        then

            arr[0] = 3

        means that there is a directed edge from 0 -> 3.
        """
        # Test with domain (0,5)
        x = cp.intvar(0, 5, 6)
        constraints = [cp.Circuit(x)]
        model = cp.Model(constraints)
        assert model.solve()
        assert cp.Circuit(x).value()

        constraints = [cp.Circuit(x).decompose()]
        model = cp.Model(constraints)
        assert model.solve()
        assert cp.Circuit(x).value()

        # Test with domain (-2,7)
        x = cp.intvar(-2, 7, 6)
        circuit = cp.Circuit(x)
        model = cp.Model([circuit])
        assert model.solve()
        assert circuit.value()

        model = cp.Model([~circuit])
        assert model.solve()
        assert not circuit.value()

        # Test decomposition with domain (-2,7)
        constraints = [cp.Circuit(x).decompose()]
        model = cp.Model(constraints)
        assert model.solve()
        assert cp.Circuit(x).value()

        # Test with smaller domain (1,5)
        x = cp.intvar(1, 5, 5)
        circuit = cp.Circuit(x)
        model = cp.Model([circuit])
        assert not model.solve()
        assert not circuit.value()

        model = cp.Model([~circuit])
        assert model.solve()
        assert not circuit.value()

        # Test decomposition with domain (1,5)
        constraints = [cp.Circuit(x).decompose()]
        model = cp.Model(constraints)
        assert not model.solve()
        assert not cp.Circuit(x).value()

    def test_circuit_arcs(self):
        b = cp.boolvar(shape=(3, 3), name="arc")
        arcs = [(i, j, b[i, j]) for i in range(3) for j in range(3) if i != j]
        con = cp.CircuitArcs(arcs)
        cycles = [{(0, 1), (1, 2), (2, 0)}, {(0, 2), (2, 1), (1, 0)}]

        assert con.value() is None

        def chosen():
            return frozenset((i, j) for i in range(3) for j in range(3) if i != j and b[i, j].value())

        sols = set()
        assert cp.Model(con).solveAll(display=lambda: sols.add(chosen())) == 2
        assert sols == {frozenset(c) for c in cycles}
        assert con.value()

        decomp_sols = set()
        assert cp.Model(con.decompose()).solveAll(display=lambda: decomp_sols.add(chosen())) == 2
        assert decomp_sols == sols

        cp_cons, _ = con.decompose_positive()
        assert any(getattr(c, "name", None) == "circuit" for c in cp_cons)
        assert cp.Model(decompose_in_tree([con])).solveAll(display=lambda: None) == 2

        pos_sols = set()
        assert cp.Model(con.decompose_linear_positive()).solveAll(display=lambda: pos_sols.add(chosen())) == 2
        assert pos_sols == sols
        pos_cons, pos_defin = con.decompose_linear_positive()
        assert not any(getattr(c, "name", None) == "circuit" for c in pos_cons + pos_defin)
        assert cp.Model(decompose_linear([con])).solveAll(display=lambda: None) == 2
        assert not any(getattr(c, "name", None) == "circuit" for c in decompose_linear([con]))

        # a disjoint pair of 2-cycles is not one tour
        a = cp.boolvar(shape=4)
        sub = cp.CircuitArcs([(0, 1, a[0]), (1, 0, a[1]), (2, 3, a[2]), (3, 2, a[3])])
        assert not cp.Model(sub.decompose_linear_positive()).solve()
        assert not cp.Model(sub).solve()

        # order links follow the existing arcs, so a long cycle stays linear in the number of nodes
        n = 8
        step = cp.boolvar(shape=n)
        cycle = cp.CircuitArcs([(i, (i + 1) % n, step[i]) for i in range(n)])
        cycle_cons, _ = cycle.decompose_linear_positive()
        assert len(cycle_cons) < n * (n - 1)

        assign = [b[i, j] == ((i, j) in cycles[0]) for i in range(3) for j in range(3) if i != j]
        assert cp.Model(assign).solve()
        assert con.value()
        assert not cp.Model([~con] + assign).solve()
        assert not cp.Model(decompose_in_tree([~con] + assign)).solve()
        assert not cp.Model(decompose_linear([~con] + assign)).solve()

        # two outgoing arcs is not a circuit, and it is allowed when the constraint is negated or not implied
        bad = [b[0, 1], b[0, 2]] + [~b[i, j] for i in range(3) for j in range(3) if i != j and (i, j) not in {(0, 1), (0, 2)}]
        assert cp.Model(bad).solve()
        assert con.value() is False
        assert cp.Model([~con] + bad).solve()
        flag = cp.boolvar()
        assert cp.Model([flag.implies(con), ~flag] + bad).solve()
        assert not cp.Model([flag.implies(con), flag] + bad).solve()
        
        assert cp.Model(decompose_linear([flag.implies(con), ~flag] + bad)).solve()
        assert not cp.Model(decompose_linear([flag.implies(con), flag] + bad)).solve()

        # only one cycle, and a fixed arc must be taken
        c12, c20 = cp.boolvar(shape=2)
        sparse = cp.CircuitArcs([(0, 1, True), (1, 2, c12), (2, 0, c20)])
        assert cp.Model(sparse).solve()
        assert c12.value() and c20.value() and sparse.value()
        assert cp.Model(sparse.decompose()).solve()
        assert c12.value() and c20.value()

        # a self-loop cannot take a node out of the circuit
        s0, a01, a12, a20 = cp.boolvar(shape=4)
        with_loop = cp.CircuitArcs([(0, 1, a01), (1, 2, a12), (2, 0, a20), (0, 0, s0)])
        assert cp.Model(with_loop).solve()
        assert s0.value() is False
        assert not cp.Model(with_loop, s0).solve()
        loop_only = cp.CircuitArcs([(0, 1, a01), (1, 0, cp.boolvar()), (2, 2, cp.boolvar())])
        assert not cp.Model(loop_only).solve()
        assert not cp.Model(loop_only.decompose()).solve()

        # the same source and destination may not appear twice
        p1, p2 = cp.boolvar(shape=2)
        rest = cp.boolvar(shape=2)
        with pytest.raises(ValueError):
            cp.CircuitArcs([(0, 1, p1), (0, 1, p2), (1, 2, rest[0]), (2, 0, rest[1])])

        with pytest.raises(ValueError):
            cp.CircuitArcs([])
        with pytest.raises(ValueError):
            cp.CircuitArcs([(0, 0, cp.boolvar())])
        with pytest.raises(TypeError):
            cp.CircuitArcs([(0, 1, cp.intvar(0, 1))])

    def test_circuit_arcs_node_ids(self):
        # a gap in the ids is not a missing node; literals are the only arguments
        a, b = cp.boolvar(shape=2)
        gap = cp.CircuitArcs([(0, 2, a), (2, 0, b)])
        assert gap.args == (a, b)
        assert list(gap.tails) == [0, 2]
        assert list(gap.heads) == [2, 0]
        assert gap.node_map == {0: 0, 2: 1}
        assert "(0,2," in repr(gap) and "(2,0," in repr(gap)
        assert cp.Model(gap).solve()
        assert a.value() and b.value() and gap.value()
        assert cp.Model(gap.decompose()).solve()
        assert cp.Model(gap.decompose_linear_positive()).solve()

        x = cp.boolvar(shape=3)
        named = cp.CircuitArcs([("C", "A", x[0]), ("A", "B", x[1]), ("B", "C", x[2])])
        assert named.node_map == {"A": 0, "B": 1, "C": 2}
        assert cp.Model(named).solve()
        assert all(v.value() for v in x) and named.value()
        assert cp.Model(named.decompose()).solve()
        shifted = cp.CircuitArcs([(-1, 4, x[0]), (4, 8, x[1]), (8, -1, x[2])])
        assert shifted.node_map == {-1: 0, 4: 1, 8: 2}
        assert cp.Model(shifted).solve()
        assert all(v.value() for v in x)

        with pytest.raises(TypeError):
            cp.CircuitArcs([(True, 1, a)])
        with pytest.raises(TypeError):
            cp.CircuitArcs([("A", 1, a)])
        with pytest.raises(TypeError):
            cp.CircuitArcs([(1.5, 2, a)])

    def test_circuit_linear_half_reified(self):
        x = cp.intvar(0, 2, shape=3, name="x")
        b = cp.boolvar(name="b")
        cons = decompose_linear([b.implies(cp.Circuit(x))])

        assert cp.Model(cons + [b, x == [1, 2, 0]]).solve()
        assert not cp.Model(cons + [b, x == [0, 1, 2]]).solve()  # self-loops
        assert not cp.Model(cons + [b, x == [1, 2, 1]]).solve()  # subtour

        # successors are unrestricted when the circuit is not enforced
        assert cp.Model(cons + [~b, x == [0, 1, 2]]).solve()
        assert cp.Model(cons + [~b, x == [1, 2, 1]]).solve()

    def test_ort_circuit_cse(self):

        x = cp.intvar(0,10, shape=5, name="x")

        model = cp.Model(
            cp.Circuit(x),
            (x[0] == 1).implies(x[1] == 2) # enforce some nested constraint
        )
        solver = cp.SolverLookup.get("ortools", model)

        # variables should be: x1..x5 and 20x bv[i,j]
        vars_except_neg = set(var.replace("~","") for var in solver._varmap)
        assert len(vars_except_neg) == 25


    def test_not_circuit(self):
        x = cp.intvar(lb=-1, ub=5, shape=4)
        circuit = cp.Circuit(x)
        model = cp.Model([~circuit, x == [1,2,3,0]])
        assert not model.solve()

        model = cp.Model([~circuit])
        assert model.solve()
        assert not circuit.value()
        assert not cp.Model([circuit, ~circuit]).solve()

        all_sols = set()
        not_all_sols = set()

        circuit_models = cp.Model(circuit).solveAll(display=lambda : all_sols.add(tuple(x.value())))
        not_circuit_models = cp.Model(~circuit).solveAll(display=lambda : not_all_sols.add(tuple(x.value())))

        total = cp.Model(x == x).solveAll()

        for sol in all_sols:
            for var,val in zip(x, sol):
                var._value = val
            assert circuit.value()

        for sol in not_all_sols:
            for var,val in zip(x, sol):
                var._value = val
            assert not circuit.value()

        assert total == len(all_sols) + len(not_all_sols)


    def test_inverse(self):
        # Arrays
        fwd = cp.intvar(0, 9, shape=10)
        rev = cp.intvar(0, 9, shape=10)

        # Constraints
        inv = cp.Inverse(fwd, rev)
        fix_fwd = (fwd == [9, 4, 7, 2, 1, 3, 8, 6, 0, 5])

        # Inverse of the above
        expected_inverse = [8, 4, 3, 5, 1, 9, 7, 2, 6, 0]

        # Test decomposed model:
        model = cp.Model(inv.decompose(), fix_fwd)
        assert model.solve()
        assert list(rev.value()) == expected_inverse

        # Not decomposed:
        model = cp.Model(inv, fix_fwd)
        assert model.solve()
        assert list(rev.value()) == expected_inverse

        # constraint can be used as value
        assert inv.value()

    def test_inverse_onearg(self):
        iv = cp.intvar(0,10)
        for s, cls in cp.SolverLookup.base_solvers():
            print(s)
            if cls.supported():
                try:
                    assert cp.Model(cp.Inverse([iv], [0])).solve(solver=s)
                except (NotImplementedError, NotSupportedError):
                    pass


    def test_in_domain(self):
        iv = cp.intvar(-8, 8)
        iv_arr = cp.intvar(-8, 8, shape=5)

        # Test InDomain with constant list
        vals = [1, 5, 8, -4]
        assert cp.InDomain(iv, vals).name == "indomain"
        model = cp.Model([cp.InDomain(iv, vals)])
        assert model.solve()
        assert iv.value() in vals

        # Test InDomain with empty list (should be unsat)
        model = cp.Model([cp.InDomain(iv, [])])
        assert not model.solve()

        # Test InDomain with singleton list
        model = cp.Model([cp.InDomain(iv, [1])])
        assert model.solve()
        assert iv.value() == 1

        # Test InDomain using minimum of array
        model = cp.Model([cp.InDomain(cp.min(iv_arr), vals)])
        assert model.solve()

        # Test InDomain with boolean var and constants
        bv = cp.boolvar()
        vals3 = [1, 5, 8, -4]
        model = cp.Model([cp.InDomain(bv, vals3)])
        assert model.solve()
        assert bv.value() in set(vals3)

    def test_lex_lesseq(self):
        from cpmpy import BoolVal
        X = cp.intvar(0, 3, shape=10)
        c1 = X[:-1] == 1
        Y = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        c = cp.LexLessEq(X, Y)
        c2 = c != (BoolVal(True))
        m = cp.Model([c1, c2])
        assert m.solve()
        assert c2.value()
        assert not c.value()

        Y = cp.intvar(0, 0, shape=10)
        c = cp.LexLessEq(X, Y)
        m = cp.Model(c)
        assert m.solve("ortools")
        from cpmpy.expressions.utils import argval
        assert sum(argval(X)) == 0

    def test_lex_less(self):
        from cpmpy import BoolVal
        X = cp.intvar(0, 3, shape=10)
        c1 = X[:-1] == 1
        Y = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        c = cp.LexLess(X, Y)
        c2 = c != (BoolVal(True))
        m = cp.Model([c1, c2])
        assert m.solve()
        assert c2.value()
        assert not c.value()

        Y = cp.intvar(0, 0, shape=10)
        c = cp.LexLess(X, Y)
        m = cp.Model(c)
        assert not m.solve("ortools")

        Z = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        c = cp.LexLess(X, Z)
        m = cp.Model(c)
        assert m.solve("ortools")
        from cpmpy.expressions.utils import argval
        assert sum(argval(X)) == 0


    def test_lex_chain(self):
        from cpmpy import BoolVal
        X = cp.intvar(0, 3, shape=10)
        c1 = X[:-1] == 1
        Y = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        c = cp.LexChainLess([X, Y])
        c2 = c != (BoolVal(True))
        m = cp.Model([c1, c2])
        assert m.solve()
        assert c2.value()
        assert not c.value()

        Y = cp.intvar(0, 0, shape=10)
        c = cp.LexChainLessEq([X, Y])
        m = cp.Model(c)
        assert m.solve("ortools")
        from cpmpy.expressions.utils import argval
        assert sum(argval(X)) == 0

        Z = cp.intvar(0, 1, shape=(4,2))
        c = cp.LexChainLess(Z)
        m = cp.Model(c)
        assert m.solve()
        assert sum(argval(Z[0])) == 0
        assert sum(argval(Z[1])) == 1
        assert argval(Z[1,0]) == 0
        assert sum(argval(Z[2])) == 1
        assert argval(Z[2,1]) == 0
        assert sum(argval(Z[3])) >= 1


    def test_indomain_onearg(self):

        iv = cp.intvar(0, 10)
        for s, cls in cp.SolverLookup.base_solvers():
            print(s)
            if cls.supported():
                try:
                    assert cp.Model(cp.InDomain(iv, [2])).solve(solver=s)
                except (NotImplementedError, NotSupportedError):
                    pass

    def test_table(self):
        iv = cp.intvar(-8,8,3)

        constraints = [cp.Table([iv[0], iv[1], iv[2]], [ (5, 2, 2)])]
        model = cp.Model(constraints)
        assert model.solve()

        model = cp.Model(constraints[0].decompose())
        assert model.solve()

        constraints = [cp.Table(iv, [[10, 8, 2], [5, 2, 2]])]
        model = cp.Model(constraints)
        assert model.solve()

        model = cp.Model(constraints[0].decompose())
        assert model.solve()

        assert cp.Table(iv, [[10, 8, 2], [5, 2, 2]]).value()
        assert not cp.Table(iv, [[10, 8, 2], [5, 3, 2]]).value()

        constraints = [cp.Table(iv, [[10, 8, 2], [5, 9, 2]])]
        model = cp.Model(constraints)
        assert not model.solve()

        constraints = [cp.Table(iv, [[10, 8, 2], [5, 9, 2]])]
        model = cp.Model(constraints[0].decompose())
        assert not model.solve()

    def test_table_with_subexpr(self):
        iv = cp.intvar(0, 10, shape=3)
        c = cp.Table(iv+iv, [[10, 8, 2], [5, 9, 2]])
        assert cp.Model(c).solve()
        assert cp.Model(c.decompose()).solve()

    def test_table_value(self):
        """Test Table.value() with known assignments (and unassigned -> None)."""
        iv = cp.intvar(0, 10, shape=3)
        table = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        c = cp.Table(iv, table)
        # (assignment, expected value())
        cases = [
            ([1, 2, 3], True),
            ([4, 5, 6], True),
            ([7, 8, 9], True),
            ([1, 2, 4], False),
            ([0, 0, 0], False),
            ([1, None, 3], None),
            ([None, 2, 3], None),
        ]
        for vals, oracle in cases:
            for var, val in zip(iv, vals):
                var._value = val
            assert c.value() == oracle, f"Table.value() for {vals}"

    def test_negative_table(self):
        iv = cp.intvar(-8,8,3)

        constraints = [cp.NegativeTable([iv[0], iv[1], iv[2]], [ (5, 2, 2)])]
        model = cp.Model(constraints)
        assert model.solve()

        model = cp.Model(constraints[0].decompose())
        assert model.solve()

        constraints = [cp.NegativeTable(iv, [[10, 8, 2], [5, 2, 2]])]
        model = cp.Model(constraints)
        assert model.solve()

        model = cp.Model(constraints[0].decompose())
        assert model.solve()

        assert cp.NegativeTable(iv, [[10, 8, 2], [5, 2, 2]]).value()

        constraints = [~cp.NegativeTable(iv, [[10, 8, 2], [5, 2, 2]])]
        model = cp.Model(constraints)
        assert model.solve()
        assert not cp.NegativeTable(iv, [[10, 8, 2], [5, 2, 2]]).value()
        assert cp.Table(iv, [[10, 8, 2], [5, 2, 2]]).value()

        constraints = [cp.NegativeTable(iv, [[10, 8, 2], [5, 9, 2]])]
        model = cp.Model(constraints)
        assert model.solve()

        constraints = [cp.NegativeTable(iv, [[10, 8, 2], [5, 9, 2]])]
        model = cp.Model(constraints[0].decompose())
        assert model.solve()

        constraints = [cp.NegativeTable(iv, [[10, 8, 2], [5, 9, 2]]), cp.Table(iv, [[10, 8, 2], [5, 9, 2]])]
        model = cp.Model(constraints)
        assert not model.solve()

        constraints = [cp.NegativeTable(iv, [[10, 8, 2], [5, 9, 2]]), cp.Table(iv, [[10, 8, 2], [5, 9, 2]])]
        model = cp.Model(constraints[0].decompose())
        model += constraints[1].decompose()
        assert not model.solve()

    def test_negative_table_value(self):
        """Test NegativeTable.value() with known assignments (and unassigned -> None)."""
        iv = cp.intvar(0, 10, shape=3)
        table = [[1, 2, 3], [4, 5, 6]]
        c = cp.NegativeTable(iv, table)
        # (assignment, expected value(): True = row NOT in table)
        cases = [
            ([7, 8, 9], True),
            ([0, 0, 0], True),
            ([1, 2, 3], False),
            ([4, 5, 6], False),
            ([1, None, 3], None),
        ]
        for vals, oracle in cases:
            for var, val in zip(iv, vals):
                var._value = val
            assert c.value() == oracle, f"NegativeTable.value() for {vals}"

    def test_shorttable(self):
        iv = cp.intvar(-8,8,shape=3, name="x")

        solver = "choco" if cp.SolverLookup.lookup("choco").supported() else "ortools"

        cons = cp.ShortTable([iv[0], iv[1], iv[2]], [ (5, 2, 2)])
        model = cp.Model(cons)
        assert model.solve()

        model = cp.Model(cons.decompose())
        assert model.solve()

        short_cons = cp.ShortTable(iv, [[10, 8, 2], ['*', '*', 2]])
        model = cp.Model(short_cons)
        assert model.solve(solver=solver)

        model = cp.Model(short_cons.decompose())
        assert model.solve()

        assert short_cons.value()
        assert iv[-1].value() == 2
        assert not cp.ShortTable(iv, [[10, 8, 2], [STAR, STAR, 3]]).value()

        short_cons = cp.ShortTable(iv, [[10, 8, STAR], [STAR, 9, 2]])
        model = cp.Model(short_cons)
        assert not model.solve(solver=solver)

        short_cons = cp.ShortTable(iv, [[10, 8, STAR], [5, 9, STAR]])
        model = cp.Model(short_cons.decompose())
        assert not model.solve()

        # unconstrained
        true_cons = cp.ShortTable(iv, [[1,2,3],[STAR, STAR, STAR]])
        assert cp.Model(true_cons).solve(solver=solver)
        #assert cp.Model(true_cons).solveAll(solver=solver) == 17 ** 3
        constraining, defining = true_cons.decompose() # should be True, []
        assert constraining[0]

    def test_shorttable_value(self):
        """Test ShortTable.value() with known assignments and STAR; unassigned -> None."""
        iv = cp.intvar(0, 10, shape=3)
        # table rows: [1,*,3] and [*,5,6]; so [1,x,3] and [y,5,6] match
        c = cp.ShortTable(iv, [[1, STAR, 3], [STAR, 5, 6]])
        cases = [
            ([1, 0, 3], True),
            ([1, 99, 3], True),
            ([0, 5, 6], True),
            ([99, 5, 6], True),
            ([2, 5, 6], True),   # matches [STAR, 5, 6]
            ([1, 5, 7], False),
            ([2, 4, 6], False),
            ([1, None, 3], None),
        ]
        for vals, oracle in cases:
            for var, val in zip(iv, vals):
                var._value = val
            assert c.value() == oracle, f"ShortTable.value() for {vals}"

    def test_table_accepts_ndarray(self):
        """Table, NegativeTable, ShortTable accept np.ndarray as table; value() works (stored as list)."""
        iv = cp.intvar(0, 10, shape=2)
        tab = np.array([[1, 2], [3, 4]], dtype=int)
        t = cp.Table(iv, tab)
        for var, val in zip(iv, [1, 2]):
            var._value = val
        assert t.value()
        for var, val in zip(iv, [3, 4]):
            var._value = val
        assert t.value()
        for var, val in zip(iv, [0, 0]):
            var._value = val
        assert not t.value()

        nt = cp.NegativeTable(iv, tab)
        for var, val in zip(iv, [1, 2]):
            var._value = val
        assert not nt.value()
        for var, val in zip(iv, [0, 0]):
            var._value = val
        assert nt.value()

        tab_star = np.array([[1, 2], [STAR, 4]], dtype=object)
        st = cp.ShortTable(iv, tab_star)
        for var, val in zip(iv, [1, 2]):
            var._value = val
        assert st.value()
        for var, val in zip(iv, [99, 4]):
            var._value = val
        assert st.value()

    def test_table_onearg(self):

        iv = cp.intvar(0, 10)
        for s, cls in cp.SolverLookup.base_solvers():
            print(s)
            if cls.supported():
                try:
                    assert cp.Model(cp.Table([iv], [[0]])).solve(solver=s)
                except (NotImplementedError, NotSupportedError):
                    pass

    def test_regular(self):
        # test based on the example from XCSP3 specifications https://arxiv.org/pdf/1611.03398
        x = cp.intvar(0, 1, shape=7)

        transitions = [("a", 0, "a"), ("a", 1, "b"), ("b", 1, "c"), ("c", 0, "d"), ("d", 0, "d"), ("d", 1, "e"),
                       ("e", 0, "e")]
        start = "a"
        ends = ["e"]

        true_sols = set()
        false_sols = set()

        solutions = [(0,0,0,1,1,0,1), (0,0,1,1,0,0,1), (0,0,1,1,0,1,0), (0,1,1,0,0,0,1), (0,1,1,0,0,1,0),
                     (0,1,1,0,1,0,0), (1,1,0,0,0,0,1), (1,1,0,0,0,1,0), (1,1,0,0,1,0,0), (1,1,0,1,0,0,0)]

        true_model = cp.Model(cp.Regular(x, transitions, start, ends))
        false_model = cp.Model(~cp.Regular(x, transitions, start, ends))

        num_true = true_model.solveAll(display=lambda : true_sols.add(tuple(argvals(x))))
        num_false = false_model.solveAll(display=lambda : false_sols.add(tuple(argvals(x))))

        assert num_true == len(solutions)
        assert true_sols == set(solutions)

        assert num_true + num_false == 2**7
        assert len(true_sols & false_sols) == 0# no solutions can be in both

    def test_regular_multiple_accepting_nodes(self, solver):
        # testing DFA with multiple accepting nodes
        x = cp.intvar(0, 1, shape=3)

        transitions = [("a", 0, "a"), ("a", 1, "b"), ("b", 1, "c"), ("c", 1, "d")]
        start = "a"
        ends = ["b", "c"]

        true_sols = set()
        false_sols = set()

        solutions = [(0,0,1), (0,1,1)]

        true_model = cp.Model(cp.Regular(x, transitions, start, ends))
        false_model = cp.Model(~cp.Regular(x, transitions, start, ends))

        if solver in ("gurobi", "cplex"):
            kwargs = dict(solution_limit=10) # all assignments = 8
        elif solver == "hexaly":
            kwargs = dict(time_limit=5)
        else:
            kwargs = dict()

        num_true = true_model.solveAll(solver=solver, display=lambda : true_sols.add(tuple(argvals(x))), **kwargs)
        num_false = false_model.solveAll(solver=solver, display=lambda : false_sols.add(tuple(argvals(x))), **kwargs)

        assert num_true == len(solutions)
        assert true_sols == set(solutions)

        assert num_true + num_false == 2**3
        assert len(true_sols & false_sols) == 0# no solutions can be in both

    def test_regular_positive_reif(self):
        b = cp.boolvar()
        x = cp.intvar(0, 1, shape=2)

        # 3-state automaton that accepts only the string [0, 0].
        reg = cp.Regular(x, transitions=[('a', 0, 'b'), ('b', 0, 'c')], start='a', accepting=['c'])

        m = cp.Model([x[0] == 1, b.implies(reg)])

        # x[0] = 1 has no transition from 'a' -> automaton rejects -> reg is False.
        # b is False, so "b -> reg" MUST be satisfiable.
        sat = m.solve()

        assert sat, "BUG: half-reified Regular is unsound for rejected strings"

    @pytest.mark.parametrize("start, accepting, solutions", [
        ("z", ["a"], set()),  # start node without transitions: accepts nothing
        ("a", ["a", "q"], {(0, 0)}),  # unreachable accepting node: ignored
        ("a", ["q"], set()),  # only unreachable accepting nodes
    ])
    def test_regular_nodes_without_transitions(self, solver, start, accepting, solutions):
        # Start and accepting nodes need not appear in any transition (issue #1137)
        x = cp.intvar(0, 2, shape=2)
        reg = cp.Regular(x, [("a", 0, "a")], start, accepting)

        if solver in ("gurobi", "cplex"):
            kwargs = dict(solution_limit=10) # all assignments = 9
        elif solver == "hexaly":
            kwargs = dict(time_limit=5)
        else:
            kwargs = dict()

        true_sols, false_sols = set(), set()
        num_true = cp.Model(reg).solveAll(solver=solver, display=lambda: true_sols.add(tuple(argvals(x))), **kwargs)
        num_false = cp.Model(~reg).solveAll(solver=solver, display=lambda: false_sols.add(tuple(argvals(x))), **kwargs)

        assert true_sols == solutions and num_true == len(solutions)
        assert num_true + num_false == 3**2
        assert len(true_sols & false_sols) == 0

        # the linear (flow) decomposition used by MIP solvers agrees
        constraining, defining = reg.decompose_linear()
        linear_sols = set()
        cp.Model(constraining + defining).solveAll(solver=solver, display=lambda: linear_sols.add(tuple(argvals(x))), **kwargs)
        assert linear_sols == solutions

    def test_regular_decompose_does_not_mutate(self):
        # the sink node of the complete decomposition must not leak into the constraint's node bookkeeping,
        # which solver interfaces (choco, minizinc, ortools) read directly
        x = cp.intvar(0, 1, shape=3)
        reg = cp.Regular(x, [("a", 0, "a"), ("a", 1, "b"), ("b", 0, "b")], "a", ["b"])
        nodes, node_map = list(reg.nodes), dict(reg.node_map)
        reg.decompose()
        reg.decompose()
        assert reg.nodes == nodes
        assert reg.node_map == node_map

    def test_regular_single_variable(self, solver):
        x = cp.intvar(0, 2, name="x")
        reg = cp.Regular([x], [("a", 1, "b"), ("a", 2, "a")], "a", ["b"])

        if solver in ("gurobi", "cplex"):
            kwargs = dict(solution_limit=10)
        elif solver == "hexaly":
            kwargs = dict(time_limit=5)
        else:
            kwargs = dict()

        true_sols, false_sols = set(), set()
        cp.Model(reg).solveAll(solver=solver, display=lambda: true_sols.add(x.value()), **kwargs)
        cp.Model(~reg).solveAll(solver=solver, display=lambda: false_sols.add(x.value()), **kwargs)
        assert true_sols == {1}
        assert false_sols == {0, 2}

        # complete decomposition directly
        value, defining = reg.decompose()
        sols = set()
        cp.Model(defining + [~cp.all(value)]).solveAll(display=lambda: sols.add(x.value()))
        assert sols == {0, 2}

    def test_regular_no_accepting(self, solver):
        x = cp.intvar(0, 1, shape=2)
        reg = cp.Regular(x, [("a", 0, "a"), ("a", 1, "a")], "a", [])
        if solver in ("gurobi", "cplex"):
            kwargs = dict(solution_limit=10)
        elif solver == "hexaly":
            kwargs = dict(time_limit=5)
        else:
            kwargs = dict()

        assert not cp.Model(reg).solve(solver=solver)
        assert cp.Model(~reg).solveAll(solver=solver, **kwargs) == 4

    def test_regular_no_transitions(self):
        x = cp.intvar(0, 1, shape=2)
        with pytest.raises(ValueError):
            cp.Regular(x, [], "a", ["a"])

    def test_regular_linear_positive_reif(self):
        x = cp.intvar(0, 1, shape=4, name="x")
        b = cp.boolvar(name="b")
        # automaton accepting 0*100*
        reg = cp.Regular(x, [("a", 0, "a"), ("a", 1, "b"), ("b", 0, "c"), ("c", 0, "c")], "a", ["c"])
        cons = decompose_linear([b.implies(reg)])

        assert cp.Model(cons + [b, x == [0, 1, 0, 0]]).solve()
        assert not cp.Model(cons + [b, x == [0, 1, 1, 0]]).solve()
        assert not cp.Model(cons + [b, x == [0, 0, 0, 1]]).solve()

        # the array is unrestricted when the automaton is not enforced
        assert cp.Model(cons + [~b, x == [0, 1, 1, 0]]).solve()
        assert cp.Model(cons + [~b, x == [0, 0, 0, 1]]).solve()

    def test_regular_linear_values_outside_transitions(self):
        x = cp.intvar(0, 2, shape=3, name="x")
        b = cp.boolvar(name="b")
        # automaton accepting 0*100*, value 2 is in the domain of x but does not occur in any transition
        reg = cp.Regular(x, [("a", 0, "a"), ("a", 1, "b"), ("b", 0, "c"), ("c", 0, "c")], "a", ["c"])

        assert cp.Model(decompose_linear([~reg]) + [x == [0, 0, 2]]).solve()

        cons = decompose_linear([b == reg])
        assert cp.Model(cons + [b, x == [1, 0, 0]]).solve()
        assert not cp.Model(cons + [b, x == [0, 0, 2]]).solve()
        assert cp.Model(cons + [~b, x == [0, 0, 2]]).solve()
        assert not cp.Model(cons + [~b, x == [1, 0, 0]]).solve()

    def test_mdd(self):
        x = cp.intvar(0, 3, shape=3)

        start = "src"
        transitions = [("src", 0, "a1"), ("src", 1, "b1"), ("src", 2, "c1"), ("a1", 1, "a2"), ("b1", 1, "b2"), ("c1", 2, "c2"),
                       ("a2", 0, "snk"), ("b2", 0, "snk"), ("c2", 0, "snk")]
        solutions = [(0,1,0), (1,1,0), (2,2,0)]

        mdd_orig = cp.MDD(x, transitions, start=start, reduce=False)
        mdd_redu = cp.MDD(x, transitions, start=start, reduce=True)
        # _reduce() is normally only called during decomposition, so call it explicitly here
        mdd_redu._reduce()
        assert mdd_orig.levels.keys() - mdd_redu.levels.keys() == {"b1", "b2", "c2"}

        sols_orig = set()
        num_orig = cp.Model(mdd_orig).solveAll(display=lambda : sols_orig.add(tuple(argvals(x))))
        assert sols_orig == set(solutions)

        sols_redu = set()
        num_redu = cp.Model(mdd_redu).solveAll(display=lambda : sols_redu.add(tuple(argvals(x))))
        assert sols_redu == set(solutions)

        assert num_orig == num_redu

    def test_mdd_variable_reuse(self):
        x = cp.intvar(0, 3, shape=3, name="x")
        # MDD accepting exactly [1,1,1]
        mdd = cp.MDD(x, transitions=[('A', 1, 'B'),
                                  ('B', 1, 'C'),
                                  ('C', 1, 'D'), ])

        # x=[0,0,0] is NOT a path in the MDD => MDD(x) is False => ~MDD(x) must be True.
        m_neg = cp.Model([x[0] == 0, x[1] == 0, x[2] == 0, ~mdd])
        assert m_neg.solve()

        # Full reification: b == MDD(x), force b False with the rejected assignment.
        b = cp.boolvar(name="b")
        m_reif = cp.Model([x[0] == 0, x[1] == 0, x[2] == 0, b == mdd, ~b])
        assert m_reif.solve()

        # Sanity: a genuinely accepted assignment still works positively.
        m_toplevel = cp.Model([x[0] == 1, x[1] == 1, x[2] == 1, mdd])
        assert m_toplevel.solve()

        # Sanity: a non-accepted assignment still works when the mdd is positively reified, with no other constraints on b.
        m_pos = cp.Model([x[0] == 0, x[1] == 0, x[2] == 0, b.implies(mdd)])
        assert m_pos.solve()

    def test_mdd_dead_end(self):
        x = cp.intvar(0, 1, shape=2, name="x")
        # MDD accepting exactly [0,0], node 'C' has no outgoing edges
        mdd = cp.MDD(x, transitions=[('A', 0, 'B'),
                                     ('A', 1, 'C'),
                                     ('B', 0, 'D')])

        # x=[1,0] ends in the dead end 'C' => MDD(x) is False => ~MDD(x) must be True.
        assert cp.Model([x[0] == 1, x[1] == 0, ~mdd]).solve()

        # Full reification: b == MDD(x), force b False with the rejected assignment.
        b = cp.boolvar(name="b")
        assert cp.Model([x[0] == 1, x[1] == 0, b == mdd, ~b]).solve()

        # All assignments except [0,0] are rejected
        assert cp.Model(mdd).solveAll() == 1
        assert cp.Model(~mdd).solveAll() == 3

    def test_mdd_expression_arg(self):
        x, y = cp.intvar(0, 1, shape=2, name=["x", "y"])
        # MDD accepting exactly [1,0], over an expression
        mdd = cp.MDD([x + 1, y], transitions=[('A', 1, 'B'),
                                              ('B', 0, 'C')])
        assert cp.Model(mdd).solveAll() == 1
        assert cp.Model(~mdd).solveAll() == 3


    def test_minimum(self):
        iv = cp.intvar(-8, 8, 3)
        constraints = [cp.Minimum(iv) + 9 == 8]
        model = cp.Model(constraints)
        assert model.solve()
        assert str(min(iv.value())) == '-1'

        _min, define = cp.Minimum(iv).decompose()
        model = cp.Model(_min == 4, define)

        assert model.solve()
        assert min(iv.value()) == 4
        assert cp.Minimum(iv).value() == 4


    def test_minimum_onearg(self):

        iv = cp.intvar(0, 10)
        for s, cls in cp.SolverLookup.base_solvers():
            print(s)
            if cls.supported():
                try:
                    assert cp.Model(cp.min([iv]) == 0).solve(solver=s)
                except (NotImplementedError, NotSupportedError):
                    pass

    def test_maximum(self):
        iv = cp.intvar(-8, 8, 3)
        constraints = [cp.Maximum(iv) + 9 <= 8]
        model = cp.Model(constraints)
        assert model.solve()
        assert max(iv.value()) <= -1

        _max, define = cp.Maximum(iv).decompose()
        model = cp.Model(_max == 4, define)

        assert model.solve()
        assert max(iv.value()) == 4
        assert cp.Maximum(iv).value() == 4

    def test_maximum_onearg(self):

        iv = cp.intvar(0, 10)
        for s, cls in cp.SolverLookup.base_solvers():
            print(s)
            if cls.supported():
                try:
                    assert cp.Model(cp.max([iv]) == 0).solve(solver=s)
                except (NotImplementedError, NotSupportedError):
                    pass

    def test_abs(self):
        from cpmpy.transformations.decompose_global import decompose_in_tree
        iv = cp.intvar(-8, 8, name="x")
        constraints = [cp.Abs(iv) + 9 <= 8]
        model = cp.Model(constraints)
        assert not model.solve()

        constraints = [cp.Abs(iv - 4) + 1 > 12]
        model = cp.Model(constraints)
        assert model.solve()
        assert cp.Model(decompose_in_tree(constraints)).solve()#test with decomposition

        _abs, define = cp.Abs(iv).decompose()
        model = cp.Model(_abs == 4, define)

        assert model.solve()
        assert iv.value() in [-4,4]
        assert _abs.value() == 4
        assert cp.Abs(iv).value() == 4
        assert model.solveAll() == 2

        pos = cp.intvar(0,8, name="x")
        constraints = [cp.Abs(pos) != 4]
        assert cp.Model(decompose_in_tree(constraints)).solveAll() == 8

        neg = cp.intvar(-8,0, name="x")
        constraints = [cp.Abs(neg) != 4]
        assert cp.Model(decompose_in_tree(constraints)).solveAll() == 8


    def test_element(self):
        # test 1-D
        iv = cp.intvar(-8, 8, 3, name="iv")
        idx = cp.intvar(-8, 8, name="idx")
        # test directly the constraint
        cons = cp.Element(iv,idx) == 8
        model = cp.Model(cons)
        assert model.solve()
        assert cons.value()
        assert iv.value()[idx.value()] == 8
        # test through __get_item__
        cons = iv[idx] == 8
        model = cp.Model(cons)
        assert model.solve()
        assert cons.value()
        assert iv.value()[idx.value()] == 8
        # test 2-D
        iv = cp.intvar(-8, 8, shape=(3, 3), name="iv")
        a,b = cp.intvar(0, 2, shape=2)
        cons = iv[a,b] == 8
        model = cp.Model(cons)
        assert model.solve()
        assert cons.value()
        assert iv.value()[a.value(), b.value()] == 8
        arr = cp.cpm_array([[1, 2, 3], [4, 5, 6]])
        cons = arr[a,b] == 1
        model = cp.Model(cons)
        assert model.solve()
        assert cons.value()
        assert arr[a.value(), b.value()] == 1
        # test optimization where 1 dim is index
        cons = iv[2, idx] == 8
        assert str(cons) == "[iv[2,0] iv[2,1] iv[2,2]][idx] == 8"
        cons = iv[idx, 2] == 8
        assert str(cons) == "[iv[0,2] iv[1,2] iv[2,2]][idx] == 8"

    def test_multid_1expr(self):

        x = cp.intvar(1,5, shape=(3,4,5),name="x")
        a,b = cp.intvar(0,2, shape=2, name=tuple("ab")) # idx is always safe

        expr = x[a,1,3]
        assert str(expr) == "[x[0,1,3] x[1,1,3] x[2,1,3]][a]"

        expr = x[1,a,3]
        assert str(expr) == "[x[1,0,3] x[1,1,3] x[1,2,3] x[1,3,3]][a]"

        expr = x[1,2,a]
        assert str(expr) == "[x[1,2,0] x[1,2,1] x[1,2,2] x[1,2,3] x[1,2,4]][a]"

    def test_multid_element(self):
        x = cp.intvar(1,9, shape=(3,4,5), name="x")
        a = cp.intvar(0,2, name="a")
        b = cp.intvar(0,3, name="b")
        c = cp.intvar(0,4, name="c")

        expr = x[a,b,c]
        assert isinstance(expr, cp.NDElement)
        cons = expr == 7
        model = cp.Model(cons)
        assert model.solve()
        assert cons.value()
        assert x.value()[a.value(), b.value(), c.value()] == 7

        expr = x[a,b,2]
        assert isinstance(expr, cp.NDElement)
        cons = expr == 4
        model = cp.Model(cons)
        assert model.solve()
        assert cons.value()
        assert x.value()[a.value(), b.value(), 2] == 4

    def test_element_onearg(self):

        iv = cp.intvar(0, 10)
        idx = cp.intvar(0,0)
        for s, cls in cp.SolverLookup.base_solvers():
            print(s)
            if cls.supported():
                try:
                    assert cp.Model(cp.Element([iv],idx) == 0).solve(solver=s)
                except (NotImplementedError, NotSupportedError):
                    pass

    def test_element_index_dom_mismatched(self):
        """
            Check transform of `[0,1,2][x in -1..1] == y in 1..5`
            Note the index variable has a lower bound *outside* the indexable range, and an upper bound inside AND lower than the indexable range upper bound
        """
        elem = cp.Element([0, 1, 2], cp.intvar(-1, 1, name="x"))
        constraint = elem <= cp.intvar(1, 5, name="y")
        decomposed = decompose_in_tree(no_partial_functions([constraint], safen_toplevel={"element"}))

        expected = {
            # safening constraints
            "((x >= 0) and (x <= 2)) -> ((IV0) == (x))",
            "((x < 0) or (x > 2)) -> (IV0 == 0)",
            "(x >= 0) and (x <= 2)",
            # actual decomposition
            '(IV0 == 0) -> (IV1 == 0)',
            '(IV0 == 1) -> (IV1 == 1)',
            '(IV0 == 2) -> (IV1 == 2)',
            '(IV1) <= (y)'
        }
        assert set(map(str, decomposed)) == expected

        # decomposition should safen
        val, decomp = elem.decompose()
        expected = {
            # actual decomposition
            '(x == 0) -> (IV2 == 0)',
            '(x == 1) -> (IV2 == 1)',
            'x >= 0', 'x < 3'
        }
        assert set(map(str, decomp)) == expected

        # also for linear decomp
        val, decomp = elem.decompose_linear()
        expected = {
            'x >= 0', 'x < 3'
        }
        assert set(map(str, decomp)) == expected
        assert str(val) == "sum([0, 1] * [x == 0, x == 1])"

    def test_multid_element_index_dom_mismatched(self):
        """
            NDElement with OOB index domains: safened per dimension before decompose.
            Toplevel `arr[a,b] == 3` only allows in-bounds index pairs.
        """
        arr = cp.cpm_array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        a = cp.intvar(0, 10, name="a")
        b = cp.intvar(-1, 1, name="b")
        y = cp.intvar(1, 5, name="y")
        decomposed = decompose_in_tree(no_partial_functions([cp.NDElement(arr, [a, b]) <= y], safen_toplevel={"nd_element"}))
        decomp = set(map(str, decomposed))
        assert {
            "((a >= 0) and (a <= 2)) -> ((IV0) == (a))",
            "((a < 0) or (a > 2)) -> (IV0 == 0)",
            "((b >= 0) and (b <= 2)) -> ((IV1) == (b))",
            "((b < 0) or (b > 2)) -> (IV1 == 0)",
            "(a >= 0) and (a <= 2)",
            "(b >= 0) and (b <= 2)",
        } <= decomp
        assert any(c.endswith("<= (y)") for c in decomp)

        arr = cp.cpm_array(np.full((3, 3), 3))
        a, b = cp.intvar(0, 10, shape=2, name=tuple("ab"))
        sols = set()
        n_sols = cp.Model(arr[a, b] == 3).solveAll(display=lambda: sols.add((a.value(), b.value())))
        assert n_sols == 9
        assert sols == {(i, j) for i in range(3) for j in range(3)}

    def test_modulo(self):

        x, z = cp.intvar(-2,2, shape=2, name=["x","z"])
        y = cp.intvar(1,5, name="y")
        vars = [x,y,z]

        constraint = [x % y  == z]
        decomp = decompose_in_tree(constraint)

        all_sols = set()
        lin_all_sols = set()
        count = cp.Model(constraint).solveAll(solver="ortools", display=lambda: all_sols.add(tuple(argvals(vars))))
        decomp_count = cp.Model(decomp).solveAll(solver="ortools", display=lambda: lin_all_sols.add(tuple(argvals(vars))))

        assert all_sols == lin_all_sols# same on decision vars
        assert count ==decomp_count# same on all vars

    def test_div(self):
        x, z = cp.intvar(-2, 2, shape=2, name=["x", "z"])
        y = cp.intvar(1, 5, name="y")
        vars = [x, y, z]

        constraint = [x // y == z]
        decomp = decompose_in_tree(constraint)

        all_sols = set()
        decomp_sols = set()
        count = cp.Model(constraint).solveAll(solver="ortools", display=lambda: all_sols.add(tuple(argvals(vars))))
        decomp_count = cp.Model(decomp).solveAll(solver="ortools",
                                                display=lambda: decomp_sols.add(tuple(argvals(vars))))

        assert all_sols == decomp_sols# same on decision vars
        assert count == decomp_count# same on all vars

    def test_xor(self, solver):
        bv = cp.boolvar(5)
        assert cp.Model(cp.Xor(bv)).solve(solver=solver)
        assert cp.Xor(bv).value()

    def test_xor_with_constants(self, solver):

        bvs = cp.boolvar(shape=3)

        cases =[bvs.tolist() + [True],
                bvs.tolist() + [True, True],
                bvs.tolist() + [True, True, True],
                bvs.tolist() + [False],
                bvs.tolist() + [False, True],
                [True]]

        for args in cases:
            expr = cp.Xor(args)
            model = cp.Model(expr)

            assert model.solve(solver=solver)
            assert expr.value()

            # also check with decomposition
            model = cp.Model(expr.decompose())
            assert model.solve(solver=solver)
            assert expr.value()

        # edge case with False constants
        assert not cp.Model(cp.Xor([False, False])).solve(solver=solver)
        assert not cp.Model(cp.Xor([False, False, False])).solve(solver=solver)
        assert cp.Model(cp.Xor([False, True, False])).solve(solver=solver)

    def test_ite_with_constants(self):
        x,y,z = cp.boolvar(shape=3)
        expr = cp.IfThenElse(True, y, z)
        assert cp.Model(expr).solve()
        assert expr.value()
        expr = cp.IfThenElse(False, y, z)
        assert cp.Model(expr).solve()

        expr = cp.IfThenElse(x, y, z)
        assert cp.Model(~expr).solve()
        assert not expr.value()
        x,y, z = x.value(), y.value(), z.value()
        assert (x and z) or (not x and y)



    def test_not_xor(self):
        bv = cp.boolvar(shape=5, name=tuple("abcde"))
        assert cp.Model(~cp.Xor(bv)).solve()
        assert not cp.Xor(bv).value()
        nbNotModels = cp.Model(~cp.Xor(bv)).solveAll(display=lambda_assert(lambda: not cp.Xor(bv).value()))
        nbModels = cp.Model(cp.Xor(bv)).solveAll(display=lambda_assert(lambda: cp.Xor(bv).value()))
        nbDecompModels = cp.Model(cp.Xor(bv).decompose()).solveAll(display=lambda_assert(lambda: cp.Xor(bv).value()))
        assert nbDecompModels == nbModels
        total = cp.Model(bv == bv).solveAll()
        assert str(total) == str(nbModels + nbNotModels)

    def test_minimax_python(self):
        from cpmpy import min,max
        iv = cp.intvar(1,9, 10)
        assert isinstance(min(iv), GlobalFunction)
        assert isinstance(max(iv), GlobalFunction)

    def test_minimax_cpm(self):
        iv = cp.intvar(1,9, 10)
        mi = cp.min(iv)
        ma = cp.max(iv)
        assert isinstance(mi, GlobalFunction)
        assert isinstance(ma, GlobalFunction)
        
        def solve_return(model):
            model.solve()
            return model.objective_value()
        assert  solve_return(cp.Model([], minimize=mi)) == 1
        assert  solve_return(cp.Model([], minimize=ma)) == 1
        assert  solve_return(cp.Model([], maximize=mi)) == 9
        assert  solve_return(cp.Model([], maximize=ma)) == 9

    def test_cumulative_deepcopy(self):
        import numpy
        m = cp.Model()
        start = cp.intvar(0, 10, 4, "start")
        duration = numpy.array([1, 2, 2, 1])
        end = start + duration
        demand = numpy.array([1, 1, 1, 1])
        capacity = 2
        m += cp.AllDifferent(start)
        m += cp.Cumulative(start, duration, end, demand, capacity)
        m2 = copy.deepcopy(m)  # should not throw an exception
        assert repr(m) == repr(m2)# should be True

    def test_cumulative_single_demand(self):
        import numpy
        m = cp.Model()
        start = cp.intvar(0, 10, 4, "start")
        duration = numpy.array([1, 2, 2, 1])
        end = start + duration
        demand = 1
        capacity = 1
        m += cp.Cumulative(start, duration, end, demand, capacity)
        assert m.solve()

    def test_cumulative_subexpr(self):
        start = cp.intvar(0,10, shape=3)
        cons = cp.Cumulative(start+start, [1,2,3], None, [1,2,3], 3)
        assert cp.Model(cons).solve() is True

    def test_cumulative_decomposition_capacity(self):
        import numpy as np

        # before merging #435 there was an issue with capacity constraint
        start = cp.intvar(0, 10, 4, "start")
        duration = [1, 2, 2, 1]
        end = cp.intvar(0, 10, shape=4, name="end")
        demand = 10 # tasks cannot be scheduled
        capacity = np.int64(5) # bug only happened with numpy ints
        cons = cp.Cumulative(start, duration, end, demand, capacity)
        assert not cp.Model(cons).solve()# this worked fine
        # also test decomposition
        assert not cp.Model(cons.decompose()).solve()# capacity was not taken into account and this failed

    def test_cumulative_zero_duration(self, solver):
        # Zero-duration tasks occupy no resource
        if solver == "pumpkin":
            pytest.skip("Bug in Pumpkin Cumulative, see test below")

        s = cp.intvar(0, 5, name="s")
        d = 0
        cons = cp.Cumulative([s], [d], demand=[2], capacity=1)

        assert cp.Model(cons).solve(solver=solver)
        assert cons.value() is True

        task, _ = cons.decompose(how="task")
        time, _ = cons.decompose(how="time")
        assert all(argval(q) for q in task)
        assert all(argval(q) for q in time)
        assert cp.Model(cons.decompose(how="task")).solve(solver=solver)
        assert cp.Model(cons.decompose(how="time")).solve(solver=solver)
    
    def test_cumulative_optional_zero_duration(self, solver):
         # Present, zero-duration tasks occupy no resource
        s = cp.intvar(0, 5, name="s")
        d = 0
        active = cp.boolvar(name="active")
        cons = cp.CumulativeOptional([s], [d], demand=[2], capacity=1, is_present=[active])

        assert cp.Model(cons, active == True).solve(solver=solver)
        assert cons.value() is True

        task, _ = cons.decompose(how="task")
        time, _ = cons.decompose(how="time")
        assert all(argval(q) for q in task)
        assert all(argval(q) for q in time)
        assert cp.Model(cons.decompose(how="task"), active == True).solve(solver=solver)
        assert cp.Model(cons.decompose(how="time"), active == True).solve(solver=solver)

    def test_cumulative_optional_negative_duration(self, solver):
        if solver == "pysdd":
            pytest.skip("pysdd does not support integer variables")
        if solver == "rc2":
            pytest.skip("rc2 only supports optimization")

        # a present task can not have a negative duration, an absent task can
        start = cp.intvar(0,5, shape=2, name="start")
        dur = cp.intvar(-2,2, shape=2, name="dur")
        end = cp.intvar(-2,7, shape=2, name="end")
        is_present = cp.boolvar(shape=2, name="is_present")
        for cons in [cp.CumulativeOptional(start, dur, demand=1, capacity=1, is_present=is_present),
                     cp.CumulativeOptional(start, dur, end, demand=1, capacity=1, is_present=is_present)]:
            for c in [cons, cp.all(cons.decompose(how="task")[0]), cp.all(cons.decompose(how="time")[0])]:
                assert not cp.Model(c, dur[0] == -1, is_present[0]).solve(solver=solver)
                assert cp.Model(c, dur[0] == -1, ~is_present[0]).solve(solver=solver)

    def test_reservoir_value(self):
        start = cp.intvar(0, 5, shape=3, name="start")
        cons = cp.Reservoir(start, [2, -1, -3], -3, 2)

        # +2, then -1, then -3: levels 2, 1, -2
        for var, val in zip(start, [0, 1, 2]):
            var._value = val
        assert cons.value() is True

        # -3 first: level -3, then -1 makes -4, then +2 makes -2. -4 is below the minimum
        for var, val in zip(start, [2, 1, 0]):
            var._value = val
        assert cons.value() is False

        # -1 first, then -3, then +2: level -1, -4, -2
        for var, val in zip(start, [2, 0, 1]):
            var._value = val
        assert cons.value() is False

        # simultaneous events are applied together: +2 and -2 net to 0
        same = cp.Reservoir(start[:2], [2, -2], 0, 0)
        start[0]._value = start[1]._value = 3
        assert same.value() is True

        pytest.raises(ValueError, cp.Reservoir, [], [], -1, 4)
        pytest.raises(TypeError, cp.Reservoir, 1, [1], -1, 1)
        pytest.raises(TypeError, cp.Reservoir, [1], 1, -1, 1)
        pytest.raises(ValueError, cp.Reservoir, [1, 2], [1], -1, 1)
        # capacity bounds must include the initial level 0
        pytest.raises(ValueError, cp.Reservoir, [1], [1], 1, 2)
        pytest.raises(ValueError, cp.Reservoir, [1], [1], -2, -1)
        pytest.raises(ValueError, cp.Reservoir, [1], [1], 1, -1)
        # capacities and demands must be integer constants, not expressions
        capa = cp.intvar(-2, 2, name="capa")
        pytest.raises(TypeError, cp.Reservoir, [1], [1], capa, 2)
        pytest.raises(TypeError, cp.Reservoir, [1], [1], -1, capa)
        pytest.raises(TypeError, cp.Reservoir, [1], [cp.intvar(-1, 1)], -1, 1)
        pytest.raises(ValueError, lambda: cons.decompose(how="nope"))

    def test_reservoir(self, solver):
        start = cp.intvar(0, 3, shape=2, name="start")
        cons = cp.Reservoir(start, [2, -3], -3, 2)

        assert cp.Model(cons).solve(solver=solver)
        assert cons.value() is True

        # a single withdrawal of 4 cannot fit in [-1, 2]
        tight = cp.Reservoir(start[:1], [4], -1, 2)
        assert cp.Model(tight).solve(solver=solver) is False
        assert cp.Model(tight.decompose(how="time")).solve(solver=solver) is False
        assert cp.Model(tight.decompose(how="task")).solve(solver=solver) is False

        # emptying before filling drops the level below 0
        ordered = cp.Reservoir(start, [2, -2], 0, 2)
        assert cp.Model(ordered, start[1] < start[0]).solve(solver=solver) is False
        assert cp.Model(ordered, start[0] <= start[1]).solve(solver=solver)
        assert ordered.value() is True

        # same start time: the intermediate level is not checked
        together = cp.Reservoir(start, [3, -3], 0, 0)
        assert cp.Model(together, start[0] == start[1]).solve(solver=solver)
        assert together.value() is True
        assert cp.Model(together, start[0] < start[1]).solve(solver=solver) is False

        # reified: the reservoir itself is unsatisfiable, so the Boolean is false
        b = cp.boolvar(name="b")
        reif = cp.Reservoir([start[0]], [5], -1, 1)
        assert cp.Model(b == reif).solve(solver=solver)
        assert b.value() is False
        assert reif.value() is False

    def test_reservoir_optional_value(self):
        start = cp.intvar(0, 5, shape=2, name="start")
        present = cp.boolvar(shape=2, name="present")
        cons = cp.ReservoirOptional(start, [3, -1], -1, 2, present)

        # only the withdrawal happens
        start[0]._value, start[1]._value = 0, 1
        present[0]._value, present[1]._value = False, True
        assert cons.value() is True

        # both present at the same time: 3 and -1 net to 2
        start[0]._value = start[1]._value = 0
        present[0]._value = present[1]._value = True
        assert cons.value() is True

        # +3 alone exceeds the maximum
        present[1]._value = False
        assert cons.value() is False

        pytest.raises(ValueError, cp.ReservoirOptional, [], [], -1, 1, [])
        pytest.raises(TypeError, cp.ReservoirOptional, [1], [1], -1, 1, True)
        pytest.raises(ValueError, cp.ReservoirOptional, [1, 2], [1], -1, 1, [True])
        # capacity bounds must include the initial level 0
        pytest.raises(ValueError, cp.ReservoirOptional, [1], [1], 1, 2, [True])
        pytest.raises(ValueError, cp.ReservoirOptional, [1], [1], -2, -1, [True])
        pytest.raises(ValueError, cp.ReservoirOptional, [1], [1], 1, -1, [True])
        # capacities and demands must be integer constants, not expressions
        capa = cp.intvar(-2, 2, name="capa")
        pytest.raises(TypeError, cp.ReservoirOptional, [1], [1], capa, 2, [True])
        pytest.raises(TypeError, cp.ReservoirOptional, [1], [1], -1, capa, [True])
        pytest.raises(TypeError, cp.ReservoirOptional, [1], [cp.intvar(-1, 1)], -1, 1, [True])

    def test_reservoir_optional(self, solver):
        start = cp.intvar(0, 3, shape=2, name="start")
        present = cp.boolvar(shape=2, name="present")
        # a demand of 4 never fits, so that event has to be absent
        cons = cp.ReservoirOptional(start, [4, -1], -1, 2, present)

        assert cp.Model(cons).solve(solver=solver)
        assert cons.value() is True
        assert present[0].value() is False

        assert cp.Model(cons, present[0]).solve(solver=solver) is False
        assert cp.Model(cons.decompose(how="time"), present[0]).solve(solver=solver) is False
        assert cp.Model(cons.decompose(how="task"), present[0]).solve(solver=solver) is False

        # an absent withdrawal is ignored; a present one before the refill is not
        ordered = cp.ReservoirOptional(start, [2, -2], 0, 2, present)
        assert cp.Model(ordered, present[1], ~present[0]).solve(solver=solver) is False
        assert cp.Model(ordered, present[0], present[1], start[0] <= start[1]).solve(solver=solver)
        assert ordered.value() is True
        assert cp.Model(ordered.decompose(how="time"), present[0], present[1], start[0] <= start[1]).solve(solver=solver)
        assert cp.Model(ordered.decompose(how="task"), present[0], present[1], start[0] <= start[1]).solve(solver=solver)

        # constant presence, including an event that is fixed absent
        fixed = cp.ReservoirOptional(start, [4, -1], -1, 2, [False, True])
        assert cp.Model(fixed).solve(solver=solver)
        assert fixed.value() is True
        assert cp.Model(cp.ReservoirOptional(start, [4, -1], -1, 2, [True, True])).solve(solver=solver) is False

    @pytest.mark.xfail(reason="Bug in Pumpkin Cumulative, issue at: https://github.com/ConSol-Lab/Pumpkin/issues/577")
    def test_cumulative_zero_duration_pumpkin(self):
        if not cp.SolverLookup.lookup("pumpkin").supported():
            pytest.skip("Pumpkin not installed")

        s = cp.intvar(0, 5, name="s")
        d = 0
        cons = cp.Cumulative([s], [d], demand=[2], capacity=1)

        assert cp.Model([cons, s == 0]).solve(solver="pumpkin")
        assert cons.value() is True

    def test_cumulative_nested_expressions(self):
        import numpy as np

        # before merging #435 there was an issue with capacity constraint
        start = cp.intvar(0, 10, 4, "start")
        duration = [1, 2, 2, 1]
        end = start + duration
        demand = 10 # tasks cannot be scheduled
        capacity = np.int64(5) # bug only happened with numpy ints
        cons = cp.Cumulative(start, duration, end, demand, capacity)
        assert not cp.Model(cons).solve()# this worked fine
        # also test decomposition
        assert not cp.Model(cons.decompose()).solve()# capacity was not taken into account and this failed

    @pytest.mark.skipif(not CPM_minizinc.supported(),
                        reason="Minizinc not installed")
    def test_cumulative_single_task_mzn(self):
        start = cp.intvar(0, 10, name="start")
        dur = 5
        end = cp.intvar(0, 10, name="end")
        demand = 2
        capacity = 10

        m = cp.Model()
        m += cp.Cumulative([start],[dur], [end],[demand], capacity)

        assert m.solve(solver="ortools")
        assert m.solve(solver="minizinc")

    @pytest.mark.skipif(not CPM_minizinc.supported(),
                        reason="Minizinc not installed")
    def test_cumulative_nested(self):
        start = cp.intvar(0, 10, name="start", shape=3)
        dur = [5,5,5]
        end = cp.intvar(0, 10, name="end", shape=3)
        demand = [5,5,9]
        capacity = 10
        bv = cp.boolvar()

        cons = cp.Cumulative(start, dur, end, demand, capacity)

        m = cp.Model(bv.implies(cons), start + dur != end)

        assert m.solve(solver="ortools")
        assert m.solve(solver="minizinc")

    @pytest.mark.skipif(not CPM_minizinc.supported(),
                        reason="Minizinc not installed")
    def test_negative_table_minizinc(self):
        """Test negative_table constraint with minizinc solver"""
        iv = cp.intvar(-8, 8, 3)

        # Test basic negative_table
        constraints = [cp.NegativeTable([iv[0], iv[1], iv[2]], [(5, 2, 2)])]
        model = cp.Model(constraints)
        assert model.solve(solver="minizinc")
        # Verify the solution doesn't match the forbidden tuple
        assert (iv[0].value(), iv[1].value(), iv[2].value()) != (5, 2, 2)

        # Test with multiple forbidden tuples
        constraints = [cp.NegativeTable(iv, [[10, 8, 2], [5, 2, 2]])]
        model = cp.Model(constraints)
        assert model.solve(solver="minizinc")
        sol = tuple(iv.value())
        assert sol not in [(10, 8, 2), (5, 2, 2)]

        # Test that negative_table and table are contradictory when they have the same tuples
        constraints = [cp.NegativeTable(iv, [[10, 8, 2], [5, 9, 2]]), 
                       cp.Table(iv, [[10, 8, 2], [5, 9, 2]])]
        model = cp.Model(constraints)
        assert not model.solve(solver="minizinc")

    @pytest.mark.skipif(not CPM_minizinc.supported(),
                        reason="Minizinc not installed")
    def test_mdd_minizinc(self):
        """Test native mdd global constraint with minizinc solver"""
        x = cp.intvar(0, 3, shape=3)
        transitions = [("src", 0, "a1"), ("src", 1, "b1"), ("src", 2, "c1"), ("a1", 1, "a2"), ("b1", 1, "b2"), ("c1", 2, "c2"),
                       ("a2", 0, "snk"), ("b2", 0, "snk"), ("c2", 0, "snk")]
        solutions = {(0, 1, 0), (1, 1, 0), (2, 2, 0)}

        mdd = cp.MDD(x, transitions, start="src")
        sols = set()
        num = cp.Model(mdd).solveAll(solver="minizinc", display=lambda: sols.add(tuple(argvals(x))))
        assert sols == solutions
        assert num == len(solutions)


    def test_cumulative_no_np(self):
        start = cp.intvar(0, 10, 4, "start")
        duration = (1, 2, 2, 1) # smt weird such as a tuple
        end = [cp.intvar(0,20, name=f"end[{i}]") for i in range(4)] # force smt weird
        demand = 1
        capacity = 1
        cons = cp.Cumulative(start, duration, end, demand, capacity)
        assert cp.Model(cons).solve()
        assert cons.value()
        # also test decomposition
        assert cp.Model(cons.decompose()).solve()
        assert cons.value()

    def test_cumulative_no_np2(self):
        start = cp.intvar(0, 10, 4, "start")
        duration = (1, 2, 2, 1) # smt weird such as a tuple
        end = [cp.intvar(0,20, name=f"end[{i}]") for i in range(4)] # force smt weird
        demand = [1,1,1,1]
        capacity = 1
        cons = cp.Cumulative(start, duration, end, demand, capacity)
        assert cp.Model(cons).solve()
        assert cons.value()
        # also test decomposition
        assert cp.Model(cons.decompose()).solve()
        assert cons.value()

    def test_cumulative_negative_dur(self):
        start = cp.intvar(0,10,shape=3, name="start")
        dur = cp.intvar(-5,-1, shape=3, name="dur")
        end = cp.intvar(-5,10, shape=3, name="end")
        bv = cp.boolvar()

        expr = cp.Cumulative(start, dur, end, 1, 5)
        assert not cp.Model(expr).solve()
        assert cp.Model(bv == expr).solve()
        assert not bv.value()

    def test_cumulative_var_duration_no_end(self):
        # regression: OR-Tools interval construction used self.csemap (missing) when
        # duration is variable and end is not provided
        start = cp.intvar(0, 10, shape=3, name="start")
        duration = cp.intvar(1, 5, shape=3, name="dur")
        demand = [1, 2, 1]
        capacity = 3
        cons = cp.Cumulative(start=start, duration=duration, demand=demand, capacity=capacity)
        assert cp.Model(cons).solve(solver="ortools")
        assert cons.value()

    def test_no_overlap_var_duration_no_end(self):
        # same OR-Tools path as Cumulative for variable-sized intervals without end
        start = cp.intvar(0, 10, shape=3, name="start")
        duration = cp.intvar(1, 4, shape=3, name="dur")
        cons = cp.NoOverlap(start, duration)
        assert cp.Model(cons).solve(solver="ortools")
        assert cons.value()

    @pytest.mark.usefixtures("solver")
    def test_optional_cumulative(self, solver):
        if solver == "pysdd":
            pytest.skip(f"{solver} does not support integer variables")
        if solver == "rc2":
            pytest.skip(f"{solver} only supports optimization problems")

        start = cp.intvar(0, 10, shape=4, name="start")
        duration = [1, 4, 3, 2]
        end = cp.intvar(0, 10, shape=4, name="end")
        demand = [11, 4, 8, 7]
        is_present = cp.boolvar(shape=4)
        capacity = 10
        expr = cp.CumulativeOptional(start, duration, end, demand, capacity, is_present)
        assert cp.Model(expr).solve(solver=solver)
        assert expr.value()
        assert is_present[0].value() is False, "Task 0 cannot be scheduled as it exceeds the capacity"
        # also test decomposition
        assert cp.Model(expr.decompose()).solve(solver=solver)
        assert expr.value()
        assert is_present[0].value() is False, "Task 0 cannot be scheduled as it exceeds the capacity"

        # also test without end times
        expr = cp.CumulativeOptional(start, duration, demand=demand, capacity=capacity, is_present=is_present)
        assert cp.Model(expr).solve(solver=solver)
        assert expr.value()
        assert is_present[0].value() is False, "Task 0 cannot be scheduled as it exceeds the capacity"

        # absent tasks consume none of the resource, so they can overlap freely
        expr = cp.CumulativeOptional(start, duration, end, demand, capacity, [False, True, False, False])
        assert cp.Model(expr, cp.all(start == start[0])).solve(solver=solver)
        assert expr.value()

        # weird cases, allow negative duration or demand when task is not present
        expr = cp.CumulativeOptional(start, [1,4,3,-2], end, demand, capacity, [False, True, True, False])
        assert cp.Model(expr).solve(solver=solver)
        assert cp.Model(expr.decompose()).solve(solver=solver)

        expr = cp.CumulativeOptional(start, [1,4,3,-2], end, demand, capacity, [False, True, True, True])
        assert cp.Model(expr).solve(solver=solver) is False
        assert cp.Model(expr.decompose()).solve(solver=solver) is False

        expr = cp.CumulativeOptional(start, duration, end, [11,4,8,-7], capacity, [False, True, True, False])
        assert cp.Model(expr).solve(solver=solver)
        assert cp.Model(expr.decompose()).solve(solver=solver)

        expr = cp.CumulativeOptional(start, duration, end, [11,4,8,-7], capacity, [False, True, True, True])
        assert cp.Model(expr).solve(solver=solver) is False
        assert cp.Model(expr.decompose()).solve(solver=solver) is False


    @pytest.mark.usefixtures("solver")
    def test_optional_no_overlap(self, solver):
        if solver == "pysdd":
            pytest.skip(f"{solver} does not support integer variables")
        if solver == "rc2":
            pytest.skip(f"{solver} only supports optimization problems")

        start = cp.intvar(0, 10, shape=4, name="start")
        duration = [1, 4, 6, 2]
        end = cp.intvar(0, 10, shape=4, name="end")
        is_present = cp.boolvar(shape=4)
        expr = cp.NoOverlapOptional(start, duration, end, is_present)
        assert cp.Model(expr, cp.any(is_present)).solve(solver=solver)
        assert expr.value()
        assert not all(is_present.value()), "Not all tasks can be scheduled without overlapping, given the domains"
        # also test decomposition
        assert cp.Model(expr.decompose(), cp.any(is_present)).solve(solver=solver)
        assert expr.value()
        assert not all(is_present.value()), "Not all tasks can be scheduled without overlapping, given the domains"

        # also test without end times
        expr = cp.NoOverlapOptional(start, duration, is_present=is_present)
        assert cp.Model(expr, cp.any(is_present)).solve(solver=solver)
        assert expr.value()
        assert not all(is_present.value()), "Not all tasks can be scheduled without overlapping, given the domains"

        # absent tasks do not have to be scheduled, so they can overlap freely
        expr = cp.NoOverlapOptional(start, duration, end, [False, True, False, False])
        assert cp.Model(expr, cp.all(start == start[0])).solve(solver=solver)
        assert expr.value()

        # test large task
        start = cp.intvar(0, 10, shape=4, name="start")
        duration = [20,30,40,50]
        end = cp.intvar(0, 10, shape=4, name="end")
        is_present = cp.boolvar(shape=4)
        expr = cp.NoOverlapOptional(start, duration, end, is_present)
        assert cp.Model(expr, cp.any(is_present)).solve(solver=solver) is False


    def test_ite(self):
        x = cp.intvar(0, 5, shape=3, name="x")
        iter = cp.IfThenElse(x[0] > 2, x[1] > x[2], x[1] == x[2])
        constraints = [iter]
        assert cp.Model(constraints).solve()

        constraints = [iter, x == [0, 4, 4]]
        assert cp.Model(constraints).solve()

        constraints = [iter, x == [4, 4, 3]]
        assert cp.Model(constraints).solve()

        constraints = [iter, x == [4, 4, 4]]
        assert not cp.Model(constraints).solve()

        constraints = [iter, x == [1, 3, 2]]
        assert not cp.Model(constraints).solve()

    def test_global_cardinality_count(self):
        iv = cp.intvar(-8, 8, shape=5)
        occ = cp.intvar(0, len(iv), shape=3)
        val = [1, 4, 5]
        assert cp.Model([cp.GlobalCardinalityCount(iv, val, occ), cp.AllDifferent(val)]).solve()
        assert cp.GlobalCardinalityCount(iv, val, occ).value()
        assert all(cp.Count(iv, val[i]).value() == occ[i].value() for i in range(len(val)))
        val = [1, 4, 5]
        assert cp.Model([cp.GlobalCardinalityCount(iv, val, occ)]).solve()
        assert cp.GlobalCardinalityCount(iv, val, occ).value()
        assert all(cp.Count(iv, val[i]).value() == occ[i].value() for i in range(len(val)))
        occ = [2, 3, 0]
        assert cp.Model([cp.GlobalCardinalityCount(iv, val, occ)]).solve()
        assert cp.GlobalCardinalityCount(iv, val, occ).value()
        assert all(cp.Count(iv, val[i]).value() == occ[i] for i in range(len(val)))
        assert cp.GlobalCardinalityCount([iv[0],iv[2],iv[1],iv[4],iv[3]], val, occ).value()

    def test_not_global_cardinality_count(self):
        iv = cp.intvar(-8, 8, shape=5)
        val = [0,1,2]
        occ = cp.intvar(0, len(iv), shape=3)
        assert cp.Model([~cp.GlobalCardinalityCount(iv, val, occ), cp.AllDifferent(val)]).solve()
        assert not cp.GlobalCardinalityCount(iv, val, occ).value()
        assert not all(cp.Count(iv, val[i]).value() == occ[i].value() for i in range(len(val)))
        val = [1, 4, 5]
        assert cp.Model([~cp.GlobalCardinalityCount(iv, val, occ)]).solve()
        assert not cp.GlobalCardinalityCount(iv, val, occ).value()
        assert not all(cp.Count(iv, val[i]).value() == occ[i].value() for i in range(len(val)))
        occ = [2, 3, 0]
        assert cp.Model([~cp.GlobalCardinalityCount(iv, val, occ)]).solve()
        assert not cp.GlobalCardinalityCount(iv, val, occ).value()
        assert not all(cp.Count(iv, val[i]).value() == occ[i] for i in range(len(val)))
        assert not cp.GlobalCardinalityCount([iv[0],iv[2],iv[1],iv[4],iv[3]], val, occ).value()

    def test_gcc_onearg(self):
        iv = cp.intvar(0, 10)
        for s, cls in cp.SolverLookup.base_solvers():
            if cls.supported():
                try:
                    assert cp.Model(cp.GlobalCardinalityCount([iv], [3],[1])).solve(solver=s)
                except (NotImplementedError, NotSupportedError):
                    pass

    def test_count(self):
        iv = cp.intvar(-8, 8, shape=3)
        assert cp.Model([iv[0] == 0, iv[1] != 1, iv[2] != 2, cp.Count(iv, 0) == 3]).solve()
        assert str(iv.value()) =='[0 0 0]'
        x = cp.intvar(-8,8)
        y = cp.intvar(0,5)
        assert cp.Model(cp.Count(iv, x) == y).solve()
        assert str(cp.Count(iv, x).value()) == str(y.value())

        assert cp.Model(cp.Count(iv, x) != y).solve()
        assert cp.Model(cp.Count(iv, x) >= y).solve()
        assert cp.Model(cp.Count(iv, x) <= y).solve()
        assert cp.Model(cp.Count(iv, x) < y).solve()
        assert cp.Model(cp.Count(iv, x) > y).solve()

        assert cp.Model(cp.Count([iv[0],iv[2],iv[1]], x) > y).solve()

    def test_count_onearg(self):

        iv = cp.intvar(0, 10)
        for s, cls in cp.SolverLookup.base_solvers():
            print(s)
            if cls.supported():
                try:
                    assert cp.Model(cp.Count([iv], 1) == 0).solve(solver=s)
                except (NotImplementedError, NotSupportedError):
                    pass

    def test_nvalue(self):

        iv = cp.intvar(-8, 8, shape=3)
        cnt = cp.intvar(0,10)

        assert not cp.Model(cp.all(iv == 1), cp.NValue(iv) > 1).solve()
        assert cp.Model(cp.all(iv == 1), cp.NValue(iv) > cnt).solve()
        assert len(set(iv.value())) > cnt.value()

        assert cp.Model(cp.NValue(iv) != cnt).solve()
        assert cp.Model(cp.NValue(iv) >= cnt).solve()
        assert cp.Model(cp.NValue(iv) <= cnt).solve()
        assert cp.Model(cp.NValue(iv) < cnt).solve()
        assert cp.Model(cp.NValue(iv) > cnt).solve()

        # test nested
        bv = cp.boolvar()
        cons = bv == (cp.NValue(iv) <= 2)

        def check_true():
            assert cons.value()
        cp.Model(cons).solveAll(display=check_true)

        # test not contiguous
        iv = cp.intvar(0, 10, shape=(3, 3))
        assert cp.Model([cp.NValue(i) == 3 for i in iv.T]).solve()
        
    def test_nvalue_except(self):

        iv = cp.intvar(-8, 8, shape=3)
        cnt = cp.intvar(0, 10)


        assert not cp.Model(cp.all(iv == 1), cp.NValueExcept(iv, 6) > 1).solve()
        assert cp.Model(cp.NValueExcept(iv, 10) > 1).solve()
        assert cp.Model(cp.all(iv == 1), cp.NValueExcept(iv, 1) == 0).solve()
        assert cp.Model(cp.all(iv == 1), cp.NValueExcept(iv, 6) > cnt).solve()
        assert len(set(iv.value())) > cnt.value()

        val = 6
        assert cp.Model(cp.NValueExcept(iv, val) != cnt).solve()
        assert cp.Model(cp.NValueExcept(iv, val) >= cnt).solve()
        assert cp.Model(cp.NValueExcept(iv, val) <= cnt).solve()
        assert cp.Model(cp.NValueExcept(iv, val) < cnt).solve()
        assert cp.Model(cp.NValueExcept(iv, val) > cnt).solve()

        # test nested
        bv = cp.boolvar()
        cons = bv == (cp.NValueExcept(iv, val) <= 2)

        def check_true():
            assert cons.value()

        cp.Model(cons).solveAll(display=check_true)

        # test not contiguous
        iv = cp.intvar(0, 10, shape=(3, 3))
        assert cp.Model([cp.NValueExcept(i, val) == 3 for i in iv.T]).solve()

    @pytest.mark.parametrize("make_expr, expected, optimum", [
        (lambda x: cp.Count(x, 1), 4, 6),
        (lambda x: cp.Among(x, [1, 2]), 5, 6),
        (lambda x: cp.NValue(x), 3, 4),
        (lambda x: cp.NValueExcept(x, 0), 2, 3),
    ], ids=["count", "among", "nvalue", "nvalue_except"])
    def test_multidim_count_functions(self, make_expr, expected, optimum):
        # https://github.com/CPMpy/cpmpy/issues/1109
        x = cp.intvar(0, 3, shape=(2, 3), name="x")
        expr = make_expr(x)
        assert expr.get_bounds()[1] == 6

        assert cp.Model(x == [[1, 1, 2], [1, 0, 1]]).solve()
        assert expr.value() == expected
        assert expr.value() == make_expr(x.flatten()).value()

        # as constraint and as objective
        assert cp.Model(expr == expected).solve()
        assert expr.value() == expected
        m = cp.Model(maximize=expr)
        assert m.solve()
        assert m.objective_value() == optimum


    @pytest.mark.skipif(not CPM_minizinc.supported(),
                        reason="Minizinc not installed")
    def test_nvalue_minizinc(self):
        iv = cp.intvar(-8, 8, shape=3)
        cnt = cp.intvar(0, 10)

        assert not cp.Model(cp.all(iv == 1), cp.NValue(iv) > 1).solve('minizinc')
        assert cp.Model(cp.all(iv == 1), cp.NValue(iv) > cnt).solve('minizinc')
        assert len(set(iv.value())) > cnt.value()

        assert cp.Model(cp.NValue(iv) != cnt).solve('minizinc')
        assert cp.Model(cp.NValue(iv) >= cnt).solve('minizinc')
        assert cp.Model(cp.NValue(iv) <= cnt).solve('minizinc')
        assert cp.Model(cp.NValue(iv) < cnt).solve('minizinc')
        assert cp.Model(cp.NValue(iv) > cnt).solve('minizinc')

        # test nested
        bv = cp.boolvar()
        cons = bv == (cp.NValue(iv) <= 2)

        def check_true():
            assert cons.value()

        cp.Model(cons).solveAll(solver='minizinc')


    def test_precedence(self):
        iv = cp.intvar(0,5, shape=6, name="x")

        cons = cp.Precedence(iv, [0,2,1])
        assert cp.Model([cons, iv == [5,0,2,0,0,1]]).solve()
        assert cons.value()
        assert cp.Model([cons, iv == [0,0,0,0,0,0]]).solve()
        assert cons.value()
        assert not cp.Model([cons, iv == [0,1,2,0,0,0]]).solve()

        cons = cp.Precedence([iv[0], iv[1], 4], [0, 1, 2]) # python list in stead of cpm_array
        assert cp.Model([cons]).solve()

        # Check bug fix pull request #742
        # - ensure first constraint from paper is satisfied
        cons = cp.Precedence(iv, [0, 1, 2])
        assert not cp.Model([cons, (iv[0] == 1) | (iv[0] == 2)]).solve()


    def test_no_overlap(self):
        start = cp.intvar(0,5, shape=3)
        end = cp.intvar(0,5, shape=3)
        cons = cp.NoOverlap(start, [2,1,1], end)
        assert cp.Model(cons).solve()
        assert cons.value()
        assert cp.Model(cons.decompose()).solve()
        assert cons.value()

        def check_val():
            assert cons.value() is False

        cp.Model(~cons).solveAll(display=check_val)

    def test_no_overlap_zero_duration(self, solver):
        if solver == "pysdd":
            pytest.skip("pysdd does not support integer variables")
        if solver == "rc2":
            pytest.skip("rc2 only supports optimization")

        # a zero-duration task occupies no time, so it never overlaps another task
        start = cp.intvar(0,5, shape=3, name="start")
        start_val = [1,0,5]  # task 0 has duration 0 and starts in the middle of task 1
        dur = [0,5,3]
        cons = cp.NoOverlap(start, dur)

        assert cp.Model(cons, start == start_val).solve(solver=solver)
        assert cons.value() is True
        assert cp.Model(cons.decompose(), start == start_val).solve(solver=solver)
        # NoOverlap has the same semantics as Cumulative with demand and capacity equal to 1
        assert cp.Model(cp.Cumulative(start, dur, demand=1, capacity=1), start == start_val).solve(solver=solver)

    def test_no_overlap_zero_duration_var(self, solver):
        if solver == "pysdd":
            pytest.skip("pysdd does not support integer variables")
        if solver == "rc2":
            pytest.skip("rc2 only supports optimization")
        if solver == "pumpkin":
            pytest.skip(f"Pumpkin does not support variables as duration")

        # same, but now 0 is only in the domain of the duration variables
        start = cp.intvar(0,5, shape=3, name="start")
        dur = cp.intvar(0,5, shape=3, name="dur")
        cons = cp.NoOverlap(start, dur)

        assert cp.Model(cons, start == [1,0,5], dur == [0,5,3]).solve(solver=solver)
        assert cons.value() is True
        assert cp.Model(cons, start == [1,0,2], dur == [0,5,3]).solve(solver=solver) is False

    def test_no_overlap_optional_zero_duration(self, solver):
        if solver == "pysdd":
            pytest.skip("pysdd does not support integer variables")
        if solver == "rc2":
            pytest.skip("rc2 only supports optimization")

        # a present task with zero duration occupies no time either
        start = cp.intvar(0,5, shape=3, name="start")
        start_val = [1,0,5]  # task 0 has duration 0 and starts in the middle of task 1
        dur = [0,5,3]
        is_present = cp.boolvar(shape=3, name="is_present")
        cons = cp.NoOverlapOptional(start, dur, is_present=is_present)

        assert cp.Model(cons, start == start_val, cp.all(is_present)).solve(solver=solver)
        assert cons.value() is True
        assert cp.Model(cons.decompose(), start == start_val, cp.all(is_present)).solve(solver=solver)
        # NoOverlapOptional has the same semantics as CumulativeOptional with demand and capacity equal to 1
        assert cp.Model(cp.CumulativeOptional(start, dur, demand=1, capacity=1, is_present=is_present),
                        start == start_val, cp.all(is_present)).solve(solver=solver)

    def test_no_overlap_optional_zero_duration_var(self, solver):
        if solver == "pysdd":
            pytest.skip("pysdd does not support integer variables")
        if solver == "rc2":
            pytest.skip("rc2 only supports optimization")
        if solver == "pumpkin":
            pytest.skip("Pumpkin does not support variables as duration")

        # same, but now 0 is only in the domain of the duration variables
        start = cp.intvar(0,5, shape=3, name="start")
        dur = cp.intvar(0,5, shape=3, name="dur")
        is_present = cp.boolvar(shape=3, name="is_present")
        cons = cp.NoOverlapOptional(start, dur, is_present=is_present)

        assert cp.Model(cons, start == [1,0,5], dur == [0,5,3], is_present == [True, True, True]).solve(solver=solver)
        assert cons.value() is True
        assert cp.Model(cons, start == [1,0,2], dur == [0,5,3], is_present == [True, True, True]).solve(solver=solver) is False

    def test_no_overlap_optional_negative_duration(self, solver):
        if solver == "pysdd":
            pytest.skip("pysdd does not support integer variables")
        if solver == "rc2":
            pytest.skip("rc2 only supports optimization")

        # a present task can not have a negative duration, an absent task can
        start = cp.intvar(0,5, shape=2, name="start")
        dur = cp.intvar(-2,2, shape=2, name="dur")
        end = cp.intvar(-2,7, shape=2, name="end")
        is_present = cp.boolvar(shape=2, name="is_present")
        for cons in [cp.NoOverlapOptional(start, dur, is_present=is_present), cp.NoOverlapOptional(start, dur, end, is_present)]:
            for c in [cons, cp.all(cons.decompose()[0])]:
                assert not cp.Model(c, dur[0] == -1, is_present[0]).solve(solver=solver)
                assert cp.Model(c, dur[0] == -1, ~is_present[0]).solve(solver=solver)



class TestBounds:
    def test_bounds_minimum(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        z = cp.intvar(1, 9)
        expr = cp.Minimum([x,y,z])
        lb,ub = expr.get_bounds()
        assert lb ==-8
        assert ub ==-1
        assert not cp.Model(expr<lb).solve()
        assert not cp.Model(expr>ub).solve()


    def test_bounds_maximum(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        z = cp.intvar(1, 9)
        expr = cp.Maximum([x,y,z])
        lb,ub = expr.get_bounds()
        assert lb ==1
        assert ub ==9
        assert not cp.Model(expr<lb).solve()
        assert not cp.Model(expr>ub).solve()

    def test_bounds_abs(self):
        x = cp.intvar(-8, 5)
        y = cp.intvar(-7, -2)
        z = cp.intvar(1, 9)
        for var,test_lb,test_ub in [(x,0,8),(y,2,7),(z,1,9)]:
            lb, ub = cp.Abs(var).get_bounds()
            assert test_lb ==lb
            assert test_ub ==ub

    def test_bounds_div(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7,-1)
        z = cp.intvar(3,9)
        op1 = cp.Division(x,y)
        lb1,ub1 = op1.get_bounds()
        assert lb1 ==-8
        assert ub1 ==8
        op2 = cp.Division(x,z)
        lb2,ub2 = op2.get_bounds()
        assert lb2 ==-2
        assert ub2 ==2
        for lhs in inclusive_range(*x.get_bounds()):
            for rhs in inclusive_range(*y.get_bounds()):
                val = cp.Division(lhs,rhs).value()
                assert val >=lb1
                assert val <=ub1
            for rhs in inclusive_range(*z.get_bounds()):
                val = cp.Division(lhs, rhs).value()
                assert val >=lb2
                assert val <=ub2

    def test_bounds_mod(self):
        x = cp.intvar(-8, 8)
        xneg = cp.intvar(-8, 0)
        xpos = cp.intvar(0, 8)
        y = cp.intvar(-5, -1)
        z = cp.intvar(1, 4)
        op1 = cp.Modulo(xneg,y)
        lb1, ub1 = op1.get_bounds()
        assert lb1 ==-4
        assert ub1 ==0
        op2 = cp.Modulo(xpos,z)
        lb2, ub2 = op2.get_bounds()
        assert lb2 ==0
        assert ub2 ==3
        op3 = cp.Modulo(xneg,z)
        lb3, ub3 = op3.get_bounds()
        assert lb3 ==-3
        assert ub3 ==0
        op4 = cp.Modulo(xpos,y)
        lb4, ub4 = op4.get_bounds()
        assert lb4 ==0
        assert ub4 ==4
        op5 = cp.Modulo(x,y)
        lb5, ub5 = op5.get_bounds()
        assert lb5 ==-4
        assert ub5 ==4
        op6 = cp.Modulo(x,z)
        lb6, ub6 = op6.get_bounds()
        assert lb6 ==-3
        assert ub6 ==3
        for lhs in inclusive_range(*x.get_bounds()):
            for rhs in inclusive_range(*y.get_bounds()):
                val = cp.Modulo(lhs,rhs).value()
                assert val >=lb5
                assert val <=ub5
            for rhs in inclusive_range(*z.get_bounds()):
                val = cp.Modulo(lhs, rhs).value()
                assert val >=lb6
                assert val <=ub6

    def test_bounds_pow(self):
        x = cp.intvar(-8, 5)
        op = cp.Power(x,3)
        lb, ub = op.get_bounds()
        assert lb == (-8) ** 3
        assert ub == 5 ** 3

        op = cp.Power(x, 4)
        lb, ub = op.get_bounds()
        assert lb == 0
        assert ub == 8 ** 4
        
        x = cp.intvar(-5, 8)
        op = cp.Power(x,3)
        lb, ub = op.get_bounds()
        assert lb == (-5) ** 3
        assert ub == 8 ** 3

        op = cp.Power(x, 4)
        lb, ub = op.get_bounds()
        assert lb == 0
        assert ub == 8 ** 4

        op = cp.Power(x,0)
        lb, ub = op.get_bounds()
        assert lb == 1
        assert ub == 1

    
    def test_bounds_element(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        z = cp.intvar(1, 9)
        expr = cp.Element([x, y, z],z)
        lb, ub = expr.get_bounds()
        assert lb ==-8
        assert ub ==9
        assert not cp.Model(expr < lb).solve()
        assert not cp.Model(expr > ub).solve()

    def test_incomplete_func(self):
        # element constraint
        arr = cp.cpm_array([1,2,3])
        i = cp.intvar(0,5,name="i")
        p = cp.boolvar()

        cons = (arr[i] == 1).implies(p)
        m = cp.Model([cons, i == 5])
        assert m.solve()
        assert cons.value()

        # div constraint
        a,b = cp.intvar(1,2,shape=2)
        cons = (42 // (a - b)) >= 3
        m = cp.Model([p.implies(cons), a == b])
        if cp.SolverLookup.lookup("z3").supported():
            assert m.solve(solver="z3")# ortools does not support divisor spanning 0 work here
            pytest.raises(IncompleteFunctionError, cons.value)
            assert not argval(cons)

        # mayhem
        cons = (arr[10 // (a - b)] == 1).implies(p)
        m = cp.Model([cons, a == b])
        if cp.SolverLookup.lookup("z3").supported():
            assert m.solve(solver="z3")
            assert cons.value()

    def test_bounds_count(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        z = cp.intvar(1, 9)
        a = cp.intvar(1, 9)
        expr = cp.Count([x, y, z], a)
        lb, ub = expr.get_bounds()
        assert lb ==0
        assert ub ==3
        assert not cp.Model(expr < lb).solve()
        assert not cp.Model(expr > ub).solve()

    def test_bounds_xor(self):
        # just one case of a Boolean global constraint
        expr = cp.Xor(cp.boolvar(3))
        assert expr.get_bounds() ==(0,1)

@skip_on_missing_pblib(skip_on_exception_only=True)
class TestTypeChecks:
    def test_all_diff(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.AllDifferent(x,y)]).solve()
        assert cp.Model([cp.AllDifferent(a,b)]).solve()
        assert cp.Model([cp.AllDifferent(x,y,b)]).solve()

    def test_all_diff_ex0(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.AllDifferentExcept0(x,y)]).solve()
        assert cp.Model([cp.AllDifferentExcept0(a,b)]).solve()
        #self.assertTrue(cp.Model([cp.AllDifferentExcept0(x,y,b)]).solve())

    def test_all_equal(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.AllEqual(x,y,-1)]).solve()
        assert cp.Model([cp.AllEqual(a,b,False, a | b)]).solve()
        assert not cp.Model([cp.AllEqual(x,y,b)]).solve()

    def test_all_equal_exceptn(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.AllEqualExceptN([x,y,-1],211)]).solve()
        assert cp.Model([cp.AllEqualExceptN([x,y,-1,4],4)]).solve()
        assert cp.Model([cp.AllEqualExceptN([x,y,-1,4],-1)]).solve()
        assert cp.Model([cp.AllEqualExceptN([a,b,False, a | b], 4)]).solve()
        assert cp.Model([cp.AllEqualExceptN([a,b,False, a | b], 0)]).solve()
        assert cp.Model([cp.AllEqualExceptN([a,b,False, a | b, y], -1)]).solve()

        # test with list of n
        iv = cp.intvar(0, 4, shape=7)
        assert not cp.Model([cp.AllEqualExceptN(iv, [7, 8]), iv[0] != iv[1]]).solve()
        assert cp.Model([cp.AllEqualExceptN(iv, [4, 1]), iv[0] != iv[1]]).solve()

    def test_not_all_equal_exceptn(self):
        x = cp.intvar(lb=0, ub=3, shape=3)
        n = 2
        constr = cp.AllEqualExceptN(x,n)

        model = cp.Model([~constr, x == [1, 2, 1]])
        assert not model.solve()

        model = cp.Model([~constr])
        assert model.solve()
        assert not constr.value()

        assert not cp.Model([constr, ~constr]).solve()

        all_sols = set()
        not_all_sols = set()

        circuit_models = cp.Model(constr).solveAll(display=lambda: all_sols.add(tuple(x.value())))
        not_circuit_models = cp.Model(~constr).solveAll(display=lambda: not_all_sols.add(tuple(x.value())))

        total = cp.Model(x == x).solveAll()

        for sol in all_sols:
            for var, val in zip(x, sol):
                var._value = val
            assert constr.value()

        for sol in not_all_sols:
            for var, val in zip(x, sol):
                var._value = val
            assert not constr.value()

        assert total == len(all_sols) + len(not_all_sols)




    def test_increasing(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.Increasing(x,y)]).solve()
        assert cp.Model([cp.Increasing(a,b)]).solve()
        assert cp.Model([cp.Increasing(x,y,b)]).solve()
        z = cp.intvar(2,5)
        assert not cp.Model([cp.Increasing(z,b)]).solve()

    def test_decreasing(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.Decreasing(x,y)]).solve()
        assert cp.Model([cp.Decreasing(a,b)]).solve()
        assert not cp.Model([cp.Decreasing(x,y,b)]).solve()
        z = cp.intvar(2,5)
        assert cp.Model([cp.Decreasing(z,b)]).solve()

    def test_increasing_strict(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.IncreasingStrict(x,y)]).solve()
        assert cp.Model([cp.IncreasingStrict(a,b)]).solve()
        assert cp.Model([cp.IncreasingStrict(x,y,b)]).solve()
        z = cp.intvar(1,5)
        assert not cp.Model([cp.IncreasingStrict(z,b)]).solve()

    def test_decreasing_strict(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, 0)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.DecreasingStrict(x,y)]).solve()
        assert cp.Model([cp.DecreasingStrict(a,b)]).solve()
        assert not cp.Model([cp.DecreasingStrict(x,y,b)]).solve()
        z = cp.intvar(1,5)
        assert cp.Model([cp.DecreasingStrict(z,b)]).solve()

    def test_circuit(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.Circuit(x+2,2,0)]).solve()
        assert cp.Model([cp.Circuit(a,b)]).solve()

    def test_multicicruit(self):
        c1 = cp.Circuit(cp.intvar(0,4, shape=5))
        c2 = cp.Circuit(cp.intvar(0,2, shape=3))
        assert cp.Model(c1 & c2).solve()


    def test_inverse(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert not cp.Model([cp.Inverse([x,y,x],[x,y,x])]).solve()
        assert cp.Model([cp.Inverse([a,b],[a,b])]).solve() # identity function

    def test_ite(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.IfThenElse(b,b&a,False)]).solve()
        pytest.raises(TypeError, cp.IfThenElse,a,b,0)
        pytest.raises(TypeError, cp.IfThenElse,1,x,y)

    def test_min(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.Minimum([x,y]) == x]).solve()
        assert cp.Model([cp.Minimum([a,b | a]) == b]).solve()
        assert cp.Model([cp.Minimum([x,y,b]) == -2]).solve()

    def test_max(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.Maximum([x,y]) == x]).solve()
        assert cp.Model([cp.Maximum([a,b | a]) == b]).solve()
        assert cp.Model([cp.Maximum([x,y,b]) == 2 ]).solve()

    def test_element(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.Element([x,y],x) == x]).solve()
        assert cp.Model([cp.Element([a,b | a],x) == b]).solve()
        pytest.raises(TypeError,cp.Element,[x,y],b)
        assert cp.Model([cp.Element([y,a],x) == False]).solve()

    def test_xor(self):
        x = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()
        assert cp.Model([cp.Xor([a,b,b])]).solve()
        pytest.raises(TypeError, cp.Xor, (x, b))
        pytest.raises(TypeError, cp.Xor, (x, y))

    def test_gcc(self):
        x = cp.intvar(0, 1)
        z = cp.intvar(-8, 8)
        q = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        h = cp.intvar(-7, 7)
        v = cp.intvar(-7, 7)
        b = cp.boolvar()
        a = cp.boolvar()

        # type checks
        pytest.raises(TypeError, cp.GlobalCardinalityCount, [x,y], [x,False], [h,v])
        pytest.raises(TypeError, cp.GlobalCardinalityCount, [x,y], [z,b], [h,v])
        pytest.raises(TypeError, cp.GlobalCardinalityCount, [b,a], [a,b], [h,v])
        pytest.raises(TypeError, cp.GlobalCardinalityCount, [x, y], [h, v], [z, b])
        pytest.raises(TypeError, cp.GlobalCardinalityCount, [x, y], [x, h], [True, v])
        pytest.raises(TypeError, cp.GlobalCardinalityCount, [x, y], [x, h], [v, a])

        iv = cp.intvar(0,10, shape=3)
        SOLVERNAMES = [name for name, solver in cp.SolverLookup.base_solvers() if solver.supported()]
        for name in SOLVERNAMES:
            if name == "pysdd": continue
            try:
                assert cp.Model([cp.GlobalCardinalityCount(iv, [1,4], [1,1])]).solve(solver=name)
                # test closed version
                assert not cp.Model(cp.GlobalCardinalityCount(iv, [1,4], [0,0], closed=True)).solve(solver=name)
            except (NotImplementedError, NotSupportedError):
                pass

    def test_count(self):
        x = cp.intvar(0, 1)
        z = cp.intvar(-8, 8)
        q = cp.intvar(-8, 8)
        y = cp.intvar(-7, -1)
        b = cp.boolvar()
        a = cp.boolvar()

        assert cp.Model([cp.Count([x,y],z) == 1]).solve()
        pytest.raises(TypeError, cp.Count, [x,y],[x,False])

    def test_among(self):

        iv = cp.intvar(0,10, shape=3, name="x")

        for name, cls in cp.SolverLookup.base_solvers():
            if cls.supported() is False:
                print("Solver not supported: ", name)
                continue
            try:
                assert cp.Model([cp.Among(iv, [1,2]) == 3]).solve(solver=name)
                assert all(x.value() in [1,2] for x in iv)
                assert cp.Model([cp.Among(iv, [1,100]) > 2]).solve(solver=name)
                assert all(x.value() == 1 for x in iv)
            except (NotSupportedError, NotImplementedError):
                print("Solver not supported: ", name)
                continue

    # def test_issue627(self): -> not allowed anymore; index must be an Expression
    #     for s, cls in cp.SolverLookup.base_solvers():
    #         if cls.supported():
    #             try:
    #                 # constant look-up
    #                 assert cp.Model([cp.boolvar() == cp.Element([0], 0)]).solve(solver=s)
    #                 # constant out-of-bounds look-up
    #                 assert not cp.Model([cp.boolvar() == cp.Element([0], 1)]).solve(solver=s)
    #             except (NotImplementedError, NotSupportedError, AssertionError):
    #                 pass

    def test_issue_699(self):
        x,y = cp.intvar(0,10, shape=2, name=tuple("xy"))
        assert cp.Model(cp.AllDifferentExcept0([x,0,y,0]).decompose()).solve()
        assert cp.Model(cp.AllDifferentExceptN([x,3,y,0], 3).decompose()).solve()
        assert cp.Model(cp.AllDifferentExceptN([x,3,y,0], [3,0]).decompose()).solve()



@pytest.mark.usefixtures("solver")
def test_issue801_expr_in_cumulative(solver):

    if solver in ("pysat", "pysdd", "pindakaas", "rc2"):
        pytest.skip(f"{solver} does not support integer variables")
    if solver == "cplex":
        pytest.skip(f"waiting for PR #769 to be merged.")

    start = cp.intvar(0,5,shape=3,name="start")
    dur = [1,2,3]
    end = cp.intvar(0,10,shape=3,name="end")
    bv = cp.boolvar(shape=3,name="bv")

    assert cp.Model(cp.NoOverlap(bv * start, dur, end)).solve(solver=solver)
    if solver != "pumpkin": #  only support integers as duration, not variables
        assert cp.Model(cp.NoOverlap(bv * start,bv * dur, end)).solve(solver=solver)
    assert cp.Model(cp.NoOverlap(bv * start, dur, bv * end)).solve(solver=solver)

    # also for cumulative
    assert cp.Model(cp.Cumulative(bv * start, dur, end,1, 3)).solve(solver=solver)
    assert cp.Model(cp.Cumulative(bv * start, dur, bv * end, 1, 3)).solve(solver=solver)
    if solver != "pumpkin": # only support integers as duration, demand or capacity, not variables
        assert cp.Model(cp.Cumulative(bv * start,bv * dur, end, 1, 3)).solve(solver=solver)
        assert cp.Model(cp.Cumulative(bv * start, dur, end, bv * [2, 3, 4], 3 * bv[0])).solve(solver=solver)
        assert cp.Model(cp.Cumulative(bv * start, dur, end, 1, 3 * bv[0])).solve(solver=solver)



# Test that all global constraint classes are imported and exported in cpmpy.expressions.__init__
import importlib

def global_constraint_classes():
    """Helper to get all global constraint classes in cpmpy.expressions.globalconstraints"""
    gc_mod = importlib.import_module("cpmpy.expressions.globalconstraints")
    classes = []
    for name, obj in gc_mod.__dict__.items():
        if isinstance(obj, type):
            # Heuristic: likely a global constraint class if it subclasses Constraint or has 'decompose' or '__call__'
            if hasattr(obj, "__module__") and obj.__module__.endswith("globalconstraints"):
                # skip internal base classes or helpers
                if not name.startswith("_"):
                    classes.append((name, obj))
    return classes

import inspect
def test_globals_in_expressions_init():
    """Check all global constraint classes are imported and exported in cpmpy.expressions.__init__"""
    expressions_module = importlib.import_module("cpmpy.expressions")
    expressions_all = set(getattr(expressions_module, "__all__", []))
    
    # check all global constraints are imported and exported in cpmpy.expressions.__init__
    classes = inspect.getmembers(cp.expressions.globalconstraints, inspect.isclass)
    classes = [(name, cls) for name, cls in classes if issubclass(cls, GlobalConstraint) and name != "GlobalConstraint"]

    for name, cls in classes:
        assert hasattr(expressions_module, name), f"Global constraint {name} is not imported in cpmpy.expressions.__init__"
        assert name in expressions_all, f"Global constraint {name} is not exported in cpmpy.expressions.__init__.__all__"

    # check all global constraints are imported and exported in cpmpy.expressions.__init__
    classes = inspect.getmembers(cp.expressions.globalfunctions, inspect.isclass)
    classes = [(name, cls) for name, cls in classes if issubclass(cls, GlobalFunction) and name != "GlobalFunction"]

    for name, cls in classes:
        assert hasattr(expressions_module, name), f"Global function {name} is not imported in cpmpy.expressions.__init__"
        assert name in expressions_all, f"Global function {name} is not exported in cpmpy.expressions.__init__.__all__"
