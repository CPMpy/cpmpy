# /usr/bin/env python
"""
Interface to the Pindakaas solver's Python API.

Pindakaas is an open-source Rust library for encoding propositional, pseudo-Boolean and integer constraints to SAT, with support for incremental solving and assumptions.

Always use :func:`cp.SolverLookup.get("pindakaas") <cpmpy.solvers.utils.SolverLookup.get>` to instantiate the solver object.

============
Installation
============

Requires that the 'pindakaas' optional dependency is installed:

.. code-block:: console

    $ pip install pindakaas

Detailed installation instructions available at:

- https://pypi.org/project/pindakaas/
- https://github.com/pindakaashq/pindakaas

The rest of this documentation is for advanced users.

===============
List of classes
===============

.. autosummary::
    :nosignatures:

    CPM_pindakaas

==============
Module details
==============
"""

import time
from datetime import timedelta
from typing import Iterable, Optional, List, Any

from ..exceptions import NotSupportedError
from ..expressions.core import Expression, BoolVal, Comparison, NestedBoolExprLike, Operator
from ..expressions.utils import eval_comparison, is_int
from ..expressions.variables import NegBoolView, _BoolVarImpl, _NumVarImpl
from ..transformations.flatten_model import flatten_constraint
from ..transformations.get_variables import get_variables
from ..transformations.int2bool import _encode_linear
from ..transformations.linearize import linearize_constraint, decompose_linear
from ..transformations.normalize import simplify_boolean, toplevel_list
from ..transformations.negation import push_down_negation
from ..transformations.reification import only_bv_reifies, only_implies
from ..transformations.safening import no_partial_functions
from .solver_interface import ExitStatus, SolverInterface


def _linear_expression(coefficients: Iterable[int], terms: Iterable[Any]) -> Any:
    """
    Build the Pindakaas linear expression `sum(c * t)` over Pindakaas literals and integer variables.

    The terms are added pairwise (as a balanced tree), since Python's built-in `sum` is quadratic in the number of terms.

    Arguments:
        coefficients (Iterable[int]): the coefficients
        terms (Iterable[Any]): the Pindakaas literals or integer variables (same length as `coefficients`)

    Returns:
        Any: the Pindakaas linear expression (the input must be non-empty)
    """
    exprs = [c * t for c, t in zip(coefficients, terms)]
    while len(exprs) > 1:
        paired = [exprs[i] + exprs[i + 1] for i in range(0, len(exprs) - 1, 2)]
        if len(exprs) % 2 == 1:
            paired.append(exprs[-1])
        exprs = paired
    return exprs[0]


class CPM_pindakaas(SolverInterface):
    """
    Interface to Pindakaas' Python API.

    Creates the following attributes (see parent constructor for more):

    - ``pdk_solver``: The Pindakaas solver back-end which encodes and solves models through the SAT sub-solver
    - `unsatisfiable`: if a constraint is found to be unsatisfiable during the encoding phase, this flag is set to `True` to prevent further encoding efforts
    - ``core``: if the problem is unsatisfiable, the unsatisfiable core, else `None`


    Integer variables are passed to Pindakaas as native integer variables (``IntVar``), which Pindakaas encodes lazily
    (using direct, order or binary encodings, depending on the constraints they appear in).

    Documentation of the solver's own Python API:

    - https://pypi.org/project/pindakaas/
    - https://github.com/pindakaashq/pindakaas

    """

    supported_global_constraints = frozenset()
    supported_reified_global_constraints = frozenset()

    @staticmethod
    def supported():
        try:
            import pindakaas

            return True
        except ModuleNotFoundError:
            return False

    @staticmethod
    def version() -> Optional[str]:
        """Return the installed version of the solver's Python API."""
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("pindakaas")
        except PackageNotFoundError:
            return None

    def __init__(self, cpm_model=None, subsolver=None):
        """
        Initialize Pindakaas interface.

        """
        name = "pindakaas"
        if not self.supported():
            raise ModuleNotFoundError(f"CPM_{name}: Install the python package 'cpmpy[pindakaas]' to use this solver interface.")
        if cpm_model and cpm_model.objective_ is not None:
            raise NotSupportedError(f"CPM_{name}: only satisfaction, does not support an objective function")

        import pindakaas as pdk

        assert subsolver is None, "Pindakaas does not support any subsolvers for the moment"
        # TEMPORARY (Pindakaas workaround, see `_post_integer_linear_via_booleans`): Boolean encodings of integer variables
        self._ivarmap = dict()
        self.pdk_solver = pdk.solver.CaDiCaL()
        self.unsatisfiable = False  # `pindakaas` might determine unsat before solving
        self.core = None  # latest UNSAT core
        super().__init__(name=name, cpm_model=cpm_model)

    @property
    def native_model(self):
        return self.pdk_solver

    def solve(self, time_limit: Optional[float] = None, assumptions: Optional[Iterable[_BoolVarImpl]] = None):
        """
        Solve the encoded CPMpy model given optional time limit and assumptions, returning whether a solution was found.

        :param time_limit: optional, time limit in seconds
        :param assumptions: optional, an iterable (e.g. list, set, tuple) of assumptions (Boolean variables which should hold for this solve call)
        """
        if self.unsatisfiable:
            self.cpm_status.exitstatus = ExitStatus.UNSATISFIABLE
            return self._solve_return(self.cpm_status)

        if time_limit is not None and time_limit <= 0:
            raise ValueError("Time limit must be positive")

        # ensure all user variables are known to the solver (e.g. trivially true constraints are not posted)
        for cpm_var in self.user_vars:
            self.solver_var(cpm_var)

        time_limit_delta: Optional[timedelta] = None
        if time_limit is not None:
            time_limit_delta = timedelta(seconds=time_limit)
        if assumptions is not None:
            assumptions = list(assumptions)  # iterable to ordered list
            solver_assumptions = self.solver_vars(assumptions)
        else:
            solver_assumptions = None

        t = time.time()
        with self.pdk_solver.solve(time_limit=time_limit_delta, assumptions=solver_assumptions) as result:
            self.cpm_status.solve_time = time.time() - t

            # translate pindakaas result status to cpmpy status
            import pindakaas as pdk

            if result.status == pdk.solver.Status.SATISFIED:
                self.cpm_status.exitstatus = ExitStatus.FEASIBLE
            elif result.status == pdk.solver.Status.UNSATISFIABLE:
                self.cpm_status.exitstatus = ExitStatus.UNSATISFIABLE
            elif result.status == pdk.solver.Status.UNKNOWN:
                self.cpm_status.exitstatus = ExitStatus.UNKNOWN
            else:
                raise NotImplementedError(f"Pindakaas returned an unknown type of result status: {result}")

            # True/False depending on self.cpm_status
            has_sol = self._solve_return(self.cpm_status)

            # translate solution values (of user specified variables only)
            if has_sol:
                # fill in variable values
                for cpm_var in self.user_vars:
                    if not cpm_var.is_bool():  # integer variable
                        cpm_var._value = self._varmap[cpm_var.name].value(result)
                        continue
                    # essentially `.solver_var`, but failing if new vars are added
                    if isinstance(cpm_var, NegBoolView):
                        lit = ~self._varmap[cpm_var._bv.name]
                    else:
                        lit = self._varmap[cpm_var.name]
                    value = result.value(lit)
                    assert value is not None, (
                        f"All user variables should have been assigned, but {cpm_var} (literal {lit}) was not."
                    )
                    cpm_var._value = value
                self.core = None

            else:  # clear values of variables
                for cpm_var in self.user_vars:
                    cpm_var._value = None
                # we have to save the unsat core here, as the result object does not live beyond this solve call
                if assumptions is not None:
                    assert solver_assumptions is not None and len(assumptions) == len(solver_assumptions), "Number of assumptions and solver assumptions must match"
                    self.core = [x for x, s_x in zip(assumptions, solver_assumptions) if result.failed(s_x)]

        return has_sol

    def solver_var(self, cpm_var):
        """
            Creates solver variable for cpmpy variable
            or returns from cache if previously created
            or returns a constant if the variable is a constant

            Boolean variables become Pindakaas literals, integer variables become Pindakaas integer variables.
        """
        if isinstance(cpm_var, _NumVarImpl):
            name = cpm_var.name
            revar = self._varmap.get(name)
            if revar is not None:
                return revar
            if isinstance(cpm_var, NegBoolView):  # negative literal
                revar = ~self.solver_var(cpm_var._bv)
            elif cpm_var.is_bool():
                revar = self.pdk_solver.new_var()
            else:  # integer variable: Pindakaas encodes it lazily, depending on the constraints it occurs in
                revar = self.pdk_solver.new_int_var(range(cpm_var.lb, cpm_var.ub + 1))
            self._varmap[name] = revar
            return revar

        if is_int(cpm_var):  # shortcut, eases posting constraints
            return cpm_var

        raise TypeError(f"Unexpected type: {cpm_var}")

    def transform(self, cpm_expr: NestedBoolExprLike) -> list[Expression]:
        """
            Transform arbitrary CPMpy expressions to constraints the solver supports

            Implemented through chaining multiple solver-independent **transformation functions** from
            the `cpmpy/transformations/` directory.

            See the :ref:`Adding a new solver` docs on readthedocs for more information.

            Arguments:
                cpm_expr (NestedBoolExprLike): CPMpy expression, or list thereof

            Returns:
                list[Expression]: transformed constraints
        """
        cpm_cons = toplevel_list(cpm_expr)
        cpm_cons = no_partial_functions(cpm_cons)
        cpm_cons = push_down_negation(cpm_cons)
        cpm_cons = decompose_linear(
            cpm_cons,
            supported=self.supported_global_constraints,
            supported_reified=self.supported_reified_global_constraints,
            csemap=self._csemap,
        )
        cpm_cons = simplify_boolean(cpm_cons)
        cpm_cons = flatten_constraint(cpm_cons, csemap=self._csemap)  # flat normal form
        cpm_cons = only_bv_reifies(cpm_cons, csemap=self._csemap)
        cpm_cons = only_implies(cpm_cons, csemap=self._csemap)
        cpm_cons = linearize_constraint(cpm_cons, supported=frozenset({"sum", "wsum", "->", "and", "or"}), csemap=self._csemap)
        return cpm_cons

    def add(self, cpm_expr: NestedBoolExprLike) -> "CPM_pindakaas":
        """
            Eagerly add a constraint to the underlying solver.

            Any CPMpy expression given is immediately transformed (through `transform()`)
            and then posted to the solver in this function.

            This can raise 'NotImplementedError' for any constraint not supported after transformation

            The variables used in expressions given to add are stored as 'user variables'. Those are the only ones
            the user knows and cares about (and will be populated with a value after solve). All other variables
            are auxiliary variables created by transformations.

            Arguments:
                cpm_expr (NestedBoolExprLike): CPMpy expression, or list thereof

            Returns:
                self
        """
        import pindakaas as pdk

        if self.unsatisfiable:
            return self

        # add new user vars to the set
        get_variables(cpm_expr, collect=self.user_vars)

        # transform and post the constraints
        try:
            for con in self.transform(cpm_expr):
                self._post_constraint(con)
        except pdk.Unsatisfiable:
            self.unsatisfiable = True

        return self

    __add__ = add  # avoid redirect in superclass

    def _add_clause(self, clause, conditions=[]):
        """Add a clause implied by conditions; both arguments are lists of CPMpy literals."""
        if not isinstance(clause, (tuple, list)):
            raise TypeError

        self.pdk_solver.add_clause(self.solver_vars([~c for c in conditions] + list(clause)))

    # ---------------------------------------------------------------------------------------------------------------
    # TEMPORARY workaround for a bug in Pindakaas 0.6.1: `add_encoding(..., conditions=...)` gives wrong results for
    # some implied linear constraints over integer variables (e.g. `b -> (y == 0)`, `~b -> (y - 3z <= -1)`,
    # `~b -> (y - z >= 0)` with `~b` fixed is wrongly found unsatisfiable).
    # Implied linear constraints over integer variables are instead posted through a Boolean encoding of their integer
    # variables by CPMpy (as in the `int2bool` transformation); `conditions` works for Booleans.
    # To remove it once the bug is fixed in Pindakaas: delete this block and `_ivarmap`, and delete the `# TEMPORARY`
    # branch in `_post_constraint` so that these constraints are posted with `conditions` like the Boolean ones.
    # ---------------------------------------------------------------------------------------------------------------

    def _post_integer_linear_via_booleans(self, cpm_expr: Comparison, coefficients: list, terms: list, conditions: list) -> None:
        """
        Add a linear constraint over integer variables, implied by conditions. TEMPORARY (see above).

        The integer variables are encoded to Booleans by CPMpy (the encoding is chosen as in `int2bool`). A variable that is encoded
        for the first time here is tied to its Pindakaas integer variable with a (not implied) linear constraint.
        The encoded constraint is then posted with `conditions`.

        Arguments:
            cpm_expr (Comparison): the CPMpy linear constraint
            coefficients (list[int]): the coefficients of the linear expression
            terms (list): the CPMpy Boolean and integer variables of the linear expression
            conditions (list[_BoolVarImpl]): CPMpy literals that imply the constraint
        """
        self.solver_vars(terms)  # make sure the Pindakaas integer variables exist
        new_vars = [x for x in terms if not x.is_bool() and x.name not in self._ivarmap]  # only these need to be tied to their encoding
        encoded, domain_constraints = _encode_linear(self._ivarmap, terms, cpm_expr.name, cpm_expr.args[1], "auto", weights=coefficients)
        for x in new_vars:
            if x.name in self._ivarmap:  # (not encoded if the constraint is trivially true or false)
                enc_terms, k = self._ivarmap[x.name].encode_term()  # x == sum(w * b) + k
                channeling = Operator("wsum", ([1] + [-w for w, _ in enc_terms], [x] + [b for _, b in enc_terms])) == k
                self._post_constraint(channeling)
        for cpm_con in domain_constraints:
            self._post_constraint(cpm_con)
        for cpm_con in encoded:
            self._post_constraint(cpm_con, conditions=conditions)

    # ------------------------------------------------ END of TEMPORARY workaround ------------------------------------------------

    def _post_constraint(self, cpm_expr, conditions=[]):
        if not isinstance(conditions, list):
            raise TypeError

        """Add a single, *transformed* constraint, implied by conditions."""
        if isinstance(cpm_expr, BoolVal):
            # base case: Boolean value
            if cpm_expr.args[0] is False:
                self._add_clause([], conditions=conditions)

        elif isinstance(cpm_expr, _BoolVarImpl):  # (implied) literal
            self._add_clause([cpm_expr], conditions=conditions)

        elif cpm_expr.name == "or":  # (implied) clause
            self._add_clause(cpm_expr.args, conditions=conditions)

        elif cpm_expr.name == "->":  # implication
            a0, a1 = cpm_expr.args
            self._post_constraint(a1, conditions=conditions + [a0])

        elif isinstance(cpm_expr, Comparison):  # linear over Boolean and integer variables
            assert cpm_expr.name in {"<=", ">=", "=="}, (
                f"Unsupported comparator {cpm_expr.name} for constraint should have been transformed: {cpm_expr}"
            )

            # lhs is a (Boolean or integer) variable, sum or wsum, right hand side a constant int
            lhs, rhs = cpm_expr.args
            if isinstance(lhs, _NumVarImpl):
                terms = [lhs]
                coefficients = [1]
            elif lhs.name == "sum":
                terms = lhs.args
                coefficients = [1] * len(terms)
            elif lhs.name == "wsum":
                coefficients, terms = lhs.args
            else:
                raise ValueError(f"Trying to encode non linear constraint: {cpm_expr}")

            # drop terms with coefficient 0 (not accepted by Pindakaas)
            nonzero = [(c, t) for c, t in zip(coefficients, terms) if c != 0]
            coefficients = [c for c, _ in nonzero]
            terms = [t for _, t in nonzero]

            if len(terms) == 0:  # constant constraint
                if not eval_comparison(cpm_expr.name, 0, rhs):
                    self._add_clause([], conditions=conditions)
                return

            if len(conditions) > 0 and not all(t.is_bool() for t in terms):  # TEMPORARY: Pindakaas bug workaround, see below
                self._post_integer_linear_via_booleans(cpm_expr, coefficients, terms, conditions)
                return

            # Create `pindakaas` linear expression object over (Boolean and integer) variables
            lhs = _linear_expression(coefficients, self.solver_vars(terms))
            self.pdk_solver.add_encoding(eval_comparison(cpm_expr.name, lhs, rhs), conditions=self.solver_vars(conditions))
        else:
            raise NotSupportedError(f"{self.name}: Unsupported constraint {cpm_expr}")

    def get_core(self):
        assert self.cpm_status.exitstatus == ExitStatus.UNSATISFIABLE and self.core is not None, (
            "get_core(): requires a previous solve call with assumption variables and an UNSATISFIABLE result"
        )
        return self.core
