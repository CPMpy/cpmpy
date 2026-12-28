#!/usr/bin/env python
#-*- coding:utf-8 -*-
##
## ortools.py
##
"""
    Interface to OR-Tools' CP-SAT Python API.

    Google OR-Tools is open source software for combinatorial optimization, which seeks
    to find the best solution to a problem out of a very large set of possible solutions.
    The OR-Tools CP-SAT solver is an award-winning constraint programming solver
    that uses SAT (satisfiability) methods and lazy-clause generation
    (see https://developers.google.com/optimization).

    Always use :func:`cp.SolverLookup.get("ortools") <cpmpy.solvers.utils.SolverLookup.get>` to instantiate the solver object.

    ============
    Installation
    ============

    The 'ortools' python package is bundled by default with CPMpy.
    It can also be installed separately through `pip`:

    .. code-block:: console

        $ pip install ortools

    Detailed installation instructions available at:
    https://developers.google.com/optimization/install

    The rest of this documentation is for advanced users.

    ===============
    List of classes
    ===============

    .. autosummary::
        :nosignatures:

        CPM_ortools

    ==============
    Module details
    ==============

    Supports :class:`~cpmpy.expressions.globalfunctions.FloatSum` objectives.
"""
import sys
from typing import Optional, List, Iterable
import warnings  # for stdout checking
import numpy as np

from .solver_interface import SolverInterface, SolverStatus, ExitStatus, Callback
from ..exceptions import NotSupportedError
from ..expressions.core import Expression, Comparison, Operator, BoolVal, NestedBoolExprLike, BoolExprLike, ListLike
from ..expressions.globalconstraints import DirectConstraint, CircuitArcs
from ..expressions.globalfunctions import FloatSum
from ..expressions.variables import _NumVarImpl, _IntVarImpl, _BoolVarImpl, NegBoolView, boolvar, intvar
from ..expressions.globalconstraints import GlobalConstraint
from ..expressions.utils import is_bool, get_nonneg_args, is_num, is_int, eval_comparison, flatlist, argval, argvals, \
    get_bounds, is_true_cst, \
    is_false_cst, implies, is_any_list
from ..transformations.decompose_global import decompose_in_tree, decompose_objective
from ..transformations.negation import push_down_negation, push_down_negation_objective
from ..transformations.get_variables import get_variables
from ..transformations.flatten_model import flatten_constraint, flatten_objective, get_or_make_var
from ..transformations.normalize import toplevel_list
from ..transformations.reification import only_implies, reify_rewrite, only_bv_reifies
from ..transformations.comparison import only_numexpr_equality
from ..transformations.safening import no_partial_functions, safen_objective


class CPM_ortools(SolverInterface):
    """
    Interface to OR-Tools' CP-SAT Python API.

    Creates the following attributes (see parent constructor for more):

    - ``ort_model``: the ortools.sat.python.cp_model.CpModel() created by _model()
    - ``ort_solver``: the ortools cp_model.CpSolver() instance used in solve()

    The :class:`~cpmpy.expressions.globalconstraints.DirectConstraint`, when used, calls a function on the ``ort_model`` object.

    Documentation of the solver's own Python API:
    https://developers.google.com/optimization/reference/python/sat/python/cp_model
    """

    supported_global_constraints = frozenset({"alldifferent", "xor", "table", "negative_table", "cumulative", "reservoir", "reservoir_optional", "circuit", "circuit_arcs",
                                              "inverse", "no_overlap", "regular", "cumulative_optional", "no_overlap_optional",
                                              "min", "max", "abs", "mul", "div", "mod", "pow", "element"})
    supported_reified_global_constraints = frozenset()
    supported_half_reified_global_constraints = supported_global_constraints

    @staticmethod
    def supported():
        # try to import the package
        try:
            import ortools
            return True
        except ModuleNotFoundError:
            return False
        except Exception as e:
            raise e

    @staticmethod
    def version() -> Optional[str]:
        """
        Returns the installed version of the solver's Python API.
        """
        from importlib.metadata import version, PackageNotFoundError
        try:
            return version('ortools')
        except PackageNotFoundError:
            return None


    def __init__(self, cpm_model=None, subsolver=None):
        """
        Constructor of the native solver object

        Requires a CPMpy model as input, and will create the corresponding
        or-tools model and solver object (ort_model and ort_solver)

        ort_model and ort_solver can both be modified externally before
        calling solve(), a prime way to use more advanced solver features

        Arguments:
            cpm_model: Model(), a CPMpy Model() (optional)
            subsolver: None, not used
        """
        if not self.supported():
            raise ModuleNotFoundError("CPM_ortools: Install the python package 'cpmpy[ortools]' to use this solver interface.")

        from ortools.sat.python import cp_model as ort

        assert(subsolver is None)

        # initialise the native solver objects
        self.ort_model = ort.CpModel()
        self.ort_solver = ort.CpSolver()

        # for solving with assumption variables,
        # need to store mapping from ORTools Index to CPMpy variable
        self.assumption_dict = None
        self.objective_ = None

        # initialise everything else and post the constraints/objective
        super().__init__(name="ortools", cpm_model=cpm_model)

    @property
    def native_model(self):
        """
            Returns the solver's underlying native model (for direct solver access).
        """
        return self.ort_model


    def solve(self, time_limit:Optional[float]=None, assumptions:Optional[Iterable[_BoolVarImpl]]=None, solution_callback=None, display:Optional[Callback]=None, **kwargs):
        """
            Call the CP-SAT solver

            Arguments:
                time_limit (float, optional):  maximum solve time in seconds
                assumptions:                   iterable (e.g. list, set, tuple) of CPMpy Boolean variables (or their negation) that are assumed to be true.
                                               For repeated solving, and/or for use with :func:`s.get_core() <get_core()>`: if the model is UNSAT,
                                               get_core() returns a small subset of assumption variables that are unsat together.
                                               Note: the or-tools interface is stateless, so you can incrementally call solve() with assumptions, but or-tools will always start from scratch...
                solution_callback:             Optional CP-SAT ``CpSolverSolutionCallback`` object.
                                               Takes precedence over ``display`` when both are set.
                display:                       generic solution callback for use during optimization.
                                               either a list of CPMpy expressions, OR a callback function which
                                               gets called after the variable-value mapping of the intermediate solution.
                                               default/None: nothing is displayed

            The ortools solver parameters are defined in its 'sat_parameters.proto' description:
            https://github.com/google/or-tools/blob/stable/ortools/sat/sat_parameters.proto

            You can use any of these parameters as keyword argument to `solve()` and they will
            be forwarded to the solver. Examples include:

            =============================   ============
            Argument                        Description
            =============================   ============
            ``num_search_workers=8``          number of parallel workers (default: 8)
            ``log_search_progress=True``      to log the search process to stdout (default: False)
            ``cp_model_presolve=False``       to disable presolve (default: True, almost always beneficial)
            ``cp_model_probing_level=0``      to disable probing (default: 2, also valid: 1, maybe 3, etc...)
            ``linearization_level=0``         to disable linearisation (default: 1, can also set to 2)
            ``optimize_with_core=True``       to do max-sat like lowerbound optimisation (default: False)
            ``use_branching_in_lp=True``      to generate more info in lp propagator (default: False)
            ``polish_lp_solution=True``       to spend time in lp propagator searching integer values (default: False)
            ``symmetry_level=1``              only do symmetry breaking in presolve (default: 2, also possible: 0)
            =============================   ============


            Examples:

                .. code-block:: python

                    o.solve(num_search_workers=8, log_search_progress=True)

        """
        from ortools.sat.python import cp_model as ort
        # ensure all user vars are known to solver
        self.solver_vars(list(self.user_vars))

        # set time limit
        if time_limit is not None:
            if time_limit <= 0:
                raise ValueError("Time limit must be positive")
            self.ort_solver.parameters.max_time_in_seconds = float(time_limit)

        if assumptions is not None:
            assumptions = list(assumptions)  # iterable to ordered list
            ort_assum_vars = self.solver_vars(assumptions)
            # dict mapping ortools vars to CPMpy vars
            self.assumption_dict = {ort_var.Index(): cpm_var for (cpm_var, ort_var) in zip(assumptions, ort_assum_vars)}
            self.ort_model.ClearAssumptions()  # because add just appends
            self.ort_model.AddAssumptions(ort_assum_vars)
            # workaround for a presolve with assumptions bug in ortools
            # https://github.com/google/or-tools/issues/2649
            # still present in v9.0
            self.ort_solver.parameters.keep_all_feasible_solutions_in_presolve = True

        # setup solution callback
        callback = None
        if solution_callback is not None:
            callback = solution_callback
        elif display is not None:
            callback = OrtSolutionPrinter(self, display)

        # set additional keyword arguments in sat_parameters.proto
        for (kw, val) in kwargs.items():
            # Convert integer values to enum values for parameters that require enums (OR-Tools >= 9.15)
            val = self._convert_to_enum(kw, val)
            setattr(self.ort_solver.parameters, kw, val)

        if 'log_search_progress' in kwargs and hasattr(self.ort_solver, "log_callback") \
                and (sys.stdout != sys.__stdout__):
            # ortools>9.0, for IPython use, force output redirecting
            # see https://github.com/google/or-tools/issues/1903
            # but only if a nonstandard stdout, otherwise duplicate output
            # see https://github.com/CPMpy/cpmpy/issues/84
            self.ort_solver.log_callback = print

        # call the solver, with parameters
        self.ort_status = self.ort_solver.solve(self.ort_model, solution_callback=callback)

        # new status, translate runtime
        self.cpm_status = SolverStatus(self.name)
        self.cpm_status.solve_time = self.ort_solver.wall_time

        # translate exit status
        if self.ort_status == ort.FEASIBLE:
            self.cpm_status.exitstatus = ExitStatus.FEASIBLE
        elif self.ort_status == ort.OPTIMAL:
            # COP
            if self.has_objective():
                self.cpm_status.exitstatus = ExitStatus.OPTIMAL
            # CSP
            else:
                # for .solveAll(), if all solutions found status is OPTIMAL
                if kwargs.get("enumerate_all_solutions", False):
                    self.cpm_status.exitstatus = ExitStatus.OPTIMAL
                # regular .solve()
                else:
                    self.cpm_status.exitstatus = ExitStatus.FEASIBLE
        elif self.ort_status == ort.INFEASIBLE:
            self.cpm_status.exitstatus = ExitStatus.UNSATISFIABLE
        elif self.ort_status == ort.MODEL_INVALID:
            raise Exception("OR-Tools says: model invalid:", self.ort_model.Validate())
        elif self.ort_status == ort.UNKNOWN:
            # can happen when timeout is reached...
            self.cpm_status.exitstatus = ExitStatus.UNKNOWN
        else:  # another?
            raise NotImplementedError(self.ort_status)  # a new status type was introduced, please report on github

        # True/False depending on self.cpm_status
        has_sol = self._solve_return(self.cpm_status)

        # translate solution values (of user specified variables only)
        self.objective_value_ = None
        if has_sol:
            # fill in variable values
            for cpm_var in self.user_vars:
                try:
                    cpm_var._value = self.ort_solver.value(self.solver_var(cpm_var))
                    if isinstance(cpm_var, _BoolVarImpl):
                        cpm_var._value = bool(cpm_var._value) # ort value is always an int
                except IndexError:
                    raise ValueError(f"Var {cpm_var} is unknown to the OR-Tools solver, this is unexpected - "
                                     f"please report on github...")

            if self.has_objective():
                assert self.objective_ is not None
                val = self.objective_.value()
                if val is not None and round(val) == val:
                    self.objective_value_ = int(val)
                else:  # FloatSum, float value must be read through FloatSum.value()
                    self.objective_value_ = None
        else: # clear values of variables
            for cpm_var in self.user_vars:
                cpm_var._value = None
        return has_sol

    def solveAll(self, display:Optional[Callback]=None, time_limit:Optional[float]=None, solution_limit:Optional[int]=None, call_from_model=False, **kwargs):
        """
            A shorthand to (efficiently) compute all solutions, map them to CPMpy and optionally display the solutions.

            It is just a wrapper around the use of `OrtSolutionPrinter()` in fact.

            Arguments:
                display: either a list of CPMpy expressions, OR a callback function, called with the variables after value-mapping.
                        default/None: nothing displayed
                solution_limit: stop after this many solutions (default: None)
                call_from_model: whether the method is called from a CPMpy Model instance or not

            Returns:
                number of solutions found
        """
        if self.has_objective():
            raise NotSupportedError("OR-tools does not support finding all optimal solutions.")

        cb = OrtSolutionPrinter(self, display=display, solution_limit=solution_limit)
        self.solve(enumerate_all_solutions=True, solution_callback=cb, time_limit=time_limit, **kwargs)
        return cb.solution_count()


    def solver_var(self, cpm_var):
        """
            Creates solver variable for cpmpy variable
            or returns from cache if previously created
            or returns a constant if the variable is a constant
        """
        if isinstance(cpm_var, _NumVarImpl):
            name = cpm_var.name
            revar = self._varmap.get(name)
            if revar is not None:
                return revar

            # not yet created, make a new solver var
            if cpm_var.is_bool():
                if isinstance(cpm_var, NegBoolView):
                    # special case, negative-bool-view: work directly on var inside the view
                    revar = self.solver_var(cpm_var._bv).Not()
                else:
                    revar = self.ort_model.NewBoolVar(name)
            else:
                revar = self.ort_model.NewIntVar(cpm_var.lb, cpm_var.ub, name)
            
            self._varmap[name] = revar
            return revar

        if is_int(cpm_var):  # shortcut, eases posting constraints
            return cpm_var

        raise NotImplementedError("Not a known var {}".format(cpm_var))


    def minimize(self, expr: Expression | FloatSum) -> None:
        self.objective(expr, minimize=True)

    def maximize(self, expr: Expression | FloatSum) -> None:
        self.objective(expr, minimize=False)

    def objective(self, expr: Expression | FloatSum, minimize: bool) -> None:
        """
            Post the given expression to the solver as objective to minimize/maximize

            - expr: Expression or FloatSum, the objective function
            - minimize: Bool, whether it is a minimization problem (True) or maximization problem (False)

            'objective()' can be called multiple times, only the last one is stored

            .. note::
                technical side note: any constraints created during conversion of the objective
                are premanently posted to the solver
        """

        self.objective_ = expr

        if isinstance(expr, FloatSum):
            ws, vs, const = expr.components()
            self.user_vars.update(vs)  # save user variables
            ort_obj = ort.LinearExpr.weighted_sum(self.solver_vars(vs), ws) + const
        else:
            # save user variables
            get_variables(expr, self.user_vars)

            # transform objective
            obj, safe_cons = safen_objective(expr)
            obj = push_down_negation_objective(obj)
            obj, decomp_cons = decompose_objective(obj,
                                                supported=self.supported_global_constraints,
                                                supported_reified=self.supported_reified_global_constraints,
                                                csemap=self._csemap)
            obj, flat_cons = flatten_objective(obj, csemap=self._csemap)

            self.add(safe_cons+decomp_cons+flat_cons)
            ort_obj = self._make_numexpr(obj)

        if minimize:
            self.ort_model.Minimize(ort_obj)
        else:
            self.ort_model.Maximize(ort_obj)

    def has_objective(self):
        return self.ort_model.HasObjective()

    def _make_numexpr(self, cpm_expr):
        """
            Turns a numeric CPMpy 'flat' expression into a solver-specific
            numeric expression

            Used especially to post an expression as objective function

            Accepted by OR-Tools:
            - Decision variable: Var
            - Linear: sum([Var])                                   (CPMpy class 'Operator', name 'sum')
                      wsum([Const],[Var])                          (CPMpy class 'Operator', name 'wsum')
        """
        if is_num(cpm_expr):
            return cpm_expr

        # decision variables, check in varmap
        if isinstance(cpm_expr, _NumVarImpl):  # _BoolVarImpl is subclass of _NumVarImpl
            return self.solver_var(cpm_expr)

        # sum or weighted sum
        if isinstance(cpm_expr, Operator):
            if cpm_expr.name == 'sum':
                return ort.LinearExpr.sum(self.solver_vars(cpm_expr.args))
            elif cpm_expr.name == "sub":
                a,b = self.solver_vars(cpm_expr.args)
                return a - b
            elif cpm_expr.name == 'wsum':
                w = cpm_expr.args[0]
                x = self.solver_vars(cpm_expr.args[1])
                return ort.LinearExpr.weighted_sum(x,w)

        raise NotImplementedError("ORTools: Not a known supported numexpr {}".format(cpm_expr))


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
        cpm_cons = no_partial_functions(cpm_cons, safen_toplevel={"div", "mod"}) # no support for `0` in denominator in API
        cpm_cons = push_down_negation(cpm_cons)
        cpm_cons = decompose_in_tree(cpm_cons,
                                     supported=self.supported_global_constraints,
                                     supported_reified=self.supported_reified_global_constraints,
                                     supported_half_reified=self.supported_half_reified_global_constraints,
                                     csemap=self._csemap)
        cpm_cons = flatten_constraint(cpm_cons, csemap=self._csemap)  # flat normal form
        cpm_cons = only_bv_reifies(cpm_cons, csemap=self._csemap)
        cpm_cons = only_implies(cpm_cons, csemap=self._csemap)
        cpm_cons = reify_rewrite(cpm_cons, supported=self.supported_half_reified_global_constraints | {'sum', 'wsum'}, csemap=self._csemap)  # constraints that support reification
        cpm_cons = only_numexpr_equality(cpm_cons, supported=frozenset(["sum", "wsum", "sub"]), csemap=self._csemap)  # supports >, <, !=
        return cpm_cons

    def add(self, cpm_expr: NestedBoolExprLike) -> "CPM_ortools":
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
        # add new user vars to the set
        get_variables(cpm_expr, collect=self.user_vars)

        # transform and post the constraints
        for con in self.transform(cpm_expr):
            self._post_constraint(con)

        return self
    __add__ = add  # avoid redirect in superclass

    def _post_constraint(self, cpm_expr, condition=None):
        """
            Post a supported CPMpy constraint directly to the underlying solver's API

            What 'supported' means depends on the solver capabilities, and in effect on what transformations
            are applied in `transform()`.

            Returns the posted ortools 'Constraint', so that it can be used in reification
            e.g. self._post_constraint(smth).onlyEnforceIf(self.solver_var(bvar))

        :param cpm_expr: CPMpy expression
        :type cpm_expr: Expression

        :param condition: Boolean variable that enforces `cpm_expr`
        """

        # Operators: base (bool), lhs=numexpr, lhs|rhs=boolexpr (reified ->)
        if isinstance(cpm_expr, Operator):
            # 'and'/n, 'or'/n, '->'/2
            if cpm_expr.name == 'and':
                return self.ort_model.AddBoolAnd(self.solver_vars(cpm_expr.args))
            elif cpm_expr.name == 'or':
                return self.ort_model.AddBoolOr(self.solver_vars(cpm_expr.args))
            elif cpm_expr.name == '->':
                assert(isinstance(cpm_expr.args[0], _BoolVarImpl))  # lhs must be boolvar
                lhs = self.solver_var(cpm_expr.args[0])
                if isinstance(cpm_expr.args[1], _BoolVarImpl):
                    # bv -> bv
                    return self.ort_model.AddImplication(lhs, self.solver_var(cpm_expr.args[1]))
                else:
                    # bv -> boolexpr
                    # the `reify_rewrite()` transformation ensures that only
                    # the natively reifiable 'and', 'or', 'sum' and half-reified globals remain here
                    return self._post_constraint(cpm_expr.args[1], condition=cpm_expr.args[0]).OnlyEnforceIf(lhs)
            else:
                raise NotImplementedError("Not a known supported ORTools Operator '{}' {}".format(
                        cpm_expr.name, cpm_expr))

        # Comparisons: only numeric ones as the `only_implies()` transformation
        # has removed the '==' reification for Boolean expressions
        # numexpr `comp` bvar|const
        elif isinstance(cpm_expr, Comparison):
            lhs = cpm_expr.args[0]
            ortrhs = self.solver_var(cpm_expr.args[1])

            if isinstance(lhs, _NumVarImpl):
                # both are variables, do python comparison over ORT variables
                return self.ort_model.Add(eval_comparison(cpm_expr.name, self.solver_var(lhs), ortrhs))
            elif isinstance(lhs, Operator) and (lhs.name == 'sum' or lhs.name == 'wsum' or lhs.name == "sub"):
                # a BoundedLinearExpression LHS, special case, like in objective
                ortlhs = self._make_numexpr(lhs)
                # ortools accepts sum(x) >= y over ORT variables
                return self.ort_model.Add(eval_comparison(cpm_expr.name, ortlhs, ortrhs))
            elif cpm_expr.name == '==':
                # NumExpr == IV, supported by ortools (thanks to `only_numexpr_equality()` transformation)
                if lhs.name == 'min':
                    return self.ort_model.AddMinEquality(ortrhs, self.solver_vars(lhs.args))
                elif lhs.name == 'max':
                    return self.ort_model.AddMaxEquality(ortrhs, self.solver_vars(lhs.args))
                elif lhs.name == 'abs':
                    return self.ort_model.AddAbsEquality(ortrhs, self.solver_var(lhs.args[0]))
                elif lhs.name == 'mul':
                    return self.ort_model.AddMultiplicationEquality(ortrhs, self.solver_vars(lhs.args))
                elif lhs.name == 'div':
                    return self.ort_model.AddDivisionEquality(ortrhs, *self.solver_vars(lhs.args))
                elif lhs.name == 'element':
                    arr, idx = lhs.args
                    if is_int(idx): # OR-Tools does not handle all constant integer cases
                        idx = intvar(idx,idx)
                    # OR-Tools has slight different in argument order
                    return self.ort_model.AddElement(
                        self.solver_var(idx),
                        self.solver_vars(arr),
                        ortrhs
                    )
                elif lhs.name == 'mod':
                    # catch tricky-to-find ortools limitation
                    x,y = lhs.args
                    if get_bounds(y)[0] <= 0: # not supported, but result of modulo is agnositic to sign of second arg
                        y, link = get_or_make_var(-lhs.args[1], csemap=self._csemap)
                        self.add(link)
                    return self.ort_model.AddModuloEquality(ortrhs, *self.solver_vars([x,y]))
                elif lhs.name == 'pow':
                    # only `POW(b,2) == IV` supported, post as b*b == IV
                    if not is_num(lhs.args[1]):
                        raise NotSupportedError(f"OR-Tools does not support power constraints with variable as exponent, got {lhs}")
                    if lhs.args[1] == 2:
                        b = self.solver_var(lhs.args[0])
                        return self.ort_model.AddMultiplicationEquality(ortrhs, [b,b])
                    else: # need to create intermediate vars, post (((b * b) * b) * ...) * b == IV
                        b, n = lhs.args
                        new_lhs = 1
                        for exp in range(n):
                            new_lhs, new_cons = get_or_make_var(b * new_lhs, csemap=self._csemap)
                            self.add(new_cons)
                        return self.ort_model.Add(eval_comparison("==", self.solver_var(new_lhs), ortrhs))


            raise NotImplementedError(
                        "Not a known supported ORTools left-hand-side '{}' {}".format(lhs.name, cpm_expr))

        # base (Boolean) global constraints
        elif isinstance(cpm_expr, GlobalConstraint):

            if cpm_expr.name == 'alldifferent':
                return self.ort_model.AddAllDifferent(self.solver_vars(cpm_expr.args))
            elif cpm_expr.name == 'table':
                assert (len(cpm_expr.args) == 2)  # args = [array, table]
                array, table = cpm_expr.args
                array = self.solver_vars(array)
                # table needs to be a list of lists of integers
                return self.ort_model.AddAllowedAssignments(array, table)
            elif cpm_expr.name == 'negative_table':
                assert (len(cpm_expr.args) == 2)  # args = [array, table]
                array, table = cpm_expr.args
                array = self.solver_vars(array)
                return self.ort_model.AddForbiddenAssignments(array, table)
            elif cpm_expr.name == "regular":
                array, transitions, start, accepting = cpm_expr.args
                array = self.solver_vars(array)
                if len(accepting) == 0:
                    # no accepting state: no word is accepted (OR-Tools' AddAutomaton rejects an empty set of final states)
                    return self.ort_model.AddBoolOr([])
                return self.ort_model.AddAutomaton(array, cpm_expr.node_map[start], [cpm_expr.node_map[n] for n in accepting],
                                                   [(cpm_expr.node_map[src], label, cpm_expr.node_map[dst]) for src, label, dst in transitions])
            elif cpm_expr.name in ("cumulative", "cumulative_optional"):
                if cpm_expr.name == "cumulative_optional":
                    *args, is_present = cpm_expr.args
                else:
                    args, is_present = cpm_expr.args, None
                if len(args) == 4:
                    start, dur, demand, cap = args
                    end = None
                else:
                    start, dur, end, demand, cap = args
                is_present, pres_cons = self._get_task_presence(is_present, len(start), condition)
                self.add(pres_cons)

                # ensure duration is non-negative
                dur, dur_cons = get_nonneg_args(dur, is_present)
                self.add(dur_cons)
                # ensure demand is non-negative
                demand, demand_cons = get_nonneg_args(demand, is_present)
                self.add(demand_cons)
                # make interval variables
                tasks, task_cons = self._get_ort_intervals(start, dur, end, is_present)
                self.add(task_cons)

                return self.ort_model.AddCumulative(tasks, self.solver_vars(demand), self.solver_var(cap))

            elif cpm_expr.name in ("no_overlap", "no_overlap_optional"):
                if cpm_expr.name == "no_overlap_optional":
                    *args, is_present = cpm_expr.args
                else:
                    args, is_present = cpm_expr.args, None
                if len(args) == 2:
                    start, dur = args
                    end = None
                else:
                    start, dur, end = args
                is_present, pres_cons = self._get_task_presence(is_present, len(start), condition)
                self.add(pres_cons)

                # ensure duration is non-negative
                dur, dur_cons = get_nonneg_args(dur, is_present)
                self.add(dur_cons)
                # make interval variables
                tasks, task_cons = self._get_ort_intervals(start, dur, end, is_present)
                self.add(task_cons)

                if any(lb <= 0 <= ub for lb, ub in zip(*get_bounds(dur))):
                    # OR-Tools has strict semantics, see 'no_overlap'
                    return self.ort_model.AddCumulative(tasks, [1] * len(tasks), 1)
                return self.ort_model.AddNoOverlap(tasks)

            elif cpm_expr.name == "reservoir":
                start, demand, min_cap, max_cap = cpm_expr.args
                return self.ort_model.AddReservoirConstraint(
                        self.solver_vars(start), [int(d) for d in demand], int(min_cap), int(max_cap))
               
            elif cpm_expr.name == "reservoir_optional":
                start, demand, min_cap, max_cap, is_present = cpm_expr.args
                ort_present = []
                for p in is_present:
                    if isinstance(p, BoolVal):
                        ort_present.append(bool(p))
                    else:
                        ort_present.append(self.solver_var(p))
 
                return self.ort_model.AddReservoirConstraintWithActive(
                    self.solver_vars(start), [int(d) for d in demand], ort_present, int(min_cap), int(max_cap))

            elif cpm_expr.name == "circuit":
                # ortools has a constraint over the arcs, so we need to create these
                arc_vars = dict()
                extra_cons = []
                x = cpm_expr.args
                for i in range(len(cpm_expr.args)):
                    for j in range(len(cpm_expr.args)):
                        if i == j: # otherwise allows for subcircuits
                            continue
                        bv, cons = get_or_make_var(x[i] == j, csemap=self._csemap)
                        arc_vars[(i,j)] = bv
                        extra_cons.append(cons)
                self.add(extra_cons)
                ort_arcs = [(i,j, self.solver_var(b)) for (i,j), b in arc_vars.items()]
                return self.ort_model.AddCircuit(ort_arcs)
            elif cpm_expr.name == "circuit_arcs":
                assert isinstance(cpm_expr, CircuitArcs)
                lits = cpm_expr.args
                tails, heads = cpm_expr.tails, cpm_expr.heads
                ort_arcs = []
                for tail, head, lit in zip(tails, heads, lits):
                    ort_tail = cpm_expr.node_map[tail]
                    ort_head = cpm_expr.node_map[head]
                    # a true self-loop would drop the node; keep every node on the tour
                    if tail == head:
                        if is_true_cst(lit):
                            return self.ort_model.Add(False)
                        if not is_false_cst(lit):
                            self.add([lit == False] if condition is None else [condition.implies(lit == False)])
                        ort_arcs.append((ort_tail, ort_head, False))
                        continue
                    if is_true_cst(lit):
                        ort_lit = True
                    elif is_false_cst(lit):
                        ort_lit = False
                    else:
                        ort_lit = self.solver_var(lit)
                    ort_arcs.append((ort_tail, ort_head, ort_lit))
                return self.ort_model.AddCircuit(ort_arcs)
            elif cpm_expr.name == 'inverse':
                assert len(cpm_expr.args) == 2, "inverse() expects two args: fwd, rev"
                fwd, rev = self.solver_vars(cpm_expr.args)
                return self.ort_model.AddInverse(fwd, rev)
            elif cpm_expr.name == 'xor':
                args = cpm_expr.args
                if any(is_true_cst(a) for a in cpm_expr.args):
                    # replace with constant variable instead
                    if not hasattr(self, "_true_var"):
                        self._true_var = boolvar()
                        self.add(self._true_var)
                    args = [a if not is_true_cst(a) else self._true_var for a in cpm_expr.args]

                # remove false constants
                args = [a for a in args if not is_false_cst(a)]
                return self.ort_model.AddBoolXOr(self.solver_vars(args))
            else:
                raise NotImplementedError(f"Unknown global constraint {cpm_expr}, should be decomposed! "
                                          f"If you reach this, please report on github.")

        # unlikely base case: Boolean variable
        elif isinstance(cpm_expr, _BoolVarImpl):
            return self.ort_model.AddBoolOr([self.solver_var(cpm_expr)])

        # unlikely base case: True or False
        elif isinstance(cpm_expr, BoolVal):
            return self.ort_model.Add(cpm_expr.args[0])

        # a direct constraint, pass to solver
        elif isinstance(cpm_expr, DirectConstraint):
            return cpm_expr.callSolver(self, self.ort_model)

        # else
        raise NotImplementedError(cpm_expr)  # if you reach this... please report on github

    def _get_task_presence(self, is_present: Optional[ListLike[BoolExprLike]], n: int,
                           condition: Optional[_BoolVarImpl] = None) -> tuple[Optional[ListLike[BoolExprLike]], list[Expression]]:
        """Helper function to make the `n` tasks only present when `condition` holds.
        Optional tasks make the interval and non-negativity constraints conditional too,
        which enforcing the constraint alone would not.
        Returns the presence literals and the constraints defining them."""
        if condition is None:
            return is_present, []
        if is_present is None:
            return [condition] * n, []
        presence, cons = [], []
        for p in is_present:
            if isinstance(p, BoolVal):
                presence.append(condition if p else p)
            else:
                bv, bv_cons = get_or_make_var(p & condition, csemap=self._csemap)
                cons += bv_cons
                presence.append(bv)
        return presence, cons

    def _get_ort_intervals(self, start, duration, end=None, is_present=None):
        """Helper function to create tasks variables for use in Cumulative and NoOverlap constraints."""
        tasks = []
        cons = []
        for i, (cpm_s, cpm_d) in enumerate(zip(start, duration)):

            ort_s, ort_d = self.solver_vars([cpm_s, cpm_d])
            
            # handle optional intervals
            if is_present is not None:
                if isinstance(is_present[i], BoolVal):
                    ort_p = bool(is_present[i])
                else:
                    ort_p = self.solver_var(is_present[i])
            else:
                ort_p = None

            if end is None:
                if is_num(cpm_d): # duration is a constant, use special fixed size interval var
                    if ort_p is None:
                        tasks.append(self.ort_model.NewFixedSizeIntervalVar(ort_s, ort_d, f"interval_{cpm_s}-{cpm_d}"))
                    else:
                        tasks.append(self.ort_model.NewOptionalFixedSizeIntervalVar(ort_s, ort_d, ort_p, f"interval_{cpm_s}-{cpm_d}-{is_present[i]}"))
                else: # variable sized interval, need to make the end variable ourself
                    cpm_e, end_cons = get_or_make_var(cpm_s + cpm_d, csemap=self._csemap)
                    cons.extend(end_cons)
                    ort_e = self.solver_var(cpm_e)
                    if ort_p is None:
                        tasks.append(self.ort_model.NewIntervalVar(ort_s, ort_d, ort_e, f"interval_{cpm_s}-{cpm_d}-{cpm_e}"))
                    else:
                        tasks.append(self.ort_model.NewOptionalIntervalVar(ort_s, ort_d, ort_e, ort_p, f"interval_{cpm_s}-{cpm_d}-{cpm_e}-{is_present[i]}"))
            
            elif ort_p is None: # mandatory interval
                tasks.append(self.ort_model.NewIntervalVar(ort_s, ort_d, self.solver_var(end[i]), f"interval_{cpm_s}-{cpm_d}-{end[i]}"))
            else: # optional interval
                tasks.append(self.ort_model.NewOptionalIntervalVar(ort_s, ort_d, self.solver_var(end[i]), ort_p, f"interval_{cpm_s}-{cpm_d}-{end[i]}-{is_present[i]}"))
        
        return tasks, cons


    def solution_hint(self, cpm_vars:List[_NumVarImpl], vals:List[int|bool]):
        """
        OR-Tools supports warmstarting the solver with a feasible solution.

        More specifically, it will branch that variable on that value first if possible. This is known as 'phase saving' in the SAT literature, but then extended to integer variables.

        The solution hint does NOT need to satisfy all constraints, it should just provide reasonable default values for the variables. It can decrease solving times substantially, especially when solving a similar model repeatedly.

        :param cpm_vars: list of CPMpy variables
        :param vals: list of (corresponding) values for the variables
        """
        self.ort_model.ClearHints() # because add just appends

        cpm_vars = flatlist(cpm_vars)
        vals = flatlist(vals)
        assert (len(cpm_vars) == len(vals)), "Variables and values must have the same size for hinting"
        for (cpm_var, val) in zip(cpm_vars, vals):
            self.ort_model.AddHint(self.solver_var(cpm_var), val)


    def get_core(self):
        """
            For use with :func:`s.solve(assumptions=[...]) <solve()>`. Only meaningful if the solver returned UNSAT. In that case, ``get_core()`` returns a small subset of assumption variables that are unsat together.

            CPMpy will return only those variables that are False (in the UNSAT core)

            Note that there is no guarantee that the core is minimal, though this interface does open up the possibility to add more advanced Minimal Unsatisfiabile Subset algorithms on top. All contributions welcome!

            For pure OR-Tools example, see http://github.com/google/or-tools/blob/master/ortools/sat/samples/assumptions_sample_sat.py

            Requires ortools >= 8.2!!!
        """
        from ortools.sat.python import cp_model as ort
        assert (self.ort_status == ort.INFEASIBLE), "get_core(): solver must return UNSAT"
        assert (self.assumption_dict is not None),  "get_core(): requires a list of assumption variables, e.g. s.solve(assumptions=[...])"

        # use our own dict because of VarIndexToVarProto(0) bug in ort 8.2
        assum_idx = self.ort_solver.sufficient_assumptions_for_infeasibility()

        # return cpm_variables corresponding to ort_assum vars in UNSAT core
        return [self.assumption_dict[i] for i in assum_idx]

    # Mapping of parameter names to their enum types (for OR-Tools >= 9.15)
    # These parameters require enum values instead of integers
    _ENUM_PARAMS = {
        'search_branching': 'SearchBranching',
        'clause_cleanup_ordering': 'ClauseOrdering',
        'binary_minimization_algorithm': 'BinaryMinizationAlgorithm',
        'minimization_algorithm': 'ConflictMinimizationAlgorithm',
    }

    def _convert_to_enum(self, param_name, value):
        """
        Convert integer values to enum values for parameters that require enums (OR-Tools >= 9.15).
        Returns the value unchanged if no conversion is needed.
        """
        import numpy as np

        if param_name not in self._ENUM_PARAMS:
            return value
        # Check for int or numpy integer types
        if not isinstance(value, (int, np.integer)):
            return value  # Already an enum or other type

        # Get the enum class from SatParameters
        try:
            from ortools.sat.python.cp_model_helper import SatParameters
            enum_class = getattr(SatParameters, self._ENUM_PARAMS[param_name])
            # Convert integer to enum member by value
            return enum_class(int(value))  # Convert np.int64 to int first
        except (ImportError, AttributeError, ValueError):
            # Fall back to integer if enum conversion fails (older OR-Tools versions)
            warnings.warn(f"Failed to convert {param_name} to enum: {value}")
            return value

    @classmethod
    def tunable_params(cls):
        """
            Suggestion of tunable hyperparameters of the solver.
            List compiled based on a conversation with OR-tools' Laurent Perron (issue #138).
        """
        return {
            # 'use_branching_in_lp': [False, True], # removed in OR-tools >= v9.9
            'optimize_with_core' : [False, True],
            'search_branching': [0,1,2,3,4,5,6],
            'boolean_encoding_level' : [0,1,2,3],
            'linearization_level': [0, 1, 2],
            'core_minimization_level' : [0,1,2], # new in OR-tools>= v9.8
            'cp_model_probing_level': [0, 1, 2, 3],
            'cp_model_presolve' : [False, True],
            'clause_cleanup_ordering' : [0,1],
            'binary_minimization_algorithm' : [0,1,2,3,4],
            'minimization_algorithm' : [0,1,2,3],
            'use_phase_saving' : [False, True]
        }

    @classmethod
    def default_params(cls):
        return {
            # 'use_branching_in_lp': False, # removed in OR-tools >= v9.9
            'optimize_with_core': False,
            'search_branching': 0,
            'boolean_encoding_level': 1,
            'linearization_level': 1,
            'core_minimization_level': 2,# new in OR-tools>=v9.8
            'cp_model_probing_level': 2,
            'cp_model_presolve': True,
            'clause_cleanup_ordering': 0,
            'binary_minimization_algorithm': 1,
            'minimization_algorithm': 2,
            'use_phase_saving': True
        }


# solvers are optional, so this file should be interpretable
# even if ortools is not installed...
try:
    from ortools.sat.python import cp_model as ort
    import time


    class OrtSolutionCounter(ort.CpSolverSolutionCallback):
        """
        Native ortools callback for solution counting.

        It is based on ortools' built-in `ObjectiveSolutionPrinter`
        but with output printing being optional

        use with CPM_ortools as follows:

        .. code-block:: python

            cb = OrtSolutionCounter()
            s.solve(enumerate_all_solutions=True, solution_callback=cb)

        then retrieve the solution count with ``cb.solution_count()``

        Arguments:
            verbose (bool, default: False): whether to print info on every solution found
    """

        def __init__(self, verbose=False):
            super().__init__()
            self.__solution_count = 0
            self.__verbose = verbose
            if self.__verbose:
                self.__start_time = time.time()

        def on_solution_callback(self):
            """Called on each new solution."""
            if self.__verbose:
                current_time = time.time()
                obj = self.ObjectiveValue()
                print('Solution %i, time = %0.2f s, objective = %i' %
                      (self.__solution_count, current_time - self.__start_time, obj))
            self.__solution_count += 1

        def solution_count(self):
            """Returns the number of solutions found."""
            return self.__solution_count

    class OrtSolutionPrinter(OrtSolutionCounter):
        """
            Native OR-Tools callback for solution printing.

            Subclasses :class:`OrtSolutionCounter`, see those docs too.

            Use with :class:`CPM_ortools` as follows:

            .. code-block:: python

                cb = OrtSolutionPrinter(s, display=vars)
                s.solve(enumerate_all_solutions=True, solution_callback=cb)

            For multiple variables (single or NDVarArray), use:
            ``cb = OrtSolutionPrinter(s, display=[v, x, z])``.

            For a custom print function, use for example:

            .. code-block:: python

                def myprint():
                    print(f"x0={x[0].value()}, x1={x[1].value()}")
                    cb = OrtSolutionPrinter(s, printer=myprint)

            Optionally retrieve the solution count with ``cb.solution_count()``.

            Arguments:
                verbose (bool, default = False): whether to print info on every solution found
                display: either a list of CPMpy expressions, OR a callback function, called with the variables after value-mapping
                            default/None: nothing displayed
                solution_limit (default = None): stop after this many solutions
        """
        def __init__(self, solver, display=None, solution_limit=None, verbose=False):
            super().__init__(verbose)
            self._solution_limit = solution_limit
            self._solver = solver
            # we only need the cpmpy->solver varmap from the solver
            self._varmap = solver._varmap
            # identify which variables to populate with their values
            self._cpm_vars = []
            self._display = display
            if isinstance(display, Expression) or is_any_list(display):
                self._cpm_vars = get_variables(display)
            elif callable(display):
                # might use any, so populate all (user) variables with their values
                self._cpm_vars = solver.user_vars

            # OR-Tools enumerates all variables, skip solutions that only differ in auxiliary variables
            self._ort_user_vars = solver.solver_vars(list(solver.user_vars))
            has_aux_vars = len(solver.ort_model.Proto().variables) > len(self._ort_user_vars)
            self._seen = set() if has_aux_vars else None

        def on_solution_callback(self):
            """Called on each new solution."""
            if self._seen is not None:
                sol = tuple(self.Value(v) for v in self._ort_user_vars)
                if sol in self._seen:
                    return
                self._seen.add(sol)
            super().on_solution_callback()
            if len(self._cpm_vars):
                # populate values before printing
                for cpm_var in self._cpm_vars:
                    if isinstance(cpm_var, _BoolVarImpl):
                        cpm_var._value = bool(self.Value(self._varmap[cpm_var.name]))
                    elif isinstance(cpm_var, _IntVarImpl):
                        cpm_var._value = self.Value(self._varmap[cpm_var.name])
                    else:
                        raise NotImplementedError(f"Unexpected variable type {type(cpm_var)}")

                self._solver.print_display(self._display)

            # check for count limit
            if self.solution_count() == self._solution_limit:
                self.StopSearch()

except ImportError:
    pass  # Ok, no ortools installed...
