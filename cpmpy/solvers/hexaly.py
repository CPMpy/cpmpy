#!/usr/bin/env python
#-*- coding:utf-8 -*-
##
## hexaly.py
##
"""
    Interface to Hexaly's API

    Hexaly is a global optimization solver that supports nonlinear and a few global constraints.

    Always use :func:`cp.SolverLookup.get("hexaly") <cpmpy.solvers.utils.SolverLookup.get>` to instantiate the solver object.

    ============
    Installation
    ============

    Requires that the 'hexaly' python package is installed:

    .. code-block:: console

        $ pip install hexaly -i https://pip.hexaly.com                
    
    It also requires to install the Hexaly Optimizer with a Hexaly license (for example a free academic license)
    You can read more about available licences at https://www.hexaly.com/

    See detailed installation instructions at:
    https://www.hexaly.com/docs/last/installation/pythonsetup.html

    The rest of this documentation is for advanced users.

    ===============
    List of classes
    ===============

    .. autosummary::
        :nosignatures:

        CPM_hexaly

    ==============
    Module details
    ==============

    Supports :class:`~cpmpy.expressions.globalfunctions.FloatSum` objectives.
"""

from typing import Optional, List
import time
import warnings

from .solver_interface import SolverInterface, SolverStatus, ExitStatus, Callback
from ..expressions.core import Expression, Comparison, Operator, BoolVal, NestedBoolExprLike
from ..expressions.globalconstraints import GlobalConstraint, DirectConstraint
from ..expressions.globalfunctions import GlobalFunction, FloatSum
from ..expressions.variables import _BoolVarImpl, NegBoolView, _IntVarImpl, _NumVarImpl
from ..expressions.utils import argval, argvals, is_num, is_any_list, eval_comparison, flatlist, is_int
from ..transformations.get_variables import get_variables
from ..transformations.normalize import toplevel_list
from ..transformations.decompose_global import decompose_in_tree, decompose_objective
from ..transformations.safening import no_partial_functions


class CPM_hexaly(SolverInterface):
    """
    Interface to Hexaly's API

    Creates the following attributes (see parent constructor for more):

    - hex_model: object, Hexaly's model object
    - hex_solver: object, Hexaly's solver object (to solve hex_model)

    Documentation of the solver's own Python API:
    https://www.hexaly.com/docs/last/pythonapi/index.html
    """

    supported_global_constraints = frozenset({"min", "max", "abs", "mul", "div", "pow", "element", "nvalue", "nvalue_except",  # no mod, CPMpy rounds towards zero
                                                   "alldifferent", "xor"}) 
    supported_reified_global_constraints = frozenset({"alldifferent", "xor"})
    supported_half_reified_global_constraints = supported_reified_global_constraints


    @staticmethod
    def supported():
        return CPM_hexaly.installed() and CPM_hexaly.license_ok()

    @staticmethod
    def installed():
        try:
            import hexaly as hex
            return True
        except ModuleNotFoundError: # if solver's Python package is not installed
            return False
        except Exception as e:
            raise e

    @staticmethod
    def license_ok():
        if not CPM_hexaly.installed():
            warnings.warn(
                f"License check failed, python package 'hexaly' is not installed! Please check 'CPM_hexaly.installed()' before attempting to check license.")
            return False
        else:
            try:
                from hexaly.optimizer import HexalyOptimizer
                HexalyOptimizer()
                return True
            except Exception as e:
                warnings.warn(f"Problem encountered with Hexaly license: {e}.")
                return False

    @classmethod
    def version(cls) -> Optional[str]:
        """
        Returns the installed version of the solver's Python API.
        """
        from importlib.metadata import version, PackageNotFoundError
        try:
            return version('hexaly')
        except PackageNotFoundError:
            return None

    def __init__(self, cpm_model=None, subsolver=None):
        """
        Constructor of the native solver object

        Arguments:
        - cpm_model: Model(), a CPMpy Model() (optional)
        - subsolver: str, name of a subsolver (optional)
        """

        if not self.installed():
            raise ModuleNotFoundError("CPM_hexaly: Install the python package 'cpmpy[hexaly]' to use this solver interface.") 
        elif not self.license_ok():
            raise ModuleNotFoundError("CPM_hexaly: No license found or a problem occurred during license check. Make sure your license is activated!")

        from hexaly.optimizer import HexalyOptimizer

        assert subsolver is None # hexaly does not have subsolvers

        # initialise the native solver object
        self.hex_solver = HexalyOptimizer()
        self.hex_solver.param.verbosity = 0
        self.hex_model = self.hex_solver.model
        self.objective_ = None

        # initialise everything else and post the constraints/objective
        super().__init__(name="hexaly", cpm_model=cpm_model)

    @property
    def native_model(self):
        return self.hex_model

    def solve(self, time_limit:Optional[float]=None, solution_callback=None, display:Optional[Callback]=None, **kwargs):
        """
            Call the Hexaly solver

            Arguments:
                time_limit:  maximum solve time in seconds (float, optional)
                solution_callback:             Hexaly callback registered on ``TIME_TICKED``.
                                               Takes precedence over ``display`` when both are set.
                display:                       generic solution callback for use during optimization.
                                               either a list of CPMpy expressions, OR a callback function which
                                               gets called after the variable-value mapping of the intermediate solution.
                                               default/None: nothing is displayed
                kwargs:                        any keyword argument, sets parameters of solver object

            Arguments that correspond to solver parameters:

            - nb_threads: number of threads used to parallelize the search.
            - iteration_limit: max number of iterations
            - verbosity: verbosity level

            full list of parameters available at:
            https://www.hexaly.com/docs/last/pythonapi/optimizer/hxparam.html
        """
        from hexaly.optimizer import HxObjectiveDirection

        # ensure all vars are known to solver
        self.solver_vars(list(self.user_vars))

        if time_limit is not None:
            if time_limit < 0:
                raise ValueError(f"Time limit must be positive but was {time_limit}")
            self.hex_solver.param.time_limit = int(time_limit)  # hexaly does not support float time limit

        # register solution callback
        callback = None
        if solution_callback is not None:
            callback = solution_callback
        elif display is not None:
            callback = HexSolutionPrinter(self, display)
        if callback is not None:
            from hexaly.optimizer import HxCallbackType
            self.hex_solver.add_callback(HxCallbackType.TIME_TICKED, callback)

        # set solver parameters
        for arg, val in kwargs.items():
            setattr(self.hex_solver.param, arg, val)

        if self.objective_ is None: # set dummy objective for satisfaction problems
            self.hex_model.add_objective(0, HxObjectiveDirection.MINIMIZE)

        # new status, translate runtime
        t0 = time.time()
        self.hex_model.close() # model must be closed
        self.hex_solver.solve()
        self.hex_sol = self.hex_solver.get_solution()
        self.cpm_status = SolverStatus(self.name)
        self.cpm_status.solve_time = time.time() - t0 # wallclock time in (float) seconds

        # unregister solution callback
        if callback is not None:
            self.hex_solver.remove_callback(HxCallbackType.TIME_TICKED, callback)

        # Translate solver exit status to CPMpy exit status
        # CSP:                         COP:
        # ├─ sat -> FEASIBLE           ├─ optimal -> OPTIMAL
        # ├─ unsat -> UNSATISFIABLE    ├─ sub-optimal -> FEASIBLE
        # └─ timeout -> UNKNOWN        ├─ unsat -> UNSATISFIABLE
        #                              └─ timeout -> UNKNOWN

        from hexaly.optimizer import HxSolutionStatus
        if self.hex_sol.status == HxSolutionStatus.INCONSISTENT:
            self.cpm_status.exitstatus = ExitStatus.UNSATISFIABLE
        elif self.hex_sol.status == HxSolutionStatus.INFEASIBLE:
            self.cpm_status.exitstatus = ExitStatus.UNKNOWN
        elif self.hex_sol.status == HxSolutionStatus.FEASIBLE:
            self.cpm_status.exitstatus = ExitStatus.FEASIBLE
        elif self.hex_sol.status == HxSolutionStatus.OPTIMAL:
            if self.objective_ is None:
                self.cpm_status.exitstatus = ExitStatus.FEASIBLE
            else:
                self.cpm_status.exitstatus = ExitStatus.OPTIMAL
        else:  # another?
            raise NotImplementedError(self.hex_sol.status)  # a new status type was introduced, please report on github

        # True/False depending on self.cpm_status
        has_sol = self._solve_return(self.cpm_status)

        # translate solution values (of user specified variables only)
        self.objective_value_ = None
        if has_sol:
            # fill in variable values
            for cpm_var in self.user_vars:
                sol_var = self.solver_var(cpm_var)
                if cpm_var.is_bool():
                    cpm_var._value = bool(self.hex_sol.get_value(sol_var))
                else:
                    cpm_var._value = round(self.hex_sol.get_value(sol_var))

            if self.has_objective():
                assert self.objective_ is not None
                val = self.objective_.value()
                if val is not None and round(val) == val:
                    self.objective_value_ = int(val)
                else:  # FloatSum, float value must be read through FloatSum.value()
                    self.objective_value_ = None

        else: # clear values of variables
            for cpm_var in self.user_vars:
                cpm_var.clear()

        # now open model again, we might want to add new constraints after
        self.hex_model.open()

        if self.objective_ is None:
            self.hex_model.remove_objective(0) # reset to not have any objectives

        return has_sol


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
                    # special case, negative-bool-view, work directly on var inside the view
                    revar = ~self.solver_var(cpm_var._bv)
                else:
                    revar = self.hex_model.bool()
                    revar.set_name(name)
            else:
                revar = self.hex_model.int(cpm_var.lb, cpm_var.ub)
                revar.set_name(name)
            
            self._varmap[name] = revar
            return revar

        if is_int(cpm_var):  # shortcut, eases posting constraints
            return cpm_var

        raise NotImplementedError("Not a known var {}".format(cpm_var))


    def minimize(self, expr: Expression | FloatSum) -> None:
        self.objective(expr, minimize=True)

    def maximize(self, expr: Expression | FloatSum) -> None:
        self.objective(expr, minimize=False)

    def objective(self, expr: Expression | FloatSum, minimize: bool = True) -> None:
        """
            Post the given expression to the solver as objective to minimize/maximize

            'objective()' can be called multiple times, only the last one is stored

            (technical side note: any constraints created during conversion of the objective

            are permanently posted to the solver)
        """
        from hexaly.optimizer import HxObjectiveDirection

        self.objective_ = expr

        if isinstance(expr, FloatSum):
            ws, vs, const = expr.components()
            self.user_vars.update(vs)  # save user variables
            hex_obj = self.hex_model.sum(float(c) * self._hex_expr(t) for c, t in zip(ws, vs)) + const
        else:
            get_variables(expr, collect=self.user_vars)
            obj, decomp_cons = decompose_objective(
                expr,
                supported=self.supported_global_constraints,
                supported_reified=self.supported_reified_global_constraints,
                csemap=self._csemap,
            )
            self.add(decomp_cons, user_vars=False)
            hex_obj = self._hex_expr(obj)

        # make objective function or variable and post
        while self.hex_model.nb_objectives > 0: # remove prev objective(s)
            self.hex_model.remove_objective(0)
        if minimize:
            self.hex_model.add_objective(hex_obj,HxObjectiveDirection.MINIMIZE)
        else:
            self.hex_model.add_objective(hex_obj,HxObjectiveDirection.MAXIMIZE)

    def has_objective(self):
        return self.objective_ is not None


    # `add()` first calls `transform()`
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
        # apply transformations
        cpm_cons = toplevel_list(cpm_expr)
        cpm_cons = no_partial_functions(cpm_cons, safen_toplevel={"nd_element"})
        cpm_cons = decompose_in_tree(cpm_cons,
                                     supported=self.supported_global_constraints,
                                     supported_reified=self.supported_reified_global_constraints,
                                     supported_half_reified=self.supported_half_reified_global_constraints,
                                     csemap=self._csemap)
        return cpm_cons

    def add(self, cpm_expr: NestedBoolExprLike, user_vars: bool = True) -> "CPM_hexaly":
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
                user_vars (bool): whether the variables of `cpm_expr` are user variables (default: True).
                    Internal: solver interfaces set it to False for the constraints they create themselves.

            Returns:
                self
        """
        # add new user vars to the set
        if user_vars:
            get_variables(cpm_expr, collect=self.user_vars)

        # transform and post the constraints
        for con in self.transform(cpm_expr):
            hex_expr = self._hex_expr(con)
            self.hex_model.add_constraint(hex_expr)

        return self
    __add__ = add  # avoid redirect in superclass

    def _hex_expr(self, cpm_expr):

        # get transformed constraint

        if is_any_list(cpm_expr):
            return [self._hex_expr(expr) for expr in cpm_expr]

        # constants
        if isinstance(cpm_expr, BoolVal):
            return bool(cpm_expr)
        if is_num(cpm_expr):
            return cpm_expr
        # variables
        if isinstance(cpm_expr, _NumVarImpl):
            return self.solver_var(cpm_expr)

        if isinstance(cpm_expr, Operator):
            if cpm_expr.name == "and":
                return self.hex_model.and_(self._hex_expr(cpm_expr.args))
            if cpm_expr.name == "or":
                return self.hex_model.or_(self._hex_expr(cpm_expr.args))
            if cpm_expr.name == "not":
                return ~self._hex_expr(cpm_expr.args[0])
            if cpm_expr.name == "->":
                cond, subexpr = cpm_expr.args
                return self._hex_expr(~cond | subexpr) # post as disjunction
            if cpm_expr.name == "sum":
                return self.hex_model.sum(self._hex_expr(cpm_expr.args))
            if cpm_expr.name == "wsum":
                weights, args = cpm_expr.args
                return self.hex_model.sum([w * a for w,a in zip(weights, self._hex_expr(args))])
            if cpm_expr.name == "sub":
                a,b = self._hex_expr(cpm_expr.args)
                return a - b
            if cpm_expr.name == "-":
                return -self._hex_expr(cpm_expr.args[0])
            raise ValueError(f"Unknown operator {cpm_expr}")

        elif isinstance(cpm_expr, Comparison):
            x,y = self._hex_expr(cpm_expr.args)
            return eval_comparison(cpm_expr.name, x,y)

        elif isinstance(cpm_expr, GlobalConstraint):
            if cpm_expr.name == "alldifferent":
                hex_arr = self.hex_model.array(self._hex_expr(cpm_expr.args))
                return self.hex_model.count(self.hex_model.distinct(hex_arr)) == len(cpm_expr.args)
            if cpm_expr.name == "xor":
                return self.hex_model.xor(self._hex_expr(cpm_expr.args))
            raise ValueError(f"Global constraint {cpm_expr} is not supported by hexaly")

        elif isinstance(cpm_expr, GlobalFunction):
            if cpm_expr.name == "nvalue":
                hex_arr = self.hex_model.array(self._hex_expr(cpm_expr.args))
                return self.hex_model.count(self.hex_model.distinct(hex_arr))
            if cpm_expr.name == "nvalue_except":
                arr, n = cpm_expr.args
                arr = flatlist(arr)
                n = argval(n)
                hex_arr = self.hex_model.array(self._hex_expr(arr))
                nv = self.hex_model.count(self.hex_model.distinct(hex_arr))
                if len(arr) == 0:
                    return nv
                appears = self.hex_model.or_(*(self._hex_expr(a == n) for a in arr))
                return nv - self.hex_model.iif(appears, 1, 0)
            if cpm_expr.name == "element":
                hex_arr = self.hex_model.array(self._hex_expr(cpm_expr.args[0]))
                idx = self._hex_expr(cpm_expr.args[1])
                return self.hex_model.at(hex_arr,idx)
            if cpm_expr.name == "abs":
                return self.hex_model.abs(self._hex_expr(cpm_expr.args[0]))
            if cpm_expr.name == "mul":
                a, b = self._hex_expr(cpm_expr.args)
                return a * b
            if cpm_expr.name == "min":
                return self.hex_model.min(*self._hex_expr(cpm_expr.args))
            if cpm_expr.name == "max":
                return self.hex_model.max(*self._hex_expr(cpm_expr.args))
            if cpm_expr.name == "div":
                a, b = self._hex_expr(cpm_expr.args)
                # ensure we are rounding towards zero
                return self.hex_model.iif((a >= 0) & (b >= 0), self.hex_model.floor(a / b), # result is positive
                       self.hex_model.iif((a <= 0) & (b <= 0), self.hex_model.floor(a / b), # result is positive
                       self.hex_model.iif((a >= 0) & (b <= 0), self.hex_model.ceil(a / b), # result is negative
                       self.hex_model.iif((a <= 0) & (b >= 0), self.hex_model.ceil(a / b), 0)))) # result is negative
            if cpm_expr.name == "pow":
                a, b = self._hex_expr(cpm_expr.args)
                return a ** b
            raise ValueError(f"Global function {cpm_expr} is not supported by hexaly")

        elif isinstance(cpm_expr, DirectConstraint):
            return cpm_expr.callSolver(self, self.hex_model)

        raise NotImplementedError(f"Unexpected expression {cpm_expr}")

    
    def solveAll(self, display:Optional[Callback]=None, time_limit:Optional[float]=None, solution_limit:Optional[int]=None, call_from_model=False, **kwargs):
        """
            A shorthand to (efficiently) compute all solutions, map them to CPMpy and optionally display the solutions.

            Arguments:
                display: either a list of CPMpy expressions, OR a callback function, called with the variables after value-mapping
                        default/None: nothing displayed
                solution_limit: stop after this many solutions (default: None)
                time_limit (float):   maximum solve time in seconds

            Returns: 
                number of solutions found

            .. note::
                Hexaly does not support exhaustive search to find all solutions. Set `time_limit` to do a limited search.
        """
        if time_limit is None:
            raise ValueError("Hexaly does not support exhaustive search to find all solutions. "
                             "Set time limit to do a limited search")

        return super(CPM_hexaly, self).solveAll(display, time_limit, solution_limit, call_from_model, **kwargs)


    def solution_hint(self, cpm_vars:List[_NumVarImpl], vals:List[int|bool]):
        from hexaly.optimizer import HxObjectiveDirection
        if self.objective_ is None: # set dummy objective, otherwise cannot close model
            self.hex_model.add_objective(0, HxObjectiveDirection.MINIMIZE)

        cpm_vars = flatlist(cpm_vars)
        vals = flatlist(vals)

        self.hex_model.close() # must be closed before we can set a solution hint
        for hex_var, val in zip(self.solver_vars(cpm_vars), vals):
            hex_var.value = val
        self.hex_model.open() # re-open

    def __del__(self):
        # release lock on licence file
        if hasattr(self, "hex_solver"):
            self.hex_solver.delete()



class HexSolutionPrinter:
    """
    Native Hexaly callback for solution printing.

    Use with :class:`CPM_hexaly` as follows:

    .. code-block:: python

        cb = HexSolutionPrinter(s, display=vars)
        s.solve(solution_callback=cb)

    For multiple variables (single or NDVarArray), use:
    
    .. code-block:: python
        cb = HexSolutionPrinter(s, display=[v, x, z])

    For a custom print function, use for example:
            
    .. code-block:: python

        def myprint():
            print(f"x0={x[0].value()}, x1={x[1].value()}")
        
        cb = HexSolutionPrinter(s, display=myprint)

    Optionally retrieve the solution count with ``cb.solution_count()``.

    Arguments:
        verbose (bool, default = False): whether to print info on every solution found 
        display: either a list of CPMpy expressions, OR a callback function, called with the variables after value-mapping
                    default/None: nothing displayed
        solution_limit (default = None): stop after this many solutions 
    """
    def __init__(self, solver:CPM_hexaly, display:Optional[Callback]=None, solution_limit:Optional[int]=None, verbose:bool=False):
        self.__last_best_value = None
        self.__solution_count = 0

        self._solver = solver  # store solver reference to access _varmap
        self._cpm_vars = []
        self._display = display
        self._solution_limit = solution_limit
        self._verbose = verbose
        if isinstance(display, Expression) or is_any_list(display):
            self._cpm_vars = get_variables(display)
        elif callable(display):
            # might use any, so populate all (user) variables with their values
            self._cpm_vars = solver.user_vars

    def on_solution_callback(self, optimizer, cb_type):
        """Called on each new solution."""
        # check if solution with different objective (or if verbose)
        obj = optimizer.model.objectives[0]
        if (self.__solution_count == 0) or (obj.value != self.__last_best_value) or (self._verbose):

            # if "display" target has been provided
            if len(self._cpm_vars):
                # get current solution from optimizer
                hex_sol = optimizer.get_solution()
                # populate values before printing
                for cpm_var in self._cpm_vars:
                    if isinstance(cpm_var, _BoolVarImpl):
                        hex_var = self._solver.solver_var(cpm_var)
                        cpm_var._value = bool(hex_sol.get_value(hex_var))
                    elif isinstance(cpm_var, _IntVarImpl):
                        hex_var = self._solver.solver_var(cpm_var)
                        cpm_var._value = round(hex_sol.get_value(hex_var))
                    else:
                        raise NotImplementedError(f"Unexpected variable type {type(cpm_var)}")
                if self._solver.has_objective():
                    assert self._solver.objective_ is not None
                    val = self._solver.objective_.value()
                    if val is not None and round(val) == val:
                        self._solver.objective_value_ = int(val)
                    else:  # FloatSum, float value must be read through FloatSum.value()
                        self._solver.objective_value_ = None

                self._solver.print_display(self._display)
                
            # update data
            self.__solution_count += 1
            self.__last_best_value = obj.value

            # check for count limit
            if self.solution_count() == self._solution_limit:
                optimizer.stop()

    def solution_count(self):
        return self.__solution_count

    def __call__(self, optimizer, cb_type):
        """Make HexSolutionPrinter callable so it can be used directly as callback."""
        return self.on_solution_callback(optimizer, cb_type)

    

    
