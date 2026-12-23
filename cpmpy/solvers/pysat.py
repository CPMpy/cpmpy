#!/usr/bin/env python
#-*- coding:utf-8 -*-
##
## pysat.py
##
"""
    Interface to PySAT's API

    PySAT is a Python (2.7, 3.4+) toolkit, which aims at providing a simple and unified
    interface to a number of state-of-art Boolean satisfiability (SAT) solvers as well as
    to a variety of cardinality and pseudo-Boolean encodings.
    (see https://pysathq.github.io/)

    .. warning::
        This solver can only be used if the model only uses Boolean variables.
        It does not support optimization.
    
    Always use :func:`cp.SolverLookup.get("pysat") <cpmpy.solvers.utils.SolverLookup.get>` to instantiate the solver object.

    ============
    Installation
    ============

    Requires that the 'python-sat' package is installed:

    .. code-block:: console

        $ pip install python-sat

    If you want to also solve pseudo-Boolean constraints, you should also install its optional dependency 'pypblib', as follows:

    .. code-block:: console

        $ pip install pypblib

    See detailed installation instructions at:
    https://pysathq.github.io/installation

    Proof logging (DRUP/DRAT) is available for some PySAT subsolvers.
    Enable it with ``cp.SolverLookup.get("pysat", model, proof="path/to/proof")``.
    ``solve()`` writes ``path/to/proof.cnf`` and ``path/to/proof.drat``.
    Check the proof with :meth:`CPM_pysat.verify` and an external checker such as ``drat-trim``.

    The rest of this documentation is for advanced users.

    ===============
    List of classes
    ===============

    .. autosummary::
        :nosignatures:

        CPM_pysat

    ==============
    Module details
    ==============
"""
from threading import Timer
from typing import Optional, List, Iterable, Set
import warnings

from .solver_interface import SolverInterface, SolverStatus, ExitStatus
from ..exceptions import NotSupportedError
from ..expressions.core import Expression, Comparison, Operator, BoolVal, NestedBoolExprLike
from ..expressions.variables import _NumVarImpl, _BoolVarImpl, _IntVarImpl, NegBoolView
from ..expressions.globalconstraints import DirectConstraint
from ..transformations.linearize import only_positive_coefficients, decompose_linear
from ..expressions.utils import flatlist, is_int
from ..transformations.get_variables import get_variables
from ..transformations.flatten_model import flatten_constraint
from ..transformations.linearize import linearize_constraint, linearize_reified_variables
from ..transformations.negation import push_down_negation
from ..transformations.normalize import toplevel_list, simplify_boolean
from ..transformations.reification import only_implies, only_bv_reifies
from ..transformations.safening import no_partial_functions
from ..transformations.int2bool import int2bool, _encode_int_var, _decide_encoding, replace_int_user_vars

class CPM_pysat(SolverInterface):
    """
    Interface to PySAT's API.

    Creates the following attributes (see parent constructor for more):

    - ``pysat_vpool``: a pysat.formula.IDPool for the variable mapping
    - ``pysat_solver``: a pysat.solver.Solver() (default: glucose4)
    - ``ivarmap``: a mapping from integer variables to their encoding for `int2bool`
    - ``encoding``: the encoding used for `int2bool`, choose from ("auto", "direct", "order", or "binary"). Set to "auto" but can be changed in the solver object.
    - ``_proof``: optional path prefix of the last proof log (``<proof>.cnf`` and ``<proof>.drat``)

    The :class:`~cpmpy.expressions.globalconstraints.DirectConstraint`, when used, calls a function on the ``pysat_solver`` object.

    Documentation of the solver's own Python API:
    https://pysathq.github.io/docs/html/api/solvers.html

    .. note::
        CPMpy uses 'model' to refer to a constraint specification,
        the PySAT docs use 'model' to refer to a solution.

    """

    supported_global_constraints = frozenset()
    supported_reified_global_constraints = frozenset()
    _proof = None

    @staticmethod
    def supported():
        # try to import the package
        try:
            import pysat
            # there is actually a non-related 'pysat' package
            # while we need the 'python-sat' package, some more checks:
            from pysat.formula import IDPool
            from pysat.solvers import Solver

            from pysat import card
            CPM_pysat._card = card  # native

            # try to import pypblib and avoid ever re-import by setting `_pb`
            if not hasattr(CPM_pysat, ("_pb")):
                try:
                    import pypblib # first do import ourself, to ensure we have the right exception if not present
                    from pysat import pb  # require pypblib
                    """The `pysat.pb` module if its dependency `pypblib` installed, `None` if we have not checked it yet, or `False` if we checked and it is *not* installed"""
                    CPM_pysat._pb = pb
                except (ModuleNotFoundError, NameError):  # pysat returns the wrong error type (latter i/o former)
                    CPM_pysat._pb = None  # not installed, avoid reimporting

            return True
        except ModuleNotFoundError:
            return False
        except Exception as e:
            raise e

    @staticmethod
    def solvernames(**kwargs):
        """
            Returns solvers supported by PySAT on your system
        """
        if CPM_pysat.supported():
            from pysat.solvers import SolverNames
            names = []
            for name, attr in vars(SolverNames).items():
                if not name.startswith('__') and isinstance(attr, tuple):
                    if name not in attr:
                        name = attr[-1]
                    names.append(name)  
            return names
        else:
            warnings.warn("PySAT is not installed or not supported on this system.")
            return []
        
    @staticmethod
    def solverversion(subsolver:str) -> Optional[str]:
        """
        Returns the version of the requested subsolver.

        Arguments:
            subsolver (str): name of the subsolver

        Returns:
            Version number of the subsolver if installed, else None 
    
        Pysat currently does not provide accessible subsolver version numbers.
        """
        # Could try to extract them from solver name, but even then the minor revision numbers are missing
        return None
    
    @staticmethod
    def version() -> Optional[str]:
        """
        Returns the installed version of the solver's Python API.
        """
        from importlib.metadata import version, PackageNotFoundError
        try:
            return version('python-sat')
        except PackageNotFoundError:
            return None

    def __init__(self, cpm_model=None, subsolver=None, proof=None):
        """
        Constructor of the native solver object

        Requires a CPMpy model as input, and will create the corresponding
        PySAT clauses and solver object

        Only supports satisfaction problems (no objective)

        Arguments:
            cpm_model (Model(), a CPMpy Model(), optional):
            subsolver (str, name of the pysat solver, e.g. glucose4):  see .solvernames() to get the list of available solver(names)
            proof (str, optional): path prefix for the proof log (writes ``<proof>.cnf`` and ``<proof>.drat``)
        """
        if not self.supported():
            raise ModuleNotFoundError("CPM_pysat: Install the python package 'cpmpy[pysat]' (recommended), or otherwise 'python-sat' if you do not require 'pblib' to encode (weighted) sums.")
        if cpm_model and cpm_model.objective_ is not None:
            raise NotSupportedError("CPM_pysat: only satisfaction, does not support an objective function")

        from pysat.formula import IDPool
        from pysat.solvers import Solver

        # determine subsolver
        if subsolver is None or subsolver == 'pysat':
            # default solver
            subsolver = "glucose4" # something recent...
        elif subsolver.startswith('pysat:'):
            subsolver = subsolver[6:] # strip 'pysat:'

        # initialise the native solver object
        self._proof = proof
        self._proof_clauses = []
        self.pysat_vpool = IDPool()
        solver_kwargs = dict(use_timer=True, name=subsolver)
        if proof is not None:
            solver_kwargs["with_proof"] = True
        try:
            self.pysat_solver = Solver(**solver_kwargs)
        except NotImplementedError as e:
            raise NotSupportedError(f"PySAT subsolver '{subsolver}' does not support proof logging") from e
        self.ivarmap = dict()  # for the integer to boolean encoders
        self.encoding = "auto"

        # initialise everything else and post the constraints/objective
        super().__init__(name="pysat:"+subsolver, cpm_model=cpm_model)

    @property
    def native_model(self):
        """
            Returns the solver's underlying native model (for direct solver access).
        """
        return self.pysat_solver

    def _int2bool_user_vars(self) -> Set[_BoolVarImpl]:
        """
        Encode all integer user variables to Booleans and register them with the solver.

        Ensures every user variable is known to the solver back-end: integer variables
        are encoded via `int2bool` (their encoding constraints are posted and their
        encoding Booleans registered), while Boolean variables are registered directly.

        :return: a new set containing only the Boolean user variables (integer user
            variables replaced by their encoding Booleans), to read solutions from the solver.
            `user_vars` itself is left unchanged.
        """
        # ensure all vars are known to solver
        for cpm_var in self.user_vars:
            if isinstance(cpm_var, _NumVarImpl) and not cpm_var.is_bool():
                if cpm_var.name not in self.ivarmap:
                    _, cons = _encode_int_var(self.ivarmap, cpm_var, _decide_encoding(cpm_var, None, encoding=self.encoding))
                    for cpm_expr in self.transform(cons):
                        self._post_constraint(cpm_expr)
                for bv in self.ivarmap[cpm_var.name].vars().flatten():
                    self.solver_var(bv)
            else:
                self.solver_var(cpm_var)
        # all and only Booleans, to read solutions from the solver
        return replace_int_user_vars(self.user_vars, self.ivarmap)

    def solve(self, time_limit:Optional[float]=None, assumptions:Optional[Iterable[_BoolVarImpl]]=None):
        """
            Call the PySAT solver

            Arguments:
                time_limit (float, optional):   Maximum solve time in seconds. Auto-interrups in case the
                                                runtime exceeds given time_limit.
                                                
                                                .. warning::
                                                    Warning: the time_limit is not very accurate at subsecond level
                assumptions: iterable (e.g. list, set, tuple) of CPMpy Boolean variables that are assumed to be true.
                            For use with :func:`s.get_core() <get_core()>`: if the model is UNSAT, get_core() returns a small subset of assumption variables that are unsat together.
                            Note: the PySAT interface is statefull, so you can incrementally call solve() with assumptions and it will reuse learned clauses
        """

        self._bool_user_vars = self._int2bool_user_vars()

        if assumptions is None:
            pysat_assum_vars = [] # default if no assumptions
        elif self._proof is not None:
           raise ValueError("Proof logging under assumptions is not supported by PySAT")
        else:
            assumptions = list(assumptions)  # iterable to list
            pysat_assum_vars = self.solver_vars(assumptions)
            self.assumption_vars = assumptions

        # set time limit
        if time_limit is not None:
            if time_limit <= 0:
                raise ValueError("Time limit must be positive")
            
            t = Timer(time_limit, lambda s: s.interrupt(), [self.pysat_solver])
            t.start()
            has_sol = self.pysat_solver.solve_limited(assumptions=pysat_assum_vars, expect_interrupt=True)
            # ensure timer is stopped if early stopping
            t.cancel()
            ## this part cannot be added to timer otherwise it "interrupts" the timeout timer too soon
            self.pysat_solver.clear_interrupt()
        else:
            has_sol = self.pysat_solver.solve(assumptions=pysat_assum_vars)

        # new status, translate runtime
        self.cpm_status = SolverStatus(self.name)
        self.cpm_status.solve_time = self.pysat_solver.time()

        # translate exit status
        if has_sol is True:
            self.cpm_status.exitstatus = ExitStatus.FEASIBLE
        elif has_sol is False:
            self.cpm_status.exitstatus = ExitStatus.UNSATISFIABLE
        elif has_sol is None:
            # can happen when timeout is reached...
            self.cpm_status.exitstatus = ExitStatus.UNKNOWN
        else:  # another?
            raise NotImplementedError(has_sol)  # a new status type was introduced, please report on github

        if self._proof is not None:
            nvars = self.pysat_solver.nof_vars()
            with open(f"{self._proof}.cnf", "w") as f:
                f.write(f"p cnf {nvars} {len(self._proof_clauses)}\n")
                for clause in self._proof_clauses:
                    f.write(" ".join(str(lit) for lit in list(clause) + [0]) + "\n")
            try:
                proof_lines = self.pysat_solver.get_proof()
            except NotImplementedError as e:
                raise NotSupportedError(f"PySAT subsolver '{self.name}' does not support proof logging") from e
            if (proof_lines is None or len(proof_lines) == 0) and self.cpm_status.exitstatus == ExitStatus.UNSATISFIABLE:
                warnings.warn(f"PySAT produced an empty proof; proof logging may not work with '{self.name}'")
            with open(f"{self._proof}.drat", "w") as f:
                if proof_lines is not None and len(proof_lines) != 0:
                    f.write("\n".join(proof_lines) + "\n")

        return self._process_solution(self.pysat_solver.get_model())

    def _process_solution(self, sol):
        """Process solution `sol` from PySAT, and handles post-processing `int2bool`. Used in subclass e.g. RC2."""
        # True/False depending on self.cpm_status
        has_sol = self._solve_return(self.cpm_status)

        # translate solution values (of user specified variables only)
        if has_sol:
            sol = frozenset(sol)  # to speed up lookup
            # fill in variable values
            for cpm_var in self._bool_user_vars:
                if isinstance(cpm_var, _BoolVarImpl):
                    lit = self.solver_var(cpm_var)
                    if lit in sol:
                        cpm_var._value = True
                    else:  # -lit in sol (=False) or not specified (=False)
                        cpm_var._value = False
                elif isinstance(cpm_var, _IntVarImpl):
                    raise TypeError("user_vars should only contain Booleans")
                else:
                    raise NotImplementedError(f"{self.__class__.__name__}: variable {cpm_var} not supported")

            # Now assign the user integer variables using their encodings
            # `ivarmap` also contains auxiliary variable, but they will be assigned 'None' as their encoding variables are assigned `None`
            for enc in self.ivarmap.values():
                enc._x._value = enc.decode()

        else: # clear values of variables
            for cpm_var in self._bool_user_vars:
                cpm_var._value = None
            for enc in self.ivarmap.values():
                enc._x._value = None


        return has_sol


    def solver_var(self, cpm_var):
        """
            Creates solver variable for cpmpy variable
            or returns from cache if previously created
            or returns a constant if the variable is a constant

            Transforms cpm_var into CNF literal using ``self.pysat_vpool``
            (positive or negative integer).

            So vpool is the varmap (we don't use _varmap here).
        """
        if isinstance(cpm_var, _NumVarImpl):
            if not cpm_var.is_bool():
                raise TypeError(f"CPM_pysat.solver_var only supports Boolean variables, not {cpm_var}")
            if isinstance(cpm_var, NegBoolView):
                # special case, negative-bool-view: just a view, get actual var identifier, return -id
                return -self.pysat_vpool.id(cpm_var._bv.name) # use name of inner variable, not ~bv as name
            return self.pysat_vpool.id(cpm_var.name)

        if isinstance(cpm_var, BoolVal):
            return cpm_var

        if is_int(cpm_var):  # shortcut, eases posting constraints
            return cpm_var

        raise NotImplementedError(f"CPM_pysat: variable {cpm_var} not supported")

    def transform(self, cpm_expr: NestedBoolExprLike) -> list[Expression]:
        """
            Transform arbitrary CPMpy expressions to constraints the solver supports

            Implemented through chaining multiple solver-independent **transformation functions** from
            the `cpmpy/transformations/` directory.

            See the :ref:`Adding a new solver` docs on readthedocs for more information.


            In the case of PySAT, the supported constraints are over Boolean variables:

            - Boolean clauses
            - Cardinality constraint (`sum`)
            - Pseudo-Boolean constraints (`wsum`)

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
            csemap=self._csemap
        )
        cpm_cons = simplify_boolean(cpm_cons) # why is this needed here? Also in flatten_constraint?
        cpm_cons = flatten_constraint(cpm_cons, csemap=self._csemap)  # flat normal form
        cpm_cons = linearize_reified_variables(cpm_cons, min_values=2, csemap=self._csemap, ivarmap=self.ivarmap)
        cpm_cons = only_bv_reifies(cpm_cons, csemap=self._csemap)
        cpm_cons = only_implies(cpm_cons, csemap=self._csemap)
        cpm_cons = linearize_constraint(cpm_cons, supported=frozenset({"sum","wsum", "->", "and", "or"}), csemap=self._csemap)  # the core of the MIP-linearization
        cpm_cons = int2bool(cpm_cons, self.ivarmap, encoding=self.encoding, csemap=self._csemap)
        cpm_cons = only_positive_coefficients(cpm_cons)
        return cpm_cons

    def add(self, cpm_expr: NestedBoolExprLike, user_vars: bool = True) -> "CPM_pysat":
        """
            Eagerly add a constraint to the underlying solver.

            Any CPMpy expression given is immediately transformed (through `transform()`)
            and then posted to the solver in this function.

            This can raise 'NotImplementedError' for any constraint not supported after transformation

            The variables used in expressions given to add are stored as 'user variables'. Those are the only ones
            the user knows and cares about (and will be populated with a value after solve). All other variables
            are auxiliary variables created by transformations.

            What 'supported' means depends on the solver capabilities, and in effect on what transformations
            are applied in `transform()`.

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
            self._post_constraint(con)

        return self

    def _add_clause(self, lits):
        """Post a clause to PySAT, and keep a copy when proof logging."""
        if self._proof is not None:
            self._proof_clauses.append(list(lits))
        self.pysat_solver.add_clause(lits)

    def _append_formula(self, formula):
        """Post a CNF to PySAT, and keep a copy when proof logging."""
        if self._proof is not None:
            clauses = formula.clauses if hasattr(formula, "clauses") else formula
            self._proof_clauses.extend(list(clause) for clause in clauses)
        self.pysat_solver.append_formula(formula)

    def _post_constraint(self, cpm_expr):
        """ Add expression to solver _without_ transforming."""
        if cpm_expr.name == 'or':
            self._add_clause(self.solver_vars(cpm_expr.args))

        elif cpm_expr.name == '->':  # BV -> BE only thanks to only_bv_reifies
            a0,a1 = cpm_expr.args

            if isinstance(a1, _BoolVarImpl):
                # BoolVar() -> BoolVar()
                args = [~a0, a1]
                self._add_clause(self.solver_vars(args))
            elif isinstance(a1, Operator) and a1.name == 'or':
                # BoolVar() -> or(...)
                args = [~a0]+list(a1.args)
                self._add_clause(self.solver_vars(args))
            elif isinstance(a1, Comparison) and a1.args[0].name == "sum":  # implied sum comparison (a0->sum(bvs)<>val)
                # implied sum comparison (a0->sum(bvs)<>val)
                # convert sum to cnf
                cnf = self._pysat_cardinality(a1, reified=True)
                # implication of conjunction is conjunction of individual implications
                antecedent = [self.solver_var(~a0)]
                cnf = [antecedent+c for c in cnf]
                self._append_formula(cnf)
            elif isinstance(a1, Comparison) and a1.args[0].name == "wsum":  # implied pseudo-boolean comparison (a0->wsum(ws,bvs)<>val)
                # implied sum comparison (a0->wsum([w,bvs])<>val or a0->(w*bv<>val))
                cnf = self._pysat_pseudoboolean(a1, conditional=a0)
                self._append_formula(cnf)
            else:
                raise NotSupportedError(f"Implication: {cpm_expr} not supported by CPM_pysat")

        elif isinstance(cpm_expr, Comparison): # root-level comparisons have been linearized
            if isinstance(cpm_expr.args[0], Operator) and cpm_expr.args[0].name == "sum":
                c = self._pysat_cardinality(cpm_expr)
                self._append_formula(c)
            elif isinstance(cpm_expr.args[0], Operator) and cpm_expr.args[0].name == "wsum":
                c = self._pysat_pseudoboolean(cpm_expr)
                self._append_formula(c)
            else:
                raise NotSupportedError(f"Comparison: {cpm_expr} not supported by CPM_pysat")

        elif isinstance(cpm_expr, BoolVal):
            # base case: Boolean value
            if cpm_expr.args[0] is False:
                self._add_clause([])

        elif isinstance(cpm_expr, _BoolVarImpl):
            # base case, just var or ~var
            self._add_clause([self.solver_var(cpm_expr)])

        # a direct constraint, pass to solver
        elif isinstance(cpm_expr, DirectConstraint):
            cpm_expr.callSolver(self, self.pysat_solver)

        else:
            raise NotImplementedError(f"CPM_pysat: Non supported constraint {cpm_expr}")


    __add__ = add  # avoid redirect in superclass

    def solution_hint(self, cpm_vars:List[_NumVarImpl], vals:List[int|bool]):  # has to match parent types
        """
        PySAT supports warmstarting the solver with a feasible solution

        In PySAT, this is called setting the 'phases' or the 'polarities' of literals

        Note: our PySAT interface currently does not support solution hinting for integer variables

        :param cpm_vars: list of Boolean variables
        :param vals: list of (corresponding) values for the variables
        """

        cpm_vars = flatlist(cpm_vars)
        vals = flatlist(vals)
        assert (len(cpm_vars) == len(vals)), "Variables and values must have the same size for hinting"
        assert all(var.is_bool() for var in cpm_vars), "PySAT interface currently only supports Boolean variables in solution hint"

        literals = []
        for (cpm_var, val) in zip(cpm_vars, vals):
            lit = self.solver_var(cpm_var)
            if val:
                # true, so positive literal
                literals.append(lit)
            else:
                # false, so negative literal
                literals.append(-lit)
        self.pysat_solver.set_phases(literals)


    def get_core(self):
        """
            For use with :func:`s.solve(assumptions=[...]) <solve()>`. Only meaningful if the solver returned UNSAT. In that case, get_core() returns a small subset of assumption variables that are unsat together.

            CPMpy will return only those assumptions which are False (in the UNSAT core)

            Note that there is no guarantee that the core is minimal.
            More advanced Minimal Unsatisfiable Subset are available in the 'examples' folder on GitHub

        """
        assert hasattr(self, 'assumption_vars'), "get_core(): requires a list of assumption variables, e.g. s.solve(assumptions=[...])"
        assert (self.cpm_status.exitstatus == ExitStatus.UNSATISFIABLE), "get_core(): solver must return UNSAT"

        assum_idx = frozenset(self.pysat_solver.get_core()) # to speed up lookup

        return [v for v in self.assumption_vars if self.solver_var(v) in assum_idx]

    def _pysat_cardinality(self, cpm_expr, reified=False):
        """ Convert CPMpy comparison of `sum` (over Boolean variables) into PySAT list of clauses """

        # unpack and transform to PySAT argument
        lhs, rhs = cpm_expr.args
        if lhs.name != "sum":
            raise NotSupportedError(
                f"PySAT: Expect {cpm_expr} to be a 'sum'"
            )

        lits = self.solver_vars(lhs.args)
        pysat_args = { "lits": lits, "bound": rhs, "vpool": self.pysat_vpool }

        # Some subsolvers (e.g. MiniCard) support native root context cardinality constraints
        # Native atmosts are not a CNF, so they cannot be dumped for DRAT checking
        if not reified and self.pysat_solver.supports_atmost() and self._proof is None:
            pysat_args["encoding"] = self._card.EncType.native

        if cpm_expr.name == "<=":
            return self._card.CardEnc.atmost(**pysat_args)
        elif cpm_expr.name == ">=":
            return self._card.CardEnc.atleast(**pysat_args)
        elif cpm_expr.name == "==":
            return self._card.CardEnc.equals(**pysat_args)
        else:
            raise ValueError(f"PySAT: Expected Comparison to be either <=, ==, or >=, but was {cpm_expr.name}")

    def _pysat_pseudoboolean(self, cpm_expr, conditional=None):
        """Convert CPMpy comparison of `wsum` (over Boolean variables) into PySAT list of clauses."""
        if self._pb is None:
            raise ImportError("The model contains a PB constraint, for which PySAT needs an additional dependency (PBLib). To install it, run `pip install pypblib`.")

        if cpm_expr.args[0].name != "wsum":
            raise NotSupportedError(
                f"PySAT: Expect {cpm_expr} to be a 'wsum'"
            )

        # unpack and transform to PySAT arguments
        lhs, rhs = cpm_expr.args
        lits = self.solver_vars(lhs.args[1])
        pysat_args = {"weights": lhs.args[0], "lits": lits, "bound": rhs, "vpool":self.pysat_vpool }

        if conditional is not None:
            pysat_args["conditionals"] = [self.solver_var(conditional)]

        if cpm_expr.name == "<=":
            return self._pb.PBEnc.atmost(**pysat_args).clauses
        elif cpm_expr.name == ">=":
            return self._pb.PBEnc.atleast(**pysat_args).clauses
        elif cpm_expr.name == "==":
            return self._pb.PBEnc.equals(**pysat_args).clauses
        else:
            raise ValueError(f"PySAT: Expected Comparison to be either <=, ==, or >=, but was {cpm_expr.name}")


    def verify(self, verifier: str = "drat-trim", verifier_args: list[str] = [], time_limit: Optional[float] = None, display_output: bool = False):
        """
        Verify the last solver-generated proof using an external checker.
        Proof files are retrieved through the get_proof_files helper.

        Saves a `verify_status` attribute to the solver instance with the result and statistics of the verification run as a dictionary.
        See :func:`verify_prooflog` for more details.
        
        Arguments:
            - verifier (str):           name or path of the proof checker executable (must be on the system path if a name) (default: drat-trim)
            - time_limit (float):       time limit for verification (default: None)
            - display_output (bool):    whether to print the output from the checker (default: False)
            - verifier_args (list[str]):  extra command line arguments to pass to the checker (default: [])

        Returns:
            bool: True if the proof is valid, False otherwise.
        """
        from ..tools.verify import verify_prooflog # avoid circular import
        self.verify_status = verify_prooflog(verifier, self.get_proof_files(),
                                          time_limit=time_limit,
                                          display_output=display_output,
                                          verifier_args=verifier_args)
        return self.verify_status["result"]

    def get_proof_files(self) -> tuple[str, str]:
        """
        Returns a tuple with the proof files generated during the last solve call.
        - DIMACS CNF formula
        - DRAT/DRUP proof
        """
        if self._proof is None:
            raise ValueError("No proof file generated, set `proof=<proof_name>` in the constructor and call solve() before calling verify()")
        return (f"{self._proof}.cnf", f"{self._proof}.drat")
