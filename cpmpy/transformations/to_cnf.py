"""
Transform constraints to **Conjunctive Normal Form** (i.e. an `and` of `or`s of literals, i.e. Boolean variables or their negation, e.g. from `x xor y` to `(x or ~y) and (~x or y)`) using a back-end encoding library and its transformation pipeline.
"""

import cpmpy as cp
from ..solvers.pindakaas import CPM_pindakaas

from cpmpy.expressions.core import Expression, NestedBoolExprLike
from cpmpy.expressions.variables import NegBoolView, _BoolVarImpl, _IntVarImpl, _NumVarImpl

from cpmpy.transformations.negation import push_down_negation, push_down_negation_objective
from cpmpy.transformations.safening import no_partial_functions, safen_objective
from cpmpy.transformations.flatten_model import flatten_constraint, flatten_objective
from cpmpy.transformations.linearize import decompose_linear, decompose_linear_objective, linearize_constraint, linearize_reified_variables, only_positive_coefficients_
from cpmpy.transformations.normalize import simplify_boolean, toplevel_list
from cpmpy.transformations.reification import only_bv_reifies, only_implies
from cpmpy.transformations.int2bool import _decide_encoding, _encode_int_var, _encode_lin_expr, int2bool, replace_int_user_vars
from cpmpy.transformations.cse import CSEMap


class _CPM_pindakaas_int2bool(CPM_pindakaas):
    """
    `CPM_pindakaas` which encodes integer variables to Booleans on the CPMpy side (`int2bool`), instead of using Pindakaas' integer variables.

    Used by :func:`to_cnf`, which has to return CPMpy clauses over Boolean variables (and the `ivarmap` to decode the integer variables from them).
    It is only meant for encoding (into a `pindakaas.CNF`), not for solving.

    Adds the attributes:

    - ``ivarmap``: a mapping from integer variables to their encoding for `int2bool`
    - ``encoding``: the encoding used for `int2bool`, choose from ("auto", "direct", "order", or "binary")
    """

    def __init__(self, cpm_model=None, subsolver=None):
        self.ivarmap = dict()
        self.encoding = "auto"
        super().__init__(cpm_model=cpm_model, subsolver=subsolver)

    def solver_var(self, cpm_var):
        if isinstance(cpm_var, _NumVarImpl) and not cpm_var.is_bool():
            raise TypeError(f"{self.__class__.__name__}.solver_var only supports Boolean variables, not {cpm_var}")
        return super().solver_var(cpm_var)

    def transform(self, cpm_expr: NestedBoolExprLike) -> list[Expression]:
        # the transformations of `CPM_pindakaas.transform` before the encoding of integer variables, followed by `linearize_reified_variables` and `int2bool`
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
        cpm_cons = flatten_constraint(cpm_cons, csemap=self._csemap)
        cpm_cons = linearize_reified_variables(cpm_cons, min_values=2, csemap=self._csemap, ivarmap=self.ivarmap)
        cpm_cons = only_bv_reifies(cpm_cons, csemap=self._csemap)
        cpm_cons = only_implies(cpm_cons, csemap=self._csemap)
        cpm_cons = linearize_constraint(cpm_cons, supported=frozenset({"sum", "wsum", "->", "and", "or"}), csemap=self._csemap)
        return int2bool(cpm_cons, self.ivarmap, encoding=self.encoding, csemap=self._csemap)

    def _int2bool_user_vars(self) -> set[_BoolVarImpl]:
        """
        Encode all integer user variables to Booleans and register them with the solver.

        Returns:
            a new set containing only the Boolean user variables (integer user variables replaced by their encoding Booleans)
        """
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
        return replace_int_user_vars(self.user_vars, self.ivarmap)


def to_cnf(constraints, csemap=None, ivarmap=None, encoding="auto"):
    """
    Converts all constraints into **Conjunctive Normal Form**

    Arguments:
        constraints:    list[Expression] or Operator
        csemap:         `dict()` used for CSE
        ivarmap:        `dict()` used to map integer variables to their encoding (useful for finding the values of the now-encoded integer variables)
        encoding:       the encoding used for `int2bool`, choose from ("auto", "direct", "order", or "binary")
    Returns:
        Equivalent CPMpy constraints in CNF, and the updated `ivarmap`
    """
    if not CPM_pindakaas.supported():
        raise ImportError(f"Install the Pindakaas python library `pindakaas` (e.g. `pip install pindakaas`) package to use the `to_cnf` transformation")

    import pindakaas as pdk

    slv = _CPM_pindakaas_int2bool()
    slv.encoding = encoding

    if ivarmap is not None:
        slv.ivarmap = ivarmap
    if csemap is not None:
        slv._csemap = csemap

    # the encoded constraints (i.e. `PB`s) will be added to this `pdk.CNF` object
    slv.pdk_solver = pdk.CNF()

    # add, transform, and encode constraints into CNF/clauses
    slv += constraints

    # now we read the pdk.CNF back to cpmpy constraints by mapping from `pdk.Lit` to CPMpy lit
    cpmpy_vars = {str(slv.solver_var(x).var()): x for x in slv._int2bool_user_vars()}

    # if a user variable `x` does not occur in any clause, it should be added as `x | ~x`
    free_vars = set(cpmpy_vars.values())

    def to_cpmpy_clause(clause):
        """Lazily convert `pdk.CNF` to CPMpy."""
        for lit in clause:
            x = str(lit.var())
            if x not in cpmpy_vars:
                cpmpy_vars[x] = cp.boolvar()
            elif cpmpy_vars[x] in free_vars:  # cpmpy_vars[x] is only in free_vars if it existed before
                free_vars.remove(cpmpy_vars[x])
            yield ~cpmpy_vars[x] if lit.is_negated() else cpmpy_vars[x]

    clauses = []
    clauses += (cp.any(to_cpmpy_clause(clause)) for clause in slv.pdk_solver.clauses())
    clauses += ((x | ~x) for x in free_vars)  # add free variables so they are "known" by the CNF

    return clauses

def to_cnf_objective(expr, encoding="auto", csemap=None, ivarmap=None, supported=frozenset(), supported_reified=frozenset()):
    """
    Transform objective into weighted Boolean literals plus helper constraints.

    Arguments:
        encoding: the encoding used for `int2bool`
        csemap: optional shared CSE cache (populated in-place)
        ivarmap: optional shared integer variable encoding dict (populated in-place)
        supported: supported global constraints for objective decomposition
        supported_reified: supported reified global constraints for objective decomposition

    Returns:
        (weights, xs, const, extra_cons)
    """
    if csemap is None:
        csemap = CSEMap()
    if ivarmap is None:
        ivarmap = dict()
    obj, safe_cons = safen_objective(expr)
    obj = push_down_negation_objective(obj)
    obj, decomp_cons = decompose_linear_objective(
        obj,
        supported=supported,
        supported_reified=supported_reified,
        csemap=csemap,
    )
    obj, flat_cons = flatten_objective(obj, csemap=csemap)

    weights, xs, const = [], [], 0
    # we assume obj is a var, a sum or a wsum (over int and bool vars)
    if isinstance(obj, _IntVarImpl) or isinstance(obj, NegBoolView):  # includes _BoolVarImpl
        weights = [1]
        xs = [obj]
    elif obj.name == "sum":
        xs = obj.args
        weights = [1] * len(xs)
    elif obj.name == "wsum":
        weights, xs = obj.args
    else:
        raise NotImplementedError(f"DIMACS: Non supported objective {obj} (yet?)")

    terms, enc_cons, k = _encode_lin_expr(ivarmap, xs, weights, encoding, csemap=csemap)
    const += k

    extra_cons = safe_cons + decomp_cons + flat_cons + enc_cons

    # remove terms with coefficient 0 (`only_positive_coefficients_` may return them and RC2 does not accept them)
    terms = [(w, x) for w, x in terms if w != 0]
    if len(terms) == 0:
        return [], [], const, extra_cons

    ws, xs = zip(*terms)  # unzip
    new_weights, new_xs, k = only_positive_coefficients_(ws, xs)
    const += k

    return list(new_weights), list(new_xs), const, extra_cons
