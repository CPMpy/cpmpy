#!/usr/bin/env python
#-*- coding:utf-8 -*-
##
## globalfunctions.py
##
"""
    Global functions conveniently express numerical global constraints in function form.

    For example `cp.Maximum(iv1, iv2, iv3) == iv4`, or `cp.Abs(iv1) > iv2` or `m.minimize(cp.Count(IVS, 0))`,
    or other nested numeric expressions.

    Global functions are implemented as classes that inherit from :class:`GlobalFunction <cpmpy.expressions.globalfunctions.GlobalFunction>`.


    Solver perspective
    ------------------

    * Native support: some solvers natively support the function form of global functions,
    such as other CP languages, SMT solvers, Cplex, Hexaly etc.

    * Predicate form: CP solvers and MINLP solvers only support the predicate form of global functions.
    For example, `cp.Maximum(iv1, iv2, iv3) == iv4` has to be posted to the solver API
    as `addMaximumEquals([iv1,iv2,iv3], iv4)`, and expressions like `cp.Abs(iv1) > iv2` have to be flattened
    and posted as `addAbsEquals(iv1, aux)` and `aux > iv2`. This is automatically done by the flattening
    transformation in the `flatten_model` transformation.

    * Decomposition: if a solver does not support a global function, then it will be automatically
    decomposed by the :func:`decompose_in_tree() <cpmpy.transformations.decompose_global.decompose_in_tree>` transformation, which will call its :meth:`decompose() <cpmpy.expressions.globalfunctions.GlobalFunction.decompose>` method.

    The `.decompose()` function returns two arguments:
        1. A single CPMpy expression representing the numerical value of the global function,
            this is often an auxiliary variable, a sum of auxiliary variables or a sum over
            nested expressions.
        2. If the decomposition introduces new *auxiliary variables*, then the second argument
            has to be a list of constraints that (totally) define those new variables.

    To make maximum use of simplification and common subexpression elimination, we recommend that decompositions
        use nested expression as much as possible and avoid creating auxiliary variables unless not expressible
        in a more direct way.


    Example:

    .. code-block:: python

        class MySum(GlobalFunction):
            def __init__(self, args):
                assert len(args) == 2, "MySum takes 2 arguments"
                super().__init__("my_sum", args)

            def decompose(self):
                return (self.args[0] + self.args[1]), []  # the decomposition

    Objective-only :class:`FloatSum`
    -------------------------------

    :class:`FloatSum` is **not** an Expression nor a GlobalFunction.
    It is only supported by some solvers (ortools, gurobi, cplex, scip, z3, minizinc, highs, hexaly),
    and must be passed directly to that solver's :meth:`s.minimize() <cpmpy.solvers.solver_interface.SolverInterface.minimize>` /
    :meth:`s.maximize() <cpmpy.solvers.solver_interface.SolverInterface.maximize>`.
    After solve, read the value with :meth:`~cpmpy.expressions.globalfunctions.FloatSum.value`.
    :meth:`s.objective_value() <cpmpy.solvers.solver_interface.SolverInterface.objective_value>` stays ``None`` for non-integral objectives.

    ===============
    List of classes
    ===============

    .. autosummary::
        :nosignatures:

        Minimum
        Maximum
        Abs
        Multiplication
        Division
        Modulo
        Power
        Element
        NDElement
        Count
        Among
        NValue
        NValueExcept
        FloatSum

"""
import sys
import warnings  # for deprecation warning
import math
from typing import Any, Optional, Iterable, NoReturn, Final, cast
import numpy as np
import cpmpy as cp

from ..exceptions import CPMpyException, IncompleteFunctionError, TypeError
from .core import Expression, Operator, ExprLike, ListLike
from .variables import intvar, cpm_array, NDVarArray, _NumVarImpl, NegBoolView
from .utils import argval, is_num, is_int, eval_comparison, is_any_list, is_boolexpr, get_bounds, argvals, implies, argvals_intexpr, get_bounds_intexpr, npint2int


class GlobalFunction(Expression):
    """
    Abstract superclass of GlobalFunction

    Like all expressions it has a `.name` and `.args` property.
    It overwrites the :meth:`is_bool() <cpmpy.expressions.core.Expression.is_bool>` method to return False, as global functions are numeric.
    """

    def is_bool(self) -> bool:
        """
        Returns:
            bool: False, global functions are numeric
        """
        return False

    def value(self) -> Optional[int]:
        """
        Returns whether the global function can be evaluated under the current variable assignment.

        Returns:
            Optional[int]: The numeric value when all variables within its scope are assigned;
            None if any variable within its scope is unassigned.
        """
        raise NotImplementedError(f"`value` is not implemented for {self}")

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
            Returns a decomposition into smaller constraints as a tuple of
            (numerical expression, list of constraints defining auxiliary variables)

            The first one will replace the GlobalFunction expression in-place,
            the second one will be added to the list of top-level constraints.

            The decomposition is not allowed to introduce explicit `not` operators.
            Instead, use cpmpy.transformations.negation.recurse_negation to push down the negation if you want to negate an expression.

            The decomposition might create auxiliary variables
            and use other global constraints as long as
            it does not create a circular dependency.

            For partial functions, the decomposition should enforce the function is always defined.
            E.g., the decomposition for Division enforces that the divisios is not zero.

        Returns:
            tuple[Expression, list[Expression]]: A tuple containing the numerical expression and a list of constraints defining auxiliary variables
        """
        raise NotImplementedError("Decomposition for", self, "not available")

    def decompose_comparison(self, cmp_op: str, cmp_rhs: Expression) -> tuple[list[Expression], list[Expression]]:
        """

        .. deprecated:: 1.0.0
            Please use :meth:`decompose` instead.

        Returns a list of constraints representing the decomposed
        comparison of the global function (and any auxiliary variables introduced).

        Arguments:
            cmp_op (str): Comparison operator
            cmp_rhs (Expression): Right-hand side expression for the comparison

        Returns:
            tuple[list[Expression], list[Expression]]: A tuple containing two lists: constraints representing the comparison, and constraints defining auxiliary variables
        """
        warnings.warn(f"Deprecated, use {self}.decompose() instead, will be removed in "
                      "stable version", DeprecationWarning)
        valexpr, cons = self.decompose()
        return [eval_comparison(cmp_op, valexpr, cmp_rhs)], cons

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns the bounds of the global function

        Returns:
            tuple[int, int]: A tuple of (lower bound, upper bound)
        """
        raise NotImplementedError("Bounds calculation for", self, "not available")

    def is_total(self) -> bool:
        """
            Returns whether it is a total function.
            If true, its value is defined for all arguments

            TODO: I do not find anywhere where we set it dynamically to False?
            TODO: REMOVE??
        """
        return True


class Minimum(GlobalFunction):
    """
    Computes the minimum value of the arguments
    """

    def __init__(self, arg_list: ListLike[ExprLike]):
        """
        Arguments:
            arg_list (ListLike[ExprLike]): List of expressions or constants of which to compute the minimum
        """
        has_subexpr: Optional[bool] = None

        arg_iter: Iterable[ExprLike] = arg_list
        if isinstance(arg_list, np.ndarray):
            if isinstance(arg_list, NDVarArray):
                has_subexpr = arg_list.has_subexpr()
            arg_iter = arg_list.flat

        # convert numpy integers to Python integers
        args: tuple[int|Expression, ...] = npint2int(arg_iter)
        super().__init__("min", args, has_subexpr=has_subexpr)
    
    @property
    def args(self) -> tuple[int|Expression, ...]:
        """ READ-ONLY, well-typed argument of this global function"""
        return self._args

    def value(self) -> Optional[int]:
        """
        Returns:
            Optional[int]: The minimum value of the arguments, or None if any argument is not assigned
        """
        vals = argvals_intexpr(self.args)
        if vals is None:
            return None
        return min(vals)

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of Minimum global function.

        Can only be decomposed by introducing an auxiliary variable and enforcing it to be smaller or equal than
        each variable, while at the same time not being smaller than all (e.g. it needs to be (larger or)
        equal to one of them)

        Returns:
            tuple[Expression, list[Expression]]: A tuple containing the auxiliary variable representing the minimum value, and a list of constraints defining it
        """
        _min = intvar(*self.get_bounds())
        return _min, [_min <= a for a in self.args] + [cp.any(_min >= a for a in self.args)]

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns the lowest and highest possible minimum value

        Returns:
            tuple[int, int]: A tuple of (lower bound, upper bound) for the minimum value
        """
        lbs, ubs = get_bounds_intexpr(self.args)
        return min(lbs), min(ubs)


class Maximum(GlobalFunction):
    """
    Computes the maximum value of the arguments
    """

    def __init__(self, arg_list: ListLike[ExprLike]):
        """
        Arguments:
            arg_list (ListLike[ExprLike]): List of expressions or constants of which to compute the maximum
        """
        has_subexpr: Optional[bool] = None

        arg_iter: Iterable[ExprLike] = arg_list
        if isinstance(arg_list, np.ndarray):
            if isinstance(arg_list, NDVarArray):
                has_subexpr = arg_list.has_subexpr()
            arg_iter = arg_list.flat

        # convert numpy integers to Python integers
        args: tuple[int|Expression, ...] = npint2int(arg_iter)
        super().__init__("max", args, has_subexpr=has_subexpr)

    @property
    def args(self) -> tuple[int|Expression, ...]:
        """ READ-ONLY, well-typed argument of this global function"""
        return self._args

    def value(self) -> Optional[int]:
        """
        Returns:
            Optional[int]: The maximum value of the arguments, or None if any argument is not assigned
        """
        vals = argvals_intexpr(self.args)
        if vals is None:
            return None

        return max(vals)

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of Maximum global function.

        Can only be decomposed by introducing an auxiliary variable and enforcing it to be larger or equal than
        each variable, while at the same time not being larger than all (e.g. it needs to be (smaller or)
        equal to one of them)

        Returns:
            tuple[Expression, list[Expression]]: A tuple containing the auxiliary variable representing the maximum value, and a list of constraints defining it
        """
        _max = intvar(*self.get_bounds())
        return _max, [_max >= a for a in self.args] + [cp.any(_max <= a for a in self.args)]

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns the lowest and highest possible maximum value

        Returns:
            tuple[int, int]: A tuple of (lower bound, upper bound) for the maximum value
        """
        lbs, ubs = get_bounds_intexpr(self.args)
        return max(lbs), max(ubs)


class Abs(GlobalFunction):
    """
    Computes the absolute value of the argument
    """

    def __init__(self, expr: Expression):
        """
        Arguments:
            expr (Expression): Expression of which to compute the absolute value
        """
        super().__init__("abs", (expr,))
    
    @property
    def args(self) -> tuple[Expression]:
        """ READ-ONLY, well-typed argument of this global function"""
        return self._args

    def value(self) -> Optional[int]:
        """
        Returns:
            Optional[int]: The absolute value of the argument, or None if the argument is not assigned
        """
        val = self.args[0].value()
        if val is None:
            return None

        return abs(val)

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of Abs global function.

        Can only be decomposed by introducing an auxiliary variable and enforcing its value to be positive,
            based on the value of the given argument to the global function. I.e., if the argument is negative,
            the auxiliary variable will take the negated value of the argument, and otherwise it will take the argument itself.

        Returns:
            tuple[Expression, list[Expression]]: A tuple containing the expression representing the absolute value (may be the argument itself, its negation, or an auxiliary variable), and a list of constraints defining it (empty if no auxiliary variable is needed)
        """
        arg = self.args[0]
        lb, ub = arg.get_bounds()
        if lb >= 0: # always positive
            return arg, []
        if ub <= 0: # always negative
            return -arg, []

        _abs = intvar(*self.get_bounds())
        return _abs, [(arg >= 0).implies(_abs == arg), (arg < 0).implies(_abs == -arg)]

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns the lowest and highest possible absolute value

        Returns:
            tuple[int, int]: A tuple of (lower bound, upper bound) for the absolute value
        """
        lb, ub = self.args[0].get_bounds()
        if lb >= 0:
            return lb, ub
        if ub <= 0:
            return -ub, -lb
        return 0, max(-lb, ub)


class Multiplication(GlobalFunction):
    """
    Computes the product of two expressions: `x * y`.

    Created when the user writes ``*`` with at least one variable (e.g. ``x * y``, ``2 * x``).
    Supports decomposition into linear constraints for MIP solvers via :meth:`decompose`.
    """

    def __init__(self, x: ExprLike, y: ExprLike):
        """
        Arguments:
            x (ExprLike): First factor (expression or constant)
            y (ExprLike): Second factor (expression or constant)
        
        We expect at least one of the two is an Expression

        Normalizes so a constant is first when one factor is numeric (sets .is_lhs_num).
        """
        if not isinstance(y, Expression):
            (x, y) = (y, x)
            if not isinstance(y, Expression):
                raise TypeError(f"Multiplication: expected at least one of the args to be an Expression, got: {type(y), type(x)}")

        is_lhs_num = False
        if is_int(x):
            is_lhs_num = True
            if not isinstance(x, int):
                x = int(x)
        else:
            if not isinstance(x, Expression):
                raise TypeError(f"Multiplication only supports integers or Expressions, but got {x} of type {type(x)}")
        
        args: tuple[int|Expression, Expression] = (x, y)
        super().__init__("mul", args)
        self.is_lhs_num = is_lhs_num
    
    @property
    def args(self) -> tuple[int|Expression, Expression]:
        """ READ-ONLY, well-typed argument of this global function"""
        return self._args

    def update_args(self, args: Iterable[Any], has_subexpr: Optional[bool] = None):
        """ Allows in-place update of the expression's arguments.
            Resets all cached computations which depend on the expression tree.
        """
        x, y = args
        is_lhs_num = False
        if isinstance(x, int):
            is_lhs_num = True
        elif isinstance(y, int):
            (x, y) = (y, x)
            is_lhs_num = True
        if not isinstance(y, Expression):
            raise TypeError(f"Multiplication: expected at least one of the args to be an Expression, got: {type(y), type(x)}")

        super().update_args((x, y), has_subexpr=has_subexpr)
        self.is_lhs_num = is_lhs_num

    def __repr__(self) -> str:
        x, y = self.args

        if self.is_lhs_num:
            return "{} * ({})".format(x, y)

        return "({}) * ({})".format(x, y)

    def __neg__(self):
        """-(c*x) -> (-c)*x when constant c is first (.is_lhs_num)."""
        if self.is_lhs_num:
            return Multiplication(-self.args[0], self.args[1])
        return super().__neg__()

    def value(self) -> Optional[int]:
        x, y = self.args
        val_y = y.value()
        if val_y is None:
            return None

        if isinstance(x, int):
            return x * val_y
        val_x = x.value()
        if val_x is None:
            return None
        return val_x * val_y

    def get_bounds(self) -> tuple[int, int]:
        """Bounds of the product from bounds of the factors."""
        x, y = self.args
        lb_y, ub_y = y.get_bounds()
        if isinstance(x, int):
            candidates = [x*lb_y, x*ub_y]
        else:
            lb_x, ub_x = x.get_bounds()
            candidates = [lb_x * lb_y, lb_x * ub_y, ub_x * lb_y, ub_x * ub_y]
        return min(candidates), max(candidates)

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of Multiplication into linear constraints (e.g. for MIP).

        - If is_lhs_num (const*expr): returns the wsum equivalent and no extra constraints.
        - If both args are Boolean (0/1): bv*bv equals bv&bv (logical AND), so returns that and no extra constraints.
        - If one bool and one int: introduces aux z = bv*iv with (bv -> z==iv) & (~bv -> z==0), returns (z, constraints).
        - If both int: take the factor with smallest domain, encode it with one bool per value, then
          decompose into b_i*other_int constraints and sum(i*z_i)
        """
        a, b = self.args
        if isinstance(a, int):
            # const*expr -> wsum([const], [expr])
            return Operator("wsum", ([a], [b])), []
        # else: a is Expression

        a_bool, b_bool = a.is_bool(), b.is_bool()
        if a_bool and b_bool:
            # bool*bool with 0/1 semantics is logical AND
            return Operator("and", [a, b]), []

        if a_bool or b_bool:
            from cpmpy.transformations.negation import recurse_negation

            # bool * int: z = bv*iv via (bv -> z==iv) & (~bv -> z==0)
            bv, iv = (a, b) if a_bool else (b, a)
            lb_y, ub_y = iv.get_bounds()
            lb_z = min(0, lb_y)  # make sure it can take 0
            ub_z = max(0, ub_y)  # make sure it can take 0
            z = intvar(lb_z, ub_z)
            return z, [bv.implies(z == iv), 
                       recurse_negation(bv).implies(z == 0)]

        # let a be the one with the smallest domain, leading to the fewest auxiliariy variables
        lb_a, ub_a = a.get_bounds()
        lb_b, ub_b = b.get_bounds()
        if ub_b - lb_b + 1 < ub_a - lb_a + 1:
            a, b = b, a
            lb_a, lb_b = lb_b, lb_a
            ub_a, ub_b = ub_b, ub_a
        dom_a = list(range(lb_a, ub_a + 1))

        # int*int linear decomposition:
        # a*b == sum_v(v * (a==v)) * b  with 'v' in dom(a)
        #     == sum_v(v * ((a==v) * b))
        #     == sum_v(v * z_v) and all_v( (a==v)->(z_v == b) & (a!=v)->(z_v == 0) )

        # encoding z_v == (a == v)*b via (a==v)->(z_v == b) & (a!=v)->(z_v == 0)
        encoding: list[Expression] = []
        lb_z = min(0, lb_b) # make sure it can take 0
        ub_z = max(0, ub_b) # make sure it can take 0
        zs = cp.intvar(lb_z, ub_z, shape=(len(dom_a),))
        for v, z_v in zip(dom_a, zs):
            encoding.append((a == v).implies(z_v == b))
            encoding.append((a != v).implies(z_v == 0))

        # result = sum(i*z_i)
        result = Operator("wsum", (dom_a, zs))
        return result, encoding


class Division(GlobalFunction):
    """
    Computes the integer division of the arguments, rounding towards zero: `int(x/y)`

    Warning: this is different from the Python's floor division operator `//`, which floors the result: `floor(x/y)`

    The difference exposes itself with negative numbers: -7/3 = -2.333..;
        * integer division (ours): `-7 div 3` = `int(-7/3)` = -2 (truncation)
        * floor division (Python): `-7 // 3` = `math.floor(-7/3)` = -3
    """

    def __init__(self, x: ExprLike, y: ExprLike):
        """
        Arguments:
            x (ExprLike): Expression or constant to divide
            y (ExprLike): Expression or constant to divide by
        """
        x, y = npint2int((x, y))
        super().__init__("div", (x, y))

    @property
    def args(self) -> tuple[int|Expression, int|Expression]:
        """ READ-ONLY, well-typed argument of this global function"""
        return self._args

    def __repr__(self) -> str:
        """
        Returns:
            str: String representation of integer division as 'x div y'
        """
        x,y = self.args
        return "{} div {}".format(f"({x})" if isinstance(x, Expression) else x,
                                  f"({y})" if isinstance(y, Expression) else y)

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of Integer Division global function, rounding towards zero.

        `x div y = q` implemented as `x = y * q + r` with `r` the remainder and `|r| < |y|`
        `r` can be positive or negative, so also ensure that `|y| * |q| <= |x|`

        Returns:
            tuple[Expression, list[Expression]]: A tuple containing the auxiliary variable representing the integer division, and a list of constraints defining it
        """
        x,y = self.args
        safen = []

        y_lb, y_ub = get_bounds(y)
        if y_lb <= 0 <= y_ub:
            safen = [y != 0]
            
        r = intvar(*get_bounds(x % y))  # remainder
        _div = intvar(*self.get_bounds())
        return _div, safen + [(x == (y * _div) + r), abs(r) < abs(y), abs(y) * abs(_div) <= abs(x)]

    def value(self) -> Optional[int]:
        """
        Returns:
            int: The integer division of the arguments, or None if the arguments are not assigned
        """
        vals = argvals_intexpr(self.args)
        if vals is None:
            return None
        x, y = vals

        try:
            return int(x / y)  # integer division, rounding towards zero
        except ZeroDivisionError:
            raise IncompleteFunctionError(f"Division by zero during value computation for expression {self}"
                                          + "\n Use argval(expr) to get the value of expr with relational "
                                            "semantics.")

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns the bounds of the Division global function

        Returns:
            tuple[int, int]: A tuple of (lower bound, upper bound) for the integer division
        """
        (x_lb, y_lb), (x_ub, y_ub) = get_bounds_intexpr(self.args)

        if y_lb <= 0 <= y_ub:
            if y_lb == y_ub:
                raise ZeroDivisionError(f"Domain of {self.args[1]} only contains 0")
            if y_lb == 0:
                y_lb = 1
            if y_ub == 0:
                y_ub = -1
            bounds = [
                int(x_lb / y_lb), int(x_lb / -1), int(x_lb / 1), int(x_lb / y_ub),
                int(x_ub / y_lb), int(x_ub / -1), int(x_ub / 1), int(x_ub / y_ub)
            ]
        else:
            bounds = [int(x_lb / y_lb), int(x_lb / y_ub), int(x_ub / y_lb), int(x_ub / y_ub)]

        return min(bounds), max(bounds)


class Modulo(GlobalFunction):
    """
    Computes the modulo of the arguments, the remainder with integer division (rounding towards zero): `x - (y * (x div y))`


    Warning: this is different from the Python's modulo operator `%`, which gives the remainder of the float division `x / y`

    There is also a difference in sign when using negative numbers:
        * modulo (ours): `7 mod -5` = 2 because `7 div -5` = -1 and `7 - (-5*-1)` = 2. Note how the sign of x is preserved.
        * modulo (Python): `7 % -5` = -3 because `7 // -5` = -2 and `7 - (-5*-2)` = -3. Note how the sign of y is preserved.
    """

    def __init__(self, x: ExprLike, y: ExprLike):
        """
        Arguments:
            x (ExprLike): Expression or constant for the dividend
            y (ExprLike): Expression or constant for the divisor
        """
        x, y = npint2int((x, y))
        super().__init__("mod", (x, y))

    @property
    def args(self) -> tuple[int|Expression, int|Expression]:
        """ READ-ONLY, well-typed argument of this global function"""
        return self._args

    def __repr__(self) -> str:
        """
        Returns:
            str: String representation with 'mod' as notation
        """
        x,y = self.args
        return "{} mod {}".format(f"({x})" if isinstance(x, Expression) else x,
                                  f"({y})" if isinstance(y, Expression) else y)

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of Modulo global function, using integer division (rounding towards zero)
        
        Decomposes `x mod y = z` as `x = k * y + z` with `|z| < |y|` and `sign(x) = sign(z)`
        https://en.wikipedia.org/wiki/Modulo
        https://marcelkliemannel.com/articles/2021/dont-confuse-integer-division-with-floor-division/
        """
        x,y = self.args
        safen = []

        y_lb, y_ub = get_bounds(y)
        if y_lb <= 0 <= y_ub:
            safen = [y != 0]

        _mod = intvar(*self.get_bounds())
        k = intvar(*get_bounds((x - _mod) // y))  # integer quotient (multiplier)
        return _mod, safen + [
            k * y + _mod == x,   # module is remainder of integer division
            abs(_mod) < abs(y),  # remainder is smaller than divisor
            x * _mod >= 0        # remainder is negative iff x is negative
        ]

    def value(self) -> Optional[int]:
        """
        Returns:
            int: The modulo of the arguments, or None if the arguments are not assigned
        """
        vals = argvals_intexpr(self.args)
        if vals is None:
            return None
        x, y = vals

        try:  # modulo defined with integer division
            return x - (y * int(x / y))
        except ZeroDivisionError:
            raise IncompleteFunctionError(f"Division by zero during value computation for expression {self}"
                                          + "\n Use argval(expr) to get the value of expr with relational "
                                            "semantics.")

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns the bounds of the Modulo global function

        Returns:
            tuple[int, int]: A tuple of (lower bound, upper bound) for the modulo
        """
        (lb1, lb2), (ub1, ub2) = get_bounds_intexpr(self.args)
        if lb2 == ub2 == 0:
            raise ZeroDivisionError("Domain of {} only contains 0".format(self.args[1]))

        # For small domains, compute exact bounds by enumeration.
        if (ub1 - lb1 + 1) * (ub2 - lb2 + 1) <= 10 ** 6:
            xs = np.arange(lb1, ub1 + 1)
            ys = np.arange(lb2, ub2 + 1)
            ys = ys[ys != 0]  # divisor is never 0 (partial function)
            
            rem = np.fmod(xs[:, None], ys[None, :]) # np.fmod implements truncated-division remainder
            return int(rem.min()), int(rem.max())

        # Otherwise fall back to an analytical over-approximation.
        # The remainder has the same sign as the dividend and satisfies both
        #   |remainder| <= |divisor| - 1   and   |remainder| <= |dividend|
        max_rem = max(abs(lb2), abs(ub2)) - 1  # largest possible |remainder|
        ub = min(ub1, max_rem) if ub1 > 0 else 0  # positive remainders need a positive dividend
        lb = max(lb1, -max_rem) if lb1 < 0 else 0  # negative remainders need a negative dividend
        return lb, ub


class Power(GlobalFunction):
    """
    Computes the power of the arguments, the base raised to the exponent: `base ** exponent`

    Only non-negative constant integer exponents are supported.
    """

    def __init__(self, base: Expression, exponent: int|np.integer):
        """
        Arguments:
            base (Expression): Expression to raise to the power
            exponent (int | np.integer): Non-negative integer exponent (constant only, no variable)
        """
        if not isinstance(base, Expression):
            raise TypeError(f"Power constraint takes an expression as first argument, not: {base} of type {type(base)}")
        if not isinstance(exponent, (int, np.integer)):
            raise TypeError(f"Power constraint takes an integer as second argument, not: {exponent} of type {type(exponent)}")
        if exponent < 0:
            raise ValueError(f"Power constraint only supports non-negative integer exponents, not: {exponent}")
        super().__init__("pow", (base, int(exponent)))

    @property
    def args(self) -> tuple[Expression, int]:
        """ READ-ONLY, well-typed argument of this global function"""
        return self._args

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of Power global function, using integer multiplication.

        Decomposes `base ** exp = _pow` as `_pow = base * base * ... * base` (exp times)

        Returns:
            tuple[Expression, list[Expression]]: A tuple containing the auxiliary variable representing the power, and a list of constraints defining it
        """
        base, exp = self.args
        if exp == 0:
            return intvar(1, 1), []  # need to return Expression

        _pow = base
        for _ in range(1,exp):
            _pow *= base
        return _pow,[]

    def value(self) -> Optional[int]:
        """
        Returns:
            int: The power of the arguments, or None if the arguments are not assigned
        """
        base, exp = self.args
        base_val = base.value()
        if base_val is None:
            return None

        return int(base_val**exp)  # exp >= 0, but int ** int is typed Any

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns the bounds of the Power global function

        Returns:
            tuple[int, int]: A tuple of (lower bound, upper bound) for the power
        """
        base, exp = self.args
        if exp == 0:
            return 1, 1

        # exp is guaranteed to be a constant greater than 0
        lb_base, ub_base = base.get_bounds()
    
        bounds = [lb_base ** exp, ub_base ** exp]
        if lb_base < 0 < ub_base:
            bounds.append(0)

        return min(bounds), max(bounds)


class Element(GlobalFunction):
    """
    The `Element(Arr, Idx)` global function allows indexing into an array with a decision variable.

    Its return value will be the value of the array element at the index specified by the decision
    variable's value.

    When you index into a :class:`NDVarArray <cpmpy.expressions.variables.NDVarArray>` (e.g. when creating a `Arr=boolvar(shape=...)` or
    `Arr=intvar(lb,ub, shape=...)` using :func:`boolvar() <cpmpy.expressions.variables.boolvar>` or :func:`intvar() <cpmpy.expressions.variables.intvar>`), or index into a list wrapped as `Arr = cpm_array(lst)` using :func:`cpm_array() <cpmpy.expressions.variables.cpm_array>`,
    then using standard Python indexing, e.g. `Arr[Idx]` with `Idx` an integer decision variable,
    will automatically create this `Element(Arr, Idx)` object.

    Note: because Element is a numeric global function, the return type of the `Element` function
    is always numeric, even if `Arr` only contains Boolean variables.

    Note: Element only supports 1D arrays; use NDElement for multi-dimensional indexing.
    """

    def __init__(self, arr: ListLike[ExprLike], idx: Expression):
        """
        Arguments:
            arr (ListLike[ExprLike]): List of expressions or constants to index into
            idx (Expression): Integer expression for the index (not a Boolean expression)
        """
        if not isinstance(idx, Expression):
            raise TypeError(f"Element(arr, idx) takes an integer expression as second argument, got {type(idx)}: {idx}")
        if idx.is_bool():
            raise TypeError(f"Element(arr, idx) takes an integer expression as second argument, not a boolean expression: {idx}")
        if isinstance(arr, np.ndarray):
            if arr.ndim != 1:
                raise TypeError("Element only supports 1D arrays. Use NDElement for multi-dimensional arrays.")
        elif is_any_list(arr) and any(is_any_list(el) for el in arr):
            raise TypeError("Element only supports 1D arrays. Use NDElement for multi-dimensional arrays.")
        assert len(arr) > 0, "Element: array should not be empty"

        if isinstance(arr, NDVarArray):
            nd_arr = arr
        else:
            nd_arr = cpm_array(arr)

        super().__init__("element", (nd_arr, idx))  # most likely already an NDVarArray

    @property
    def args(self) -> tuple[NDVarArray, Expression]:
        """ READ-ONLY, well-typed argument of this global function"""
        return self._args

    def __getitem__(self, index: Any) -> NoReturn:
        raise CPMpyException("For using multi-dimensional Element, use comma-separated indices on the original array, e.g. instead of Arr[Idx1][Idx2], do Arr[Idx1, Idx2].")

    def value(self) -> Optional[int]:
        """
        Returns:
            Optional[int]: The value of the array element at the given index, or None if the index is not assigned or the array element is not assigned
        """
        arr, idx = self.args
        if any(argval(v) is None for v in arr):
            return None
        vidx = argval(idx)
        if vidx is None:
            return None

        if vidx < 0 or vidx >= len(arr):
            raise IncompleteFunctionError(f"Index {vidx} out of range for array of length {len(arr)} while calculating value for expression {self}"
                                            + "\n Use argval(expr) to get the value of expr with relational semantics.")
        return argval(arr[vidx])  # can be None

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of Element global function.

        The index variable must be within the bounds of the array.

        This decomposition uses an auxiliary variable and implication constraints.

        Returns:
            tuple[Expression, list[Expression]]: A tuple containing the auxiliary variable representing the element value, and a list of constraints defining it
        """
        arr, idx = self.args

        idx_lb, idx_ub = get_bounds(idx)
        defining = []
        if not (idx_lb >= 0 and idx_ub < len(arr)):
            defining += [idx >= 0, idx < len(arr)]

        aux = intvar(*self.get_bounds())

        lb, ub = max(idx_lb, 0), min(idx_ub, len(arr)-1)
        return aux, [implies(idx == i, aux == arr[i]) for i in range(lb, ub+1)] + defining

    def decompose_linear(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of Element global function.

        The index variable must be within the bounds of the array.

        This decomposition uses a weighted sum over the array elements times Boolean indicator for the index.

        Returns:
            tuple[Expression, list[Expression]]: A tuple containing the expression representing the element value, and an empty list of constraints (no auxiliary variables needed)
        """
        arr, idx = self.args

        idx_lb, idx_ub = get_bounds(idx)
        defining = []
        if not (idx_lb >= 0 and idx_ub < len(arr)):
            defining += [idx >= 0, idx < len(arr)]

        lb, ub = max(idx_lb, 0), min(idx_ub, len(arr)-1)
        return cp.sum((idx == i)*arr[i] for i in range(lb, ub+1)), defining

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns the bounds of the global function

        Returns:
            tuple[int, int]: A tuple of (lower bound, upper bound) for the element value
        """
        arr, idx = self.args
        bnds = [get_bounds(x) for x in arr]
        return min(lb for lb,ub in bnds), max(ub for lb,ub in bnds)

    def __repr__(self) -> str:
        """
        Custom string representation of the Element global function in 'Arr[Idx]' format.

        Returns:
            str: String representation of the Element global function.
        """
        with np.printoptions(linewidth=sys.maxsize, threshold=sys.maxsize):
            return f"{self.args[0]}[{self.args[1]}]"


class NDElement(GlobalFunction):
    """
    The `NDElement(Arr, Indices)` global function allows indexing into a multi-dimensional array
    with multiple decision variables.
    """

    def __init__(self, arr: ListLike[ExprLike], indices: ListLike[Expression]):
        """
        Arguments:
            arr (ListLike[ExprLike]): Multi-dimensional array of expressions or constants to index into
            indices (ListLike[Expression]): Integer expressions for each dimension index (no Boolean expressions)
        """
        if not is_any_list(indices):
            raise TypeError(f"NDElement(arr, indices) takes a list of index expressions, not: {indices}")
        for i, idx in enumerate(indices):
            assert isinstance(idx, Expression), f"NDElement(arr, indices) takes integer expressions as indices, got {type(idx)} at position {i}: {idx}"
            if idx.is_bool():
                raise TypeError(f"NDElement(arr, indices) takes integer expressions as indices, not boolean expressions: {idx}")

        nd_array: NDVarArray
        if isinstance(arr, NDVarArray):
            nd_array = arr
        else:
            nd_array = cpm_array(arr)

        if nd_array.ndim <= 1:
            raise TypeError("NDElement only supports multi-dimensional arrays. Use cpmpy.globalfunctions.Element for 1D arrays.")
        if len(indices) != nd_array.ndim:
            raise ValueError(f"NDElement expects {nd_array.ndim} indices, got {len(indices)}")

        super().__init__("nd_element", (nd_array, *tuple(indices)))

    @property
    def args(self) -> tuple[Any, ...]:  # (NDVarArray, *indices), which `tuple[NDVarArray, *tuple[Expression, ...]]` only expresses on Python 3.11+
        """ READ-ONLY, well-typed argument of this global function"""
        return self._args

    def __getitem__(self, index: Any) -> NoReturn:
        raise CPMpyException("For using multi-dimensional Element, use comma-separated indices on the original array.")

    def value(self) -> Optional[int]:
        """
        Returns:
            Optional[int]: The value of the array element at the given indices, or None if any index is not assigned or the array element is not assigned
        """
        arr, *indices = self.args
        if any(argval(v) is None for v in arr.flat):
            return None
        vidxs = [argval(idx) for idx in indices]
        if any(v is None for v in vidxs):
            return None
        for v, dim in zip(vidxs, arr.shape):
            if v < 0 or v >= dim:
                raise IncompleteFunctionError(
                    f"Index {v} out of range for dimension size {dim} while calculating value for expression {self}"
                    + "\n Use argval(expr) to get the value of expr with relational semantics."
                )
        return argval(arr[tuple(vidxs)])

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of NDElement global function.

        Rewritten as 1-D Element with a linear index into the flattened array (offset 0).
        Example: 2x3 array ``arr = [[10, 20, 30], [40, 50, 60]]`` and indices ``(1, 2)``
        gives ``arr[1, 2] == 60``. After Decomposing to 1-D Element, ``arr.reshape(-1)`` is
        ``[10, 20, 30, 40, 50, 60]`` and the linear index is ``1*3 + 2 = 5``.

        Symbolically, for a AxB array and expression indices ``(x,y)``
        the linear index is ``x*B + y``.

        More generally, for an N-dimensional array with sizes D1,D2,...,Dn
        and expression indices ``(X1,X2,...,Xn)``
        the linear index is ``X1*(D2*...*Dn) + X2*(D3*...*Dn) + ... + X(n-1)*Dn + Xn``.

        Returns:
            tuple[Expression, list[Expression]]: The Element expression and an empty list of defining constraints
        """
        arr, *indices = self.args
        shape = arr.shape

        defining = []
        flat_index: list[Expression] = []
        for dim_idx, dim_var in enumerate(indices):
            dim_size = shape[dim_idx]
            lb, ub = dim_var.get_bounds()

            if lb < 0 or ub >= dim_size:
                defining += [dim_var >= 0, dim_var < dim_size]

            flat_index.append(dim_var * math.prod(shape[dim_idx+1:]))  # Xi*(D(i+1)*...*Dn)
        
        return Element(arr.reshape(-1), cp.sum(flat_index)), defining

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns the bounds of the global function

        Returns:
            tuple[int, int]: A tuple of (lower bound, upper bound) for the element value
        """
        arr, *_ = self.args
        bnds = [get_bounds(x) for x in arr.flat]
        return min(lb for lb, ub in bnds), max(ub for lb, ub in bnds)

    def __repr__(self) -> str:
        """
        Custom string representation of the NDElement global function in 'Arr[i0, i1, ...]' format.

        Returns:
            str: String representation of the NDElement global function.
        """
        arr, *indices = self.args
        idx_repr = ", ".join(str(i) for i in indices)
        with np.printoptions(linewidth=sys.maxsize, threshold=sys.maxsize):
            return f"{arr}[{idx_repr}]"

def element(arg_list):
    """
    .. deprecated:: 1.0.0
        Please use :meth:`Element(arr,idx)` instead of :meth:`element([arr,idx])`.

    Arguments:
        arg_list (list[Expression]): List containing array and index (2 elements)

    Returns:
        Element: An Element global function instance
    """
    warnings.warn("Deprecated, use Element(arr,idx) instead, will be removed", DeprecationWarning)
    assert (len(arg_list) == 2), "Element expression takes 2 arguments: Arr, Idx"
    return Element(arg_list[0], arg_list[1])


class Count(GlobalFunction):
    """
    The Count global function represents the number of occurrences of a value in an array
    """

    def __init__(self, arr: ListLike[ExprLike], val: ExprLike):
        """
        Arguments:
            arr (ListLike[ExprLike]): List of expressions or constants to count in
            val (ExprLike): 'Value' to count occurrences of (can also be an expression)
        """
        if not is_any_list(arr):
            raise TypeError(f"Count(arr, val) takes an array of expressions as first argument, not: {arr}")
        if is_any_list(val):
            raise TypeError(f"Count(arr, val) takes a numeric expression as second argument, not a list: {val}")
        arr_lst: list[int|Expression]
        if isinstance(arr, np.ndarray):  # flatten; tolist() makes python ints of an int array
            arr_lst = arr.ravel().tolist() if arr.dtype.kind in "iu" else list(npint2int(arr.flat))
        else:
            arr_lst = list(npint2int(arr))
        val, = npint2int((val,))
        super().__init__("count", (arr_lst, val))

    @property
    def args(self) -> tuple[list[int|Expression], int|Expression]:
        """ READ-ONLY, well-typed argument of this global function"""
        return self._args

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of the Count global function.

        Does not require the use of auxiliary variables, simply count the number of variables that take the given value.

        Returns:
            tuple[Expression, list[Expression]]: A tuple containing the sum expression representing the count, and an empty list of constraints (no auxiliary variables needed)
        """
        arr, val = self.args
        return cp.sum((a == val) for a in arr), []

    def value(self) -> Optional[int]:
        """
        Returns:
            Optional[int]: The number of occurrences of val in arr, or None if val or any element in arr is not assigned
        """
        arr, val = self.args
        vals = argvals_intexpr([*arr, val])
        if vals is None:
            return None

        *varr, vval = vals
        return sum((a == vval) for a in varr)

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns the bounds of the global function

        Returns:
            tuple[int, int]: A tuple of (lower bound, upper bound) for the count value
        """
        arr, val = self.args
        return 0, len(arr)



class Among(GlobalFunction):
    """
    The Among global function counts how many variables in an array take values that are in a given set of values.

    This is similar to :class:`Count <cpmpy.expressions.globalfunctions.Count>`, but instead of counting occurrences of a single value,
    it counts occurrences of any value in a set. For example, `Among([x1, x2, x3, x4], [1, 2])`
    returns the number of variables among x1, x2, x3, x4 that take the value 1 or 2.
    """

    def __init__(self, arr: ListLike[ExprLike], vals: ListLike[int|np.integer]):
        """
        Arguments:
            arr (ListLike[ExprLike]): List of expressions or constants to count occurrences in
            vals (ListLike[int | np.integer]): List of integer constants whose occurrences are counted
        """
        if not is_any_list(arr) or not is_any_list(vals):
            raise TypeError(f"Among takes as input two arrays, not: {arr} and {vals}")
        if any(isinstance(val, Expression) for val in vals):
            raise TypeError(f"Among takes a set of integer values as input, not {vals}")
        arr_lst: list[int|Expression]
        if isinstance(arr, np.ndarray):  # flatten; tolist() makes python ints of an int array
            arr_lst = arr.ravel().tolist() if arr.dtype.kind in "iu" else list(npint2int(arr.flat))
        else:
            arr_lst = list(npint2int(arr))
        vals_lst = list(np.asarray(vals).tolist())  # converts np ints to python ints
        super().__init__("among", (arr_lst, vals_lst))

    @property
    def args(self) -> tuple[list[int|Expression], list[int]]:
        """ READ-ONLY, well-typed argument of this global function"""
        return self._args

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of the Among global function.

        Among is decomposed into a sum of :class:`Count <cpmpy.expressions.globalfunctions.Count>` global functions, one for each value in the set.
        For example, `Among(arr, [1, 2, 3])` is decomposed as `Count(arr, 1) + Count(arr, 2) + Count(arr, 3)`.

        Returns:
            tuple[Expression, list[Expression]]: A tuple containing the sum expression representing the total number of occurrences, and an empty list of constraints (no auxiliary variables needed)
        """
        arr, vals = self.args
        return cp.sum(Count(arr, val) for val in vals), []

    def value(self) -> Optional[int]:
        """
        Returns:
            Optional[int]: The number of variables in arr that take a value present in vals, or None if any element in arr is not assigned
        """
        arr, vals = self.args
        varr = argvals_intexpr(arr)
        if varr is None:
            return None

        vals_set = frozenset(vals)  # faster lookups below
        return sum(var_val in vals_set for var_val in varr)

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns the bounds of the global function

        Returns:
            tuple[int, int]: A tuple of (lower bound, upper bound) for the among count value
        """
        arr, vals = self.args
        return 0, len(arr)


class NValue(GlobalFunction):
    """
    The NValue global function counts the number of distinct values in an array.

    For example, if variables [x1, x2, x3, x4] take values [1, 2, 1, 3] respectively,
    then `NValue([x1, x2, x3, x4])` returns 3 (the distinct values are 1, 2, and 3).
    """

    def __init__(self, arr: ListLike[ExprLike]):
        """
        Arguments:
            arr (ListLike[ExprLike]): List of expressions or constants to count distinct values in
        """
        if not is_any_list(arr):
            raise ValueError(f"NValue(arr) takes an array as input, not: {arr}")
        args: tuple[int|Expression, ...]
        if isinstance(arr, np.ndarray):  # flatten; tolist() makes python ints of an int array
            args = tuple(arr.ravel().tolist()) if arr.dtype.kind in "iu" else npint2int(arr.flat)
        else:
            args = npint2int(arr)
        super().__init__("nvalue", args)

    @property
    def args(self) -> tuple[int|Expression, ...]:
        """ READ-ONLY, well-typed argument of this global function"""
        return self._args

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of the NValue global function.

        NValue is decomposed by checking, for each possible value in the domain range,
        whether at least one variable takes that value. The sum of these Boolean checks
        gives the number of distinct values.

        Based on "simple decomposition" from:

            Bessiere, Christian, et al. "Decomposition of the NValue constraint."
            International Conference on Principles and Practice of Constraint Programming.
            Berlin, Heidelberg: Springer Berlin Heidelberg, 2010.

        Returns:
            tuple[Expression, list[Expression]]: A tuple containing the sum expression representing the number of distinct values, and an empty list of constraints (no auxiliary variables needed)
        """
        lbs, ubs = get_bounds(self.args)
        lb, ub = min(lbs), max(ubs)

        return cp.sum(cp.any(a == v for a in self.args) for v in range(lb, ub+1)), []

    def value(self) -> Optional[int]:
        """
        Returns:
            Optional[int]: The number of distinct values in the array, or None if any element in arr is not assigned
        """
        vargs = argvals_intexpr(self.args)
        if vargs is None:
            return None

        return len(set(vargs))

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns the bounds of the global function

        Returns:
            tuple[int, int]: A tuple of (lower bound, upper bound) for the number of distinct values
        """
        return 1, len(self.args)


class NValueExcept(GlobalFunction):
    """
    The NValueExcept global function counts the number of distinct values in an array,
    excluding a specified value.

    For example, if variables [x1, x2, x3, x4] take values [1, 2, 1, 0] respectively,
    then `NValueExcept([x1, x2, x3, x4], 0)` returns 2 (the distinct values are 1 and 2,
    excluding 0).
    """

    def __init__(self, arr: ListLike[ExprLike], n: int|np.integer):
        """
        Arguments:
            arr (ListLike[ExprLike]): List of expressions or constants to count distinct values in
            n (int | np.integer): Integer constant to exclude from the count
        """
        if not is_any_list(arr):
            raise ValueError("NValueExcept takes an array as input")
        if not is_num(n):
            raise ValueError(f"NValueExcept takes an integer as second argument, but got {n} of type {type(n)}")
        arr_lst: list[int|Expression]
        if isinstance(arr, np.ndarray):  # flatten; tolist() makes python ints of an int array
            arr_lst = arr.ravel().tolist() if arr.dtype.kind in "iu" else list(npint2int(arr.flat))
        else:
            arr_lst = list(npint2int(arr))
        super().__init__("nvalue_except", (arr_lst, int(n)))  # make sure no np integer

    @property
    def args(self) -> tuple[list[int|Expression], int]:
        """ READ-ONLY, well-typed argument of this global function"""
        return self._args

    def decompose(self) -> tuple[Expression, list[Expression]]:
        """
        Decomposition of the NValueExcept global function.

        NValueExcept is decomposed similarly to :class:`NValue <cpmpy.expressions.globalfunctions.NValue>`, by checking for each possible value
        in the domain range (except the excluded value n) whether at least one variable
        takes that value, and counting for how many values that was the case.

        Returns:
            tuple[Expression, list[Expression]]: A tuple containing the sum expression representing the number of distinct values (excluding n), and an empty list of constraints (no auxiliary variables needed)
        """
        arr, n = self.args

        lbs, ubs = get_bounds(arr)
        lb, ub = min(lbs), max(ubs)

        return cp.sum([cp.any(a == v for a in arr) for v in range(lb, ub+1) if v != n]), []

    def value(self) -> Optional[int]:
        """
        Returns:
            Optional[int]: The number of distinct values in the array, excluding value n, or None if any element in arr is not assigned
        """
        arr, n = self.args
        varr = argvals_intexpr(arr)
        if varr is None:
            return None

        if n in varr:
            return len(set(varr)) - 1  # don't count 'n'
        else:
            return len(set(varr))

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns the bounds of the global function

        Returns:
            tuple[int, int]: A tuple of (lower bound, upper bound) for the number of distinct values (excluding n)
        """
        arr, n = self.args
        return 0, len(arr)


class FloatSum:
    """
    Objective-only weighted sum with float coefficients over decision variables.

    Does not inherit from Expression because it is objective only and has float :meth:`value`.

    Pass to **solver** :meth:`s.minimize() <cpmpy.solvers.solver_interface.SolverInterface.minimize>` / :meth:`s.maximize() <cpmpy.solvers.solver_interface.SolverInterface.maximize>` only.
    Supported solvers declare ``Expression | FloatSum`` on those methods (e.g. ortools, minizinc, z3, hexaly and the MIP solvers).

    After solve, use :meth:`value` for the objective value. :meth:`s.objective_value() <cpmpy.solvers.solver_interface.SolverInterface.objective_value>`
    is ``None`` when the native result is not integral.

    Accepts only (numpy) floats as coefficients, decision variables (including NegBoolView) as terms,
    and an optional float constant term (default ``0.0``).
    """
    name: Final = "floatsum"
    coeffs: np.ndarray
    vars: NDVarArray
    const: float

    def __init__(self, coeffs: ListLike[float|np.floating], vars: ListLike[_NumVarImpl], const: float|np.floating = 0.0):
        """
        Arguments:
            coeffs (ListLike[float | np.floating]): Float coefficients for the weighted sum
            vars (ListLike[_NumVarImpl]): Decision variables (including NegBoolView) as terms
            const (float | np.floating, optional): Constant term added to the sum (default 0.0)
        """
        self.coeffs = np.asarray(coeffs, dtype=float).reshape(-1)
        self.const = float(const)
        if isinstance(vars, NDVarArray):
            self.vars = vars
        else:
            self.vars = cpm_array(vars)
        if self.vars.ndim > 1:  # must reshape to 1D
            flat = self.vars.reshape(-1)
            # typing is wrong: numpy preserves our ndarray subclass
            self.vars = cast(NDVarArray, flat)

        if self.coeffs.size != self.vars.size:
            raise TypeError(f"FloatSum(coeffs, terms) expects equal lengths, got {self.coeffs.size} coefficients and {self.vars.size} terms")
        if self.coeffs.size == 0:
            raise TypeError("FloatSum(coeffs, terms) expects at least one term")

    def __repr__(self) -> str:
        if self.const != 0.0:
            return f"FloatSum({list(self.coeffs)}, {list(self.vars)}, constant={self.const})"
        return f"FloatSum({list(self.coeffs)}, {list(self.vars)})"

    def value(self) -> Optional[float]:
        vals = argvals_intexpr(self.vars)
        if vals is None:
            return None
        return float(np.dot(self.coeffs, vals) + self.const)

    def components(self, allow_negbool=False) -> tuple[np.ndarray, NDVarArray, float]:
        """
        Return ``(coeffs, vars, const)``
        
        if `allow_negbool` is False (default), we will eliminate all :class:`~cpmpy.expressions.variables.NegBoolView`
        ``w * ~bv`` becomes ``w - w * bv`` (coeff ``-w`` on ``bv._bv``, constant ``+w``).
        """
        if allow_negbool or not any(isinstance(v, NegBoolView) for v in self.vars):
            return self.coeffs, self.vars, self.const
        else:
            ws: list[float] = []
            vs: list[_NumVarImpl] = []
            const = self.const
            for w, v in zip(self.coeffs, self.vars):
                if isinstance(v, NegBoolView):
                    ws.append(-w)
                    vs.append(v._bv)
                    const += w
                else:
                    ws.append(w)
                    vs.append(v)
            return np.asarray(ws, dtype=float), cpm_array(vs), const

    def _raise_objective_only(self) -> NoReturn:
        raise TypeError("FloatSum cannot be used as an expression, only as an objective. Pass it directly to solver minimize()/maximize().")

    def __eq__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __ne__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __lt__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __le__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __gt__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __ge__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __add__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __radd__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __sub__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __rsub__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __mul__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __rmul__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __truediv__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __rtruediv__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __floordiv__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __rfloordiv__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __mod__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __rmod__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __pow__(self, other: object, modulo: object = None) -> NoReturn: self._raise_objective_only()
    def __rpow__(self, other: object) -> NoReturn: self._raise_objective_only()
    def __neg__(self) -> NoReturn: self._raise_objective_only()
    def __abs__(self) -> NoReturn: self._raise_objective_only()
