#!/usr/bin/env python
#-*- coding:utf-8 -*-
from __future__ import annotations
##
## expressions.py
##
"""
    The :class:`~cpmpy.expressions.core.Expression` superclass and common subclasses :class:`~cpmpy.expressions.core.Comparison` and :class:`~cpmpy.expressions.core.Operator`.
    
    None of these objects should be directly created, they are automatically created through operator
    overloading on variables and expressions.

    Here is a list of standard python operators and what object (with what expr.name) it creates:

    Comparisons
    -----------
    ===================  ==========================
    Python Operator      CPMpy Object                     
    ===================  ==========================
    `x == y`             `Comparison("==", x, y)`         
    `x != y`             `Comparison("!=", x, y)`         
    `x < y`              `Comparison("<", x, y)`          
    `x <= y`             `Comparison("<=", x, y)`         
    `x > y`              `Comparison(">", x, y)`          
    `x >= y`             `Comparison(">=", x, y)`         
    ===================  ==========================

    Arithmetic Operators
    --------------------
    ===========================  ===============================================
    Python Operator              CPMpy Object                                  
    ===========================  ===============================================
    `-x`                         `Operator("-", [x])`                          
    `x + y`                      `Operator("sum", [x, y])`                     
    `sum([x,y,z])`               `Operator("sum", [x, y, z])`                  
    `sum([c0*x, c1*y, c2*z])`    `Operator("wsum", [[c0, c1, c2], [x, y, z]])` 
    `x - y`                      `Operator("sum", [x, -y])`                    
    `x * y`                      `globalfunctions.Multiplication(x, y)`
    `x // y`                     `globalfunctions.Division([x, y])` (integer division, rounding towards zero)
    `x % y`                      `globalfunctions.Modulo([x, y])` (remainder after integer division)
    `x ** y`                     `globalfunctions.Power([x, y])`
    ===========================  ===============================================

    
    Logical Operators
    -----------------
    ===================  =======================================================
    Python Operator      CPMpy Object  
    ===================  =======================================================                                        
    `x & y`              `Operator("and", [x, y])`                             
    `x | y`              `Operator("or", [x, y])`                              
    `~x`                 `Operator("not", [x])` or `NegBoolView(x)` if Boolean 
    `x ^ y`              `globalconstraints.Xor([x, y])`
    ===================  =======================================================

    Python has no built-in operator for `implication` that can be overloaded.
    CPMpy hence has a function :func:`~cpmpy.expressions.core.Expression.implies` that can be called:

    ===================  ======================
    Python Operator      CPMpy Object          
    ===================  ======================
    `x.implies(y)`       `Operator("->", [x,y])` 
    ===================  ======================

    Apart from operator overloading, expressions implement two important functions:

    - :func:`~cpmpy.expressions.core.Expression.is_bool`   
        which returns whether the return type of the expression is Boolean.
        If it does, the expression can be used as top-level constraint
        or in logical operators.

    - :func:`~cpmpy.expressions.core.Expression.value`    
        computes the value of this expression, by calling .value() on its
        subexpressions and doing the appropriate computation
        this is used to conveniently print variable values, objective values
        and any other expression value (e.g. during debugging).

    :class:`~cpmpy.expressions.core.Description` bundles optional human-readable text and print flags for
    :meth:`~cpmpy.expressions.core.Expression.set_description`, which can override :meth:`~cpmpy.expressions.core.Expression.__str__`.

    ===============
    List of classes
    ===============
    .. autosummary::
        :nosignatures:

        Expression
        BoolVal
        Comparison
        Operator
        Description
"""
import copy
import warnings
from dataclasses import dataclass
from typing import Any, Final, Optional, TypeAlias, TypeVar, Union, Sequence, Iterable
import numpy as np
import cpmpy as cp

from .utils import is_num, is_any_list, flatlist, get_bounds, is_boolexpr, is_true_cst, is_false_cst, argvals, is_bool
from ..exceptions import TypeError

# Common typing helpers
T = TypeVar("T")
ListLike: TypeAlias = Union[Sequence[T], np.ndarray]  # similar to is_any_list() check  (Sequence a bit more general than list/tuple)
ExprLike: TypeAlias = Union["Expression", int, np.integer, np.bool_]  # expression or int (incl np variants, e.g. user facing)
BoolExprLike: TypeAlias = Union["Expression", bool, np.bool_]  # subtype of ExprLike (bool subtype int)
NestedBoolExprLike: TypeAlias = Union[BoolExprLike, ListLike["NestedBoolExprLike"]]  # single or (nested) ListLike of BoolExprLike

class Expression(object):
    """
    An Expression represents a symbolic function with a `self.name` and `self.args` (arguments)

    Each Expression is considered to be a function whose value can be used
      in other expressions

    Expressions may implement:

    - :attr:`~cpmpy.expressions.core.Expression.args`:                  can override it with a narrower type for the arguments
    - :func:`~cpmpy.expressions.core.Expression.is_bool`:               whether its return type is Boolean
    - :func:`~cpmpy.expressions.core.Expression.value`:                 the value of the expression, default None
    - :func:`implies(x) <cpmpy.expressions.core.Expression.implies>`:   logical implication of this expression towards `x`
    - :func:`~cpmpy.expressions.core.Expression.__repr__`:              canonical string representation of the expression
    - :meth:`~cpmpy.expressions.core.Expression.__str__`:               human-readable string representation of the expression, returns description if set.
    - :meth:`~cpmpy.expressions.core.Expression.set_description`:      optional custom :meth:`__str__` text (class default ``_description`` is ``None``; set on the instance when used)
    - any ``__op__`` python operator overloading
    """
    _description: Optional[Description] = None

    def __init__(self, name: str, arg_list: tuple[Any, ...], has_subexpr: Optional[bool] = None):
        """
        Constructor of the Expression class

        Users should never call this constructor directly, but use the existing (global) constraints/functions.

        - name (str): name of the Expression
        - arg_list (tuple[Any,...]): arguments of the expression, stored as-is (do preprocessing in the subclass)
                Requirement: Expressions should only be stored in arguments that are (nested) ListLike's, not inside other custom objects
                Tip1: store lists of constants as np.ndarray, so we can see it is constant without recursing into it
                Tip2: keep your NDVarArrays as is; if you require them to be 1D, do .reshape(-1) to flatten them
        - has_subexpr (Optional[bool]): provide this if you know the answer already, to avoid computing it
        """
        self.name = name
        if not isinstance(arg_list, tuple):
            warnings.warn(f"DEPRECATED: Argument list of {name} is not a tuple, update the constructor!", UserWarning)
            arg_list = tuple(arg_list)
        self._args = arg_list
        self._has_subexpr = has_subexpr

    @property
    def args(self) -> tuple[Any, ...]:
        """ READ-ONLY access to the expression's arguments.
            Use :func:`~cpmpy.expressions.core.Expression.update_args` to update the arguments.

            Subclasses can override this property to return a more precisely typed tuple.
        """
        return self._args

    def update_args(self, args: Iterable[Any], has_subexpr: Optional[bool] = None) -> None:
        """ Allows in-place update of the expression's arguments.
            Resets all cached computations which depend on the expression tree.

            - args (Iterable[Any]): new arguments
            - has_subexpr (Optional[bool]): provide this if you know the answer already, to avoid computing it
        """
        self._args = tuple(args)
        self._has_subexpr = has_subexpr

    def set_description(self, txt: str, override_print: bool = True, full_print: bool = False) -> None:
        self._description = Description(txt, override_print, full_print)

    def __str__(self) -> str:
        """subclasses should override _format, not __repr__ or __str__"""
        d = self._description
        if d is not None and d.override_print:
            out = d.text
            if d.full_print:
                out += " -- " + repr(self)
            return out
        return self._format(canonical=False)

    def __repr__(self) -> str:
        """subclasses should override _format, not __repr__ or __str__"""
        return self._format(canonical=True)

    def _format(self, canonical: bool) -> str:
        """Format the expression as a string, subclasses can override this method to provide a custom format."""
        parts = [format_arg(arg, canonical) for arg in self.args]
        return "{}({})".format(self.name, ", ".join(parts))

    def __hash__(self) -> int:
        return hash(self.__repr__())

    def has_subexpr(self) -> bool:
        """ Does it contain nested :class:`Expressions <cpmpy.expressions.core.Expression>` (anything other than a :class:`~cpmpy.expressions.variables._NumVarImpl` or a constant)?
            Is of importance when deciding whether certain transformations are needed
            along particular paths of the expression tree.
            Results are cached for future calls and reset when the expression changes
            (in-place argument update).
        """
        # return previously computed result
        if self._has_subexpr is not None:
            return self._has_subexpr
        
        # micro-optimisations, cache the lookups
        _NumVarImpl = cp.expressions.variables._NumVarImpl
        _NDVarArray = cp.expressions.variables.NDVarArray

        # Initialize stack with direct access to private _args
        stack = list(self._args)

        while stack:
            el = stack.pop()
            if isinstance(el, Expression):
                if not isinstance(el, (_NumVarImpl, BoolVal)):
                    self._has_subexpr = True
                    return True
                # else: its var/const, continue with the rest
            elif isinstance(el, _NDVarArray):
                if el.has_subexpr():
                    self._has_subexpr = True
                    return True
                # else: all good, continue with the rest
            elif isinstance(el, np.ndarray):
                if el.dtype == object:
                    stack.extend(el.flat)  # check its elements
                # else: only constants, continue with the rest
            elif isinstance(el, (list, tuple)):
                stack.extend(el)  # check its elements

        # No subexpressions found
        self._has_subexpr = False
        return False

    def is_bool(self) -> bool:
        """ is it a Boolean (return type) Operator?
            Default: yes
        """
        return True

    def value(self) -> Optional[int]:
        raise NotImplementedError(f"`value` is not yet implemented for type {self}")

    def get_bounds(self) -> tuple[int, int]:
        if self.is_bool():
            return 0, 1  # default for boolean expressions
        raise NotImplementedError(f"`get_bounds` is not implemented for type {self}")

    def implies(self, other: BoolExprLike, simplify: bool = False) -> "Expression":
        """Implication constraint: ``self -> other``.

        Python does not offer relevant syntax for implication, call this method instead.
        For double reification (<->), use equivalence ``self == other``.

        Args:
            other (BoolExprLike): the right-hand-side of the implication
            simplify (bool): if True, simplify by eliminating True/False constants (might remove expressions & their variables from user-view)

        Returns:
            Expression: the implication constraint or a BoolVal if simplified

        Simplification rules:
            - self -> True :: BoolVal(True)
            - self -> False :: ~self (Boolean inversion)
        """
        if not simplify:
            return Operator('->', (self, other))

        if isinstance(other, Expression):
            if isinstance(other, BoolVal):  # simplify
                if other.args[0]:
                    return BoolVal(True)
                return self.__invert__()  # not self
            return Operator('->', (self, other))
        else:  # simplify
            assert isinstance(other, bool) or isinstance(other, np.bool_), f"implies: other must be a boolean, got {other}"
            if other:
                return BoolVal(True)
            return self.__invert__()  # not self

    # Comparisons
    def __eq__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__eq__(self)
        # BoolExpr == 1|true|0|false, common case, simply BoolExpr
        if self.is_bool() and is_num(other):
            if other is True or other == 1:
                return self
            if other is False or other == 0:
                return ~self
        return Comparison("==", self, other)

    def __ne__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__ne__(self)
        return Comparison("!=", self, other)

    def __lt__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__gt__(self)
        return Comparison("<", self, other)

    def __le__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__ge__(self)
        return Comparison("<=", self, other)

    def __gt__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__lt__(self)
        return Comparison(">", self, other)

    def __ge__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__le__(self)
        return Comparison(">=", self, other)

    # Boolean Operators
    # Implements bitwise operations & | ^ and ~ (and, or, xor, not)
    def __and__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__rand__(self)
        # some simple constant removal
        if is_true_cst(other):
            return self
        # catch beginner mistake
        if is_num(other) and not is_bool(other):
            raise TypeError(f"{self}&{other} is not valid because {other} is a number, did you forget to put brackets? "
                            f"E.g. always write (x==2)&(y<5).")
        return Operator("and", [self, other])

    def __rand__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__and__(self)
        # some simple constant removal
        if is_true_cst(other):
            return self
        # catch beginner mistake
        if is_num(other) and not is_bool(other):
            raise TypeError(f"{other}&{self} is not valid because {other} is a number, "
                            f"did you forget to put brackets? E.g. always write (x==2)&(y<5).")
        return Operator("and", [other, self])

    def __or__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__ror__(self)
        # some simple constant removal
        if is_false_cst(other):
            return self
        # catch beginner mistake
        if is_num(other) and not is_bool(other):
            raise TypeError(f"{self}|{other} is not valid because {other} is a number, "
                            f"did you forget to put brackets? E.g. always write (x==2)|(y<5).")
        return Operator("or", [self, other])

    def __ror__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__or__(self)
        # some simple constant removal
        if is_false_cst(other):
            return self
        # catch beginner mistake
        if is_num(other) and not is_bool(other):
            raise TypeError(f"{other}|{self} is not valid because {other} is a number, "
                            f"did you forget to put brackets? E.g. always write (x==2)|(y<5).")
        return Operator("or", [other, self])

    def __xor__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__rxor__(self)
        # some simple constant removal
        if is_true_cst(other):
            return ~self
        if is_false_cst(other):
            return self
        return cp.Xor([self, other])

    def __rxor__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__xor__(self)
        # some simple constant removal
        if is_true_cst(other):
            return ~self
        if is_false_cst(other):
            return self
        return cp.Xor([other, self])

    # Mathematical Operators, including 'r'everse if it exists
    # Addition
    def __add__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__radd__(self)
        if is_num(other) and other == 0:
            return self
        return Operator("sum", [self, other])

    def __radd__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__add__(self)
        if is_num(other) and other == 0:
            return self
        return Operator("sum", [other, self])

    # subtraction
    def __sub__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__rsub__(self)
        if isinstance(other, np.bool_):
            other = int(other)  # unary - on np.bool_ is not allowed by numpy
        # if is_num(other) and other == 0:
        #     return self
        # return Operator("sub", [self, other])
        return self.__add__(-other)

    def __rsub__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__sub__(self)
        # if is_num(other) and other == 0:
        #     return -self
        # return Operator("sub", [other, self])
        return (-self).__radd__(other)
    
    # multiplication: use GlobalFunction Multiplication so it can be decomposed (e.g. to linear)
    def __mul__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__rmul__(self)
        if is_num(other) and other == 1:
            return self
        return cp.Multiplication(self, other)

    def __rmul__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__mul__(self)
        if is_num(other) and other == 1:
            return self
        return cp.Multiplication(other, self)

    # matrix multiplication TODO?
    #object.__matmul__(self, other)

    # other mathematical ones
    def __truediv__(self, other):
        warnings.warn("We only support floordivision, use // instead of /", SyntaxWarning)
        return self.__floordiv__(other)

    def __rtruediv__(self, other):
        warnings.warn("We only support floordivision, use // instead of /", SyntaxWarning)
        return self.__rfloordiv__(other)

    def __floordiv__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__rfloordiv__(self)
        if is_num(other) and other == 1:
            return self
        return cp.Division(self, other)

    def __rfloordiv__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__floordiv__(self)
        return cp.Division(other, self)

    def __mod__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__rmod__(self)
        return cp.Modulo(self, other)

    def __rmod__(self, other):
        if isinstance(other, np.ndarray):
            if not isinstance(other, cp.expressions.variables.NDVarArray):
                other = cp.cpm_array(other)
            return other.__mod__(self)
        return cp.Modulo(other, self)

    def __pow__(self, other: Any, modulo: Optional[int] = None):
        if modulo is not None:
            raise TypeError("Power operator: modulo not supported")
        if not isinstance(other, (int, np.integer)):
            raise TypeError(f"Power operator requires a constant integer exponent, not: {other}")
        if other == 1:
            return self
        return cp.Power(self, other)

    def __rpow__(self, other: Any):
        raise TypeError(f"Power operator requires a constant integer exponent, not a CPMpy expression: {self}")

    # Not implemented: (yet?)
    #object.__divmod__(self, other)

    # unary mathematical operators
    def __neg__(self):
        if self.name == 'wsum':
            # negate the constant weights
            return Operator(self.name, ([-a for a in self.args[0]], self.args[1]))
        return Operator("-", (self,))

    def __pos__(self):
        return self

    def __abs__(self):
        return cp.Abs(self)

    def __invert__(self):
        if not (self.is_bool()):
            raise TypeError("Not operator is only allowed on boolean expressions: {0}".format(self))
        return Operator("not", (self,))

    def __bool__(self) -> bool:
        raise ValueError(f"__bool__ should not be called on a CPMPy expression {self} as it will always return True\n"
                         "Do not use an expression as argument in an `if` statement and use cpmpy.any, cpmpy.max instead of python builtins\n"
                         "If you think this is an error, please report on github")


class BoolVal(Expression):
    """
        Wrapper for python or numpy BoolVals
    """

    def __init__(self, arg: bool|np.bool_) -> None:
        arg = bool(arg)
        super(BoolVal, self).__init__("boolval", (arg,))

    def value(self) -> bool:
        return self.args[0]

    def __invert__(self) -> Expression:
        return BoolVal(not self.args[0])

    def __bool__(self) -> bool:
        """Called to implement truth value testing and the built-in operation bool(), return stored value"""
        return self.args[0]

    def __int__(self) -> int:
        """Called to implement conversion to numerical"""
        return int(self.args[0])

    def get_bounds(self) -> tuple[int, int]:
        v = int(self.args[0])
        return (v,v)

    def __and__(self, other):
        if is_bool(other): # Boolean constant
            return BoolVal(self.args[0] and other)
        elif isinstance(other, Expression) and other.is_bool():
            if self.args[0]:
                return other
            else:
                return BoolVal(False)
        raise ValueError(f"{self}&{other} is not valid. Expected Boolean constant or Boolean Expression, but got {other} of type {type(other)}.")
        
    
    def __rand__(self, other):
        if is_bool(other): # Boolean constant
            return BoolVal(self.args[0] and other)
        elif isinstance(other, Expression) and other.is_bool():
            if self.args[0]:
                return other
            else:
                return BoolVal(False)
        raise ValueError(f"{self}&{other} is not valid. Expected Boolean constant or Boolean Expression, but got {other} of type {type(other)}.")

    
    def __or__(self, other):
        if is_bool(other): # Boolean constant
            return BoolVal(self.args[0] or other)
        elif isinstance(other, Expression) and other.is_bool():
            if not self.args[0]:
                return other
            else:
                return BoolVal(True)
        raise ValueError(f"{self}|{other} is not valid. Expected Boolean constant or Boolean Expression, but got {other} of type {type(other)}.")
        
        
    def __ror__(self, other):
        if is_bool(other): # Boolean constant
            return BoolVal(self.args[0] or other)
        elif isinstance(other, Expression) and other.is_bool():
            if not self.args[0]:
                return other
            else:
                return BoolVal(True)
        raise ValueError(f"{self}|{other} is not valid. Expected Boolean constant or Boolean Expression, but got {other} of type {type(other)}.")
        
    def __xor__(self, other):
        if is_bool(other): # Boolean constant
            return BoolVal(self.args[0] ^ other)
        elif isinstance(other, Expression) and other.is_bool():
            if self.args[0]:
                return ~other
            else:
                return other
        raise ValueError(f"{self}^^{other} is not valid. Expected Boolean constant or Boolean Expression, but got {other} of type {type(other)}.")
    
    
    def __rxor__(self, other):
        if is_bool(other): # Boolean constant
            return BoolVal(self.args[0] ^ other)
        elif isinstance(other, Expression) and other.is_bool():
            if self.args[0]:
                return ~other
            else:
                return other
        raise ValueError(f"{self}^^{other} is not valid. Expected Boolean constant or Boolean Expression, but got {other} of type {type(other)}.")
    

    def has_subexpr(self) -> bool:
        """ Does it contain nested Expressions (anything other than a _NumVarImpl or a constant)?
            Is of importance when deciding whether certain transformations are needed
            along particular paths of the expression tree.
        """
        return False # BoolVal is a wrapper for a python or numpy constant boolean.

    def implies(self, other: BoolExprLike, simplify: bool = False) -> Expression:
        """Implication constraint: ``BoolVal -> other``.

        Args:
            other (BoolExprLike): the right-hand-side of the implication
            simplify (bool): simplify the implication, even if it means `other` disappears from user-view

        Simplification rule:
            - BoolVal(False) -> other :: BoolVal(True)
        
        Note: `BoolVal(True).implies(other)` will always return `other`

        Returns:
            Expression: the implication constraint or a BoolVal or other
        """
        if self.args[0]:  # True -> other
            if not isinstance(other, Expression):
                assert isinstance(other, bool) or isinstance(other, np.bool_), f"implies: other must be a boolean, got {other}"
                return BoolVal(other)
            return other
        else:  # False -> other
            if simplify:
                return BoolVal(True)
            else:
                return Operator('->', (self, other))

class Comparison(Expression):
    """Represents a comparison between two sub-expressions
    """
    allowed: Final = frozenset({'==', '!=', '<=', '<', '>=', '>'})

    def __init__(self, name: str, left: ExprLike, right: ExprLike) -> None:
        """
        Arguments:
            name (str): Comparison operator (one of :attr:`Comparison.allowed`)
            left (ExprLike): Left-hand side (expression or constant)
            right (ExprLike): Right-hand side (expression or constant)
        
        We expect at least one of the two to be an :class:`Expression`.
        """
        assert (name in Comparison.allowed), f"Symbol {name} not allowed"
        super().__init__(name, (left, right))

    def _format(self, canonical: bool) -> str:
        lhs, rhs = self.args
        left, right = format_arg(lhs, canonical), format_arg(rhs, canonical)
        if isinstance(lhs, Expression) and isinstance(rhs, Expression):
            return f"({left}) {self.name} ({right})"
        # one side is a constant: prettier printing without braces
        return f"{left} {self.name} {right}"
    
    def __bool__(self) -> bool:
        # will be called when comparing elements in a container, but always with `==`
        if self.name == "==":
            return repr(self.args[0]) == repr(self.args[1])
        return super().__bool__() # default to exception

    # return the value of the expression
    # optional, default: None
    def value(self) -> Optional[bool]:
        arg_vals = argvals(self.args)

        if any(a is None for a in arg_vals): return None
        if   self.name == "==": return arg_vals[0] == arg_vals[1]
        elif self.name == "!=": return arg_vals[0] != arg_vals[1]
        elif self.name == "<":  return arg_vals[0] < arg_vals[1]
        elif self.name == "<=": return arg_vals[0] <= arg_vals[1]
        elif self.name == ">":  return arg_vals[0] > arg_vals[1]
        elif self.name == ">=": return arg_vals[0] >= arg_vals[1]
        return None # default


class Operator(Expression):
    """
    All kinds of mathematical and logical operators on expressions

    Convention for 2-ary operators: if one of the two is a constant,
    it is stored first (as expr[0]), this eases weighted sum detection
    """
    allowed: Final[dict[str, tuple[int, bool]]] = {
        #name: (arity, is_bool)       arity 0 = n-ary, min 2
        'and': (0, True),
        'or':  (0, True),
        '->':  (2, True),
        'not': (1, True),
        'sum': (0, False),
        'wsum': (2, False),
        'sub': (2, False), # x - y
        '-':   (1, False), # -x
    }
    printmap: Final[dict[str, str]] = {'sum': '+', 'sub': '-'}

    def __init__(self, name: str, arg_list: Sequence[ExprLike | ListLike[ExprLike]]) -> None:
        """
        Arguments:
            name (str): Operator name (one of :attr:`Operator.allowed`)
            arg_list (Sequence[ExprLike | ListLike[ExprLike]]): List of expressions/constants, 
                        or list of size 2 with list of weights and list of expressions for wsum.
        """
        # sanity checks
        assert (name in Operator.allowed), "Operator {} not allowed".format(name)
        assert is_any_list(arg_list), f"Operator: arg_list must be a list of expressions or constants, got {arg_list}"
        arity, is_bool_op = Operator.allowed[name]
        if is_bool_op:
            #only boolean arguments allowed
            for arg in arg_list:
                if not is_boolexpr(arg):
                    raise TypeError("{}-operator only accepts boolean arguments, not {}".format(name,arg))
        if arity == 0:
            arg_list = flatlist(arg_list)
            assert (len(arg_list) >= 1), "Operator: n-ary operators require at least one argument"
        else:
            assert (len(arg_list) == arity), "Operator: {}, number of arguments must be {}".format(name, arity)

        # automatic weighted sum (wsum) creation:
        # if all args are an expression (not a constant)
        #    and one of the args is a wsum,
        #                    or a product of a constant and an expression,
        # then create a wsum of weights,expressions over all
        if name == 'sum' and \
                all(not is_num(a) for a in arg_list) and \
                any(_wsum_should(a) for a in arg_list):
            we = [_wsum_make(a) for a in arg_list]
            w: list[ExprLike] = [wi for w, _ in we for wi in w]
            e: list[ExprLike] = [ei for _, e in we for ei in e]
            name = 'wsum'
            arg_list = (w, e)

        # we have the requirement that weighted sums are [weights, expressions]
        if name == 'wsum':
            assert isinstance(arg_list[0], (list, tuple, np.ndarray)), "wsum: arg0 has to be a list-like"
            assert all(is_num(a) for a in arg_list[0]), "wsum: arg0 has to be all constants but is: "+str(arg_list[0])
            weights: list[ExprLike] = []
            for a in arg_list[0]:
                if isinstance(a, (bool, int, np.integer, np.bool_, BoolVal)):
                    weights.append(int(a)) # bool or int, simplifies things later on
                else:
                    weights.append(a) # can be float
            arg_list = (weights, arg_list[1])

        # small cleanup: nested n-ary operators are merged into the toplevel
        # (this is actually against our design principle of creating
        #  expressions the way the user wrote them)
        if arity == 0:
            arg_list = list(arg_list)  # make sure its a writable list
            i = 0 # length can change
            while i < len(arg_list):
                a = arg_list[i]
                if isinstance(a, Operator) and a.name == name:
                    # merge args in at this position
                    l = len(a.args)
                    arg_list[i:i+1] = a.args
                    i += l
                else:
                    i += 1

        super().__init__(name, tuple(arg_list))

    def is_bool(self) -> bool:
        """ is it a Boolean (return type) Operator?
        """
        return Operator.allowed[self.name][1]

    def _format(self, canonical: bool) -> str:
        # special cases
        if self.name == '-': # unary -
            return "-({})".format(format_arg(self.args[0], canonical))

        # weighted sum
        if self.name == 'wsum':
            # we know the first arg is a list of Python constants (see constructor)
            weight_str = repr(self.args[0]) if canonical else str(self.args[0])
            expr_str = format_arg(self.args[1], canonical)
            return "sum({} * {})".format(weight_str, expr_str)

        if len(self.args) == 1:
            return "{}({})".format(self.name, format_arg(self.args[0], canonical))  # tuple of size 1 omitted in print
        elif len(self.args) == 2:  # infix printing of two arguments
            printname = Operator.printmap.get(self.name, self.name) # default to self.name if not in printmap
            arg0, arg1 = self.args
            str_arg0 = f"({format_arg(arg0, canonical)})" if isinstance(arg0, Expression) else format_arg(arg0, canonical)
            str_arg1 = f"({format_arg(arg1, canonical)})" if isinstance(arg1, Expression) else format_arg(arg1, canonical)
            return f"{str_arg0} {printname} {str_arg1}"
        else:  # n-ary; format the args as a comma-separated list
            return super()._format(canonical)

    def value(self) -> Optional[int]:
        """
        Returns the value of the expression (or None if not everything has a value).
        """
        if self.name == "wsum":
            # wsum: arg0 is list of constants, no .value() use as is
            arg_vals = [self.args[0], argvals(self.args[1])]
        else:
            arg_vals = argvals(self.args)


        if any(a is None for a in arg_vals): return None
        # non-boolean
        elif self.name == "sum": return sum(arg_vals)
        elif self.name == "wsum":
            val = np.dot(arg_vals[0], arg_vals[1]).item()
            if round(val) == val: # it is an integer
                return int(val)
            return val # can be a float
        elif self.name == "sub": return arg_vals[0] - arg_vals[1]
        elif self.name == "-":   return -arg_vals[0]

        # boolean
        elif self.name == "and": return all(arg_vals)
        elif self.name == "or" : return any(arg_vals)
        elif self.name == "->": return (not arg_vals[0]) or arg_vals[1]
        elif self.name == "not": return not arg_vals[0]

        return None # default

    def get_bounds(self) -> tuple[int, int]:
        """
        Returns an estimate of lower and upper bound of the expression.
        These bounds are safe: all possible values for the expression agree with the bounds.
        These bounds are not tight: it may be possible that the bound itself is not a possible value for the expression.
        """
        if self.is_bool():
            return 0, 1 #boolean
        elif self.name == 'sum':
            lbs, ubs = get_bounds(self.args)
            lowerbound, upperbound = sum(lbs), sum(ubs)
        elif self.name == 'wsum':
            weights, vars = self.args
            lowerbound, upperbound = 0,0
            #this may seem like too many lines, but avoiding np.sum avoids overflowing things at int32 bounds
            for w, (lb, ub) in zip(weights, [get_bounds(arg) for arg in vars]):
                x,y = int(w) * lb, int(w) * ub
                if x <= y: # x is the lb of this arg
                    lowerbound += x
                    upperbound += y
                else:
                    lowerbound += y
                    upperbound += x

        elif self.name == 'sub':
            lb1, ub1 = get_bounds(self.args[0])
            lb2, ub2 = get_bounds(self.args[1])
            lowerbound, upperbound = lb1-ub2, ub1-lb2

        elif self.name == '-':
            lb1, ub1 = get_bounds(self.args[0])
            lowerbound, upperbound = -ub1, -lb1

        if lowerbound is None:
            raise ValueError(f"Bound requested for unknown expression {self}, please report bug on github")
        if lowerbound > upperbound:
            #overflow happened
            raise OverflowError(f'Overflow when calculating bounds, your expression exceeds integer bounds: {self}')
        return lowerbound, upperbound


def _wsum_should(arg) -> bool:
    """ Internal helper: should the arg be in a wsum instead of sum

    True if the arg is already a wsum,
    or if it is a Multiplication with is_lhs_num
    (negation '-' does not mean it SHOULD be a wsum, because then
     all subtractions are transformed into less readable wsums)
    """
    name = getattr(arg, 'name', None)
    return name == 'wsum' or (name == 'mul' and arg.is_lhs_num)

def _wsum_make(arg) -> tuple[list[int], list[ExprLike]]:
    """ Internal helper: prep the arg for wsum

    returns ([weights], [expressions]) where 'weights' are constants.
    Handles Operator (wsum, sum, -) and Multiplication (name 'mul', constant lhs when is_lhs_num).
    """
    name = getattr(arg, 'name', None)
    if name == 'wsum':
        return arg.args
    elif name == 'sum':
        return [1]*len(arg.args), arg.args
    elif name == 'mul':
        if arg.is_lhs_num:
            return [arg.args[0]], [arg.args[1]]
    elif name == '-':
        return [-1], [arg.args[0]]
    # default
    return [1], [arg]


@dataclass(slots=True)
class Description:
    """Human-readable print metadata for an :class:`~cpmpy.expressions.core.Expression`; set via :meth:`~cpmpy.expressions.core.Expression.set_description`."""
    text: str
    override_print: bool = True
    full_print: bool = False


# implemented here instead of in utils.py to avoid circular import, 
#   and to avoid looking up `Expression` on every call (small efficiency gain)
def format_arg(arg: Any, canonical: bool) -> str:
    """
    Format any argument of an expression to a string.

    Arguments:
        arg (Any): the argument to format: an Expression, a constant, or a (nested) list/tuple/numpy array of those
        canonical (bool): whether to use the canonical representation (``repr``) or the human-readable one (``str``)

    Returns:
        str: the string representation of the argument
    """
    if isinstance(arg, Expression):
        return repr(arg) if canonical else str(arg)
    if isinstance(arg, np.ndarray):
        arg = arg.tolist() # (nested) Python lists with Python int/bools
    if isinstance(arg, (list, tuple)):
        return "[" + ", ".join([format_arg(a, canonical) for a in arg]) + "]"
    if isinstance(arg, np.generic):
        arg = arg.item()
    return repr(arg) if canonical else str(arg)
