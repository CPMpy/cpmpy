#!/usr/bin/env python
#-*- coding:utf-8 -*-
##
## variables.py
##
"""
    Integer and Boolean decision variables (as n-dimensional numpy objects)

    =================
    List of functions
    =================
    .. autosummary::
        :nosignatures:

        boolvar
        intvar
        cpm_array

    ==================
    Module description
    ==================

    A decision variable is a variable whose value will be determined by the solver.

    Boolean and Integer decision variables are the key elements of a CP model.

    All variables in CPMpy are n-dimensional array objects and have defined dimensions. 
    Following the numpy library, the dimension sizes of an n-dimenionsal array is called its ``shape``. 
    In CPMpy all variables are considered an array with a given shape. For 'single' variables the shape 
    is '1'. For an array of length `n` the shape is 'n'. An `n*m` matrix has shape (n,m), and tensors 
    with more than 2 dimensions are all supported too. For the implementation of this, 
    CPMpy builts on numpy's n-dimensional `ndarray <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html>`_ 
    and inherits many of its benefits (vectorized operators and advanced indexing).

    This module contains the cornerstone ``boolvar()`` and ``intvar()`` functions, which create (numpy arrays of) 
    variables. There is also a helper function ``cpm_array()`` for wrapping standard numpy arrays so they can be 
    indexed by a variable. Apart from these 3 functions, none of the classes in this module should be directly 
    instantiated; they are created by these 3 helper functions.


    ===============
    List of classes
    ===============
    .. autosummary::
        :nosignatures:

        NullShapeError
        _NumVarImpl
        _IntVarImpl
        _BoolVarImpl
        NegBoolView
        NDVarArray

    ==============
    Module details
    ==============
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
import operator
import threading
import warnings # for deprecation warning
from functools import reduce
from typing import Any, Literal, Optional, overload

import numpy as np
import cpmpy as cp  # to avoid circular import
from .core import Expression, ExprLike, BoolExprLike, ListLike, BoolVal
from .utils import is_num, is_int, is_bool, is_boolexpr, get_bounds, argval

# NumPy ufunc -> Python operator (single source of truth for NDVarArray.__array_ufunc__)
_ND_UFUNCS: dict[np.ufunc, Callable[..., Any]] = {
    np.add: operator.add,
    np.subtract: operator.sub,
    np.multiply: operator.mul,
    np.floor_divide: operator.floordiv,
    np.true_divide: operator.truediv,
    np.mod: operator.mod,
    np.remainder: operator.mod,
    np.power: operator.pow,
    np.equal: operator.eq,
    np.not_equal: operator.ne,
    np.less: operator.lt,
    np.less_equal: operator.le,
    np.greater: operator.gt,
    np.greater_equal: operator.ge,
    np.bitwise_and: operator.and_,
    np.bitwise_or: operator.or_,
    np.bitwise_xor: operator.xor,
    np.logical_and: operator.and_,
    np.logical_or: operator.or_,
    np.logical_xor: operator.xor,
    np.logical_not: operator.invert,
    np.negative: operator.neg,
    np.absolute: operator.abs,
    np.invert: operator.invert,
}

_BV_PREFIX = "BV"
_IV_PREFIX = "IV"
_VAR_ERR  = f"Variable names starting with {_IV_PREFIX} or {_BV_PREFIX} are reserved for internal use only, chose a different name"
_VAR_NAME_CHECK_STATE = threading.local()
_VAR_NAME_CHECK_STATE.strict = True # default to strict mode


@overload
def boolvar(shape: Literal[1] = 1,  # special case: a shape of =1 returns a single variable
            name: Optional[str] = None) -> _BoolVarImpl: ...  # implementation below
@overload
def boolvar(shape: int|np.integer|tuple[int|np.integer, ...] = 1,
            name: Optional[str|ListLike[str]] = None) -> NDVarArray: ...  # implementation below

def boolvar(shape: int|np.integer|tuple[int|np.integer, ...] = 1,
            name: Optional[str|ListLike[str]] = None) -> _BoolVarImpl|NDVarArray:  # the joint implementation
    """
    Create Boolean decision variables that take either the value `True` or `False`.

    Arguments:
        shape (int or tuple of int, optional) : The shape of the n-dimensional array of variables. Default is 1.
    
        name (str, list of str, tuple of str, or None, optional) : 
            Name(s) to assign to the variables. Default is None.

            - If `name` is None, a name of the form ``BV<unique number>`` will be assigned to the variables.
            - If `name` is a string, it will be used as the suffix of the variable names.
            - If `name` is a list/tuple/array of strings, it must match the shape of the variables,
                             and they will be assigned to the variable names accordingly.

    Notes:

        - If `shape` is not 1, each element of the array will have its specific location appended to its name.
        - Examples:
            - ``boolvar(shape=3, name="x")`` will create the variables ``[x[0], x[1], x[2]]``.
            - ``boolvar(shape=3, name=list("xyz"))`` will create the variables ``[x, y, z]``.

    Examples:

        Creating a single Boolean variable:
        
        .. code-block:: python

            x = boolvar()              # auto name BV<n> (unique counter)
            x = boolvar(name="x")      # user-chosen name
        
        Creating a vector of Boolean variables:
        
        .. code-block:: python

            x = boolvar(shape=3, name="x")

            # Assigning them to individual variables:
            e, x, a, m, p, l = boolvar(shape=6, name=list("exampl"))

        Creating a matrix or higher-order tensor of Boolean variables:
        
        .. code-block:: python

            matrix = boolvar(shape=(9, 9), name="matrix")
            matrix2 = boolvar(shape=(2, 2), name=[['a', 'b'], ['c', 'd']])
            tensor = boolvar(shape=(3, 8, 7), name="tensor")
    """
    if shape is None or shape == 0:
        raise NullShapeError(shape)
    if shape == 1:
        # special case: a shape of =1 returns a single variable
        if name is not None:
            assert isinstance(name, str), f"name must be a string, got {name}"
            if _is_invalid_name(name):
                raise ValueError(_VAR_ERR)
        return _BoolVarImpl(name=name)

    # collect the `names` of each individual decision variable
    names = _gen_var_names(name, shape)

    # create np.array 'data' representation of the decision variables
    data = np.array([_BoolVarImpl(name=n) for n in names]).reshape(shape)
    r = data.view(NDVarArray)
    r._has_subexpr = False  # set after view; __array_finalize__ left it None
    return r


@overload
def intvar(lb: int, ub: int, shape: Literal[1] = 1,  # special case: a shape of =1 returns a single variable
           name: Optional[str] = None) -> _IntVarImpl: ...  # implementation below
@overload
def intvar(lb: int, ub: int, shape: int|np.integer|tuple[int|np.integer, ...] = 1,
           name: Optional[str|ListLike[str]] = None) -> NDVarArray: ...  # implementation below

def intvar(lb: int, ub: int, shape: int|np.integer|tuple[int|np.integer, ...] = 1,
           name: Optional[str|ListLike[str]] = None) -> _IntVarImpl|NDVarArray:  # the joint implementation
    """
    Integer decision variables are constructed by specifying the lowest (lb) value
    the decision variable can take, as well as the highest value (ub).

    Arguments:
        lb (int) : Lower bound on the values the variable can take.
        ub (int) : Upper bound on the values the variable can take.
        shape (int or tuple of int, optional) :
            The shape of the n-dimensional array of variables. Default is 1.
        name (str, list of str, tuple of str, or None, optional) :
            Name(s) to assign to the variables. Default is None.

            - If `name` is None, a name of the form ``IV<unique number>`` will be assigned to the variables.
            - If `name` is a string, it will be used as the suffix of the variable names.
            - If `name` is a list/tuple/array of strings, they will be assigned to the variable names accordingly.

    Notes:

        The range of values between ``lb..ub`` is called the `domain` of the integer variable.
        All variables in an array start from the same domain.
        Specific values in the domain of individual variables can be forbidden with constraints.

        If `shape` is not 1, each element of the array will have its specific location appended to its name.

        - ``intvar(0, 2, shape=3, name="x")`` will create the variables ``[x[0], x[1], x[2]]``.

        If `shape` is not 1 and a list of names has been provided (with the same length as the array), each decision variable will receive its respective name.

        - ``intvar(0, 2, shape=3, name=list("xyz"))`` will create the variables ``[x, y, z]``.

    Examples:

        Creation of a single (unit-sized or scalar) integer variable with a given lower bound (**lb**) of 3 and upper bound (**ub**) of 8. Variable `x` can thus take values 3, 4, 5, 6, 7, 8 (upper bound included!).

        .. code-block:: python

            # creation of a unit integer variable with lowerbound of 3 and upperbound of 8 
            x = intvar(3, 8, name="x")

        Creation of a vector of integer variables with all having the same given lower bound and upper bound:

        .. code-block:: python

            # creation of a vector Boolean of 5 variables with lowerbound of 3 and upperbound of 8 
            x = intvar(3, 8, shape=5, name="x")

            # Python's unpacking can assign multiple intermediate variables at once
            e, x, a, m, p, l = intvar(3, 8, shape=6, name=list("exampl"))

        Creation of a 4D-array/tensor (of dimensions 100 x 100 x 100 x 100) of integer variables.
        
        .. code-block:: python

            arrx s= intvar(3, 8, shape=(100, 100, 100, 100), name="arrx")

    """
    if shape is None or shape == 0:
        raise NullShapeError(shape)
    if shape == 1:
        # special case: a shape of =1 returns a single variable
        if name is not None:
            assert isinstance(name, str), f"name must be a string, got {name}"
            if _is_invalid_name(name):
                raise ValueError(_VAR_ERR)
        return _IntVarImpl(lb, ub, name=name)

    # collect the `names` of each individual decision variable
    names = _gen_var_names(name, shape)

    # create np.array 'data' representation of the decision variables
    data = np.array([_IntVarImpl(lb, ub, name=n) for n in names]).reshape(shape) # repeat new instances
    r = data.view(NDVarArray)
    r._has_subexpr = False  # set after view; __array_finalize__ left it None
    return r


def cpm_array(arr: ListLike[ExprLike|Any]) -> NDVarArray:
    """
    N-dimensional wrapper, to wrap standard numpy arrays or lists.

    In CP modeling languages, indexing an array by an integer variable is common, e.g. `[1,2,3,4][var1] == var2`.
    This is called an `element` constraint. Python does not allow expressing it on standard arrays,
    but CPMpy-numpy arrays do allow it, so you first have to wrap the array.

    Note that `arr` will be transformed to vector and indexed as such, 2-dimensional indexing is not supported (yet?).

    .. code-block:: python

        # Transforming a given numpy-array **m** into a cparray

        iv1, iv2 = intvar(0, 9, shape=2)

        data = [1, 2, 3, 4]
        data = cpm_array(data)

        Model([ data[iv1] == iv2 ])

    As an alternative, you can also write the :class:`~cpmpy.expressions.globalfunctions.Element` constraint directly on `data`: 
    
    .. code-block:: python

        Element(data, iv1) == iv2
    """
    if not isinstance(arr, np.ndarray):
        arr = np.array(arr)
    elif not arr.flags['FORC']:   # Ensure the array is contiguous
        arr = np.ascontiguousarray(arr)

    return arr.view(NDVarArray)


class NullShapeError(Exception):
    """
    Error returned when providing an empty or size 0 shape for numpy arrays of variables
    """
    def __init__(self, shape: Optional[int|np.integer|tuple[int|np.integer, ...]], 
                 message: str = "Shape should be non-zero"
                ):
        self.shape = shape
        self.message = message
        super().__init__(self.message)

    def __str__(self) -> str:
        return f'{self.shape}: {self.message}'


class _NumVarImpl(Expression):
    """
    Abstract base class for numerical variables in CPMpy.

    This class implements the common functionality for numerical variables,
    including bounds checking and value management. It should not be instantiated
    directly, but rather through the helper functions :func:`~cpmpy.expressions.variables.intvar` and :func:`~cpmpy.expressions.variables.boolvar`.
    """
    def __init__(self, lb: int, ub: int, name: str):
        assert (is_num(lb) and is_num(ub))
        assert (lb <= ub)
        self.lb = lb
        self.ub = ub
        self.name = name
        self._value: Optional[int] = None

    def has_subexpr(self) -> bool:
        """Does it contains nested Expressions?
           Is of importance when deciding whether transformation/decomposition is needed.
        """
        return False

    def is_bool(self) -> bool:
        """ is it a Boolean (return type) Operator?
        """
        return False

    def value(self) -> Optional[int]:
        """ the value obtained in the last solve call
            (or 'None')
        """
        return self._value

    def get_bounds(self) -> tuple[int, int]:
        """ the lower and upper bounds"""
        return self.lb, self.ub

    def clear(self) -> None:
        """ clear the value obtained from the last solve call
        """
        self._value = None

    def __repr__(self) -> str:
        return self.name

    # for sets/dicts. Because names are unique, so is the str repr
    def __hash__(self) -> int:
        return hash(self.name)


class _IntVarImpl(_NumVarImpl):
    """
    Implementation class for integer variables in CPMpy.

    This class represents integer decision variables with a given domain [lb, ub] (inclusive).
    It should not be instantiated directly, but rather through the :func:`~cpmpy.expressions.variables.intvar` helper function.
    """
    counter = 0

    def __init__(self, lb: int, ub: int, name: Optional[str] = None):
        assert is_int(lb), "IntVar lowerbound must be integer {} {}".format(type(lb), lb)
        assert is_int(ub), "IntVar upperbound must be integer {} {}".format(type(ub), ub)

        if name is None:
            name = f"{_IV_PREFIX}{_IntVarImpl.counter}"
            _IntVarImpl.counter = _IntVarImpl.counter + 1 # static counter

        super().__init__(int(lb), int(ub), name=name) # explicit cast: can be numpy

    # special casing for intvars (and boolvars)
    def __abs__(self) -> Expression:
        if self.lb >= 0:
            # no-op
            return self
        return super().__abs__()


class _BoolVarImpl(_IntVarImpl):
    """
    Implementation class for Boolean variables in CPMpy.

    This class represents Boolean decision variables that can take values True/False.
    It should not be instantiated directly, but rather through the :func:`~cpmpy.expressions.variables.boolvar` helper function.
    """
    counter = 0

    def __init__(self, lb:int=0, ub:int=1, name:Optional[str]=None):
        assert(lb == 0 or lb == 1)
        assert(ub == 0 or ub == 1)

        if name is None:
            name = f"{_BV_PREFIX}{_BoolVarImpl.counter}"
            _BoolVarImpl.counter = _BoolVarImpl.counter + 1 # static counter
        _IntVarImpl.__init__(self, lb, ub, name=name)

    def is_bool(self) -> bool:
        """ is it a Boolean (return type) Operator?
        """
        return True

    def __invert__(self) -> Expression:
        return NegBoolView(self)

    def __abs__(self) -> Expression:
        return self

    # when redefining __eq__, must redefine custom__hash__
    # https://stackoverflow.com/questions/53518981/inheritance-hash-sets-to-none-in-a-subclass
    def __hash__(self) -> int:
        return hash(self.name)


class NegBoolView(_BoolVarImpl):
    """
        Represents not(`var`), not an actual variable implementation!

        It stores a link to `var`'s _BoolVarImpl

        Do not create this object directly, use the `~` operator instead: `~bv`
    """
    def __init__(self, bv: _BoolVarImpl):
        #assert(isinstance(bv, _BoolVarImpl))
        self._bv = bv
        # as it is always created using the ~ operator (only available for _BoolVarImpl)
        # it already comply with the asserts of the __init__ of _BoolVarImpl and can use 
        # __init__ from _IntVarImpl
        _IntVarImpl.__init__(self, 1-bv.ub, 1-bv.lb, name=str(self))

    def value(self) -> Optional[bool]:
        """ the negation of the value obtained in the last solve call by the viewed variable
            (or 'None')
        """
        v = self._bv.value()
        if v is None:
            return None
        return not v

    def clear(self) -> None:
        """ clear, for the viewed variable, the value obtained from the last solve call
        """
        self._bv.clear()

    def __repr__(self) -> str:
        return "~{}".format(self._bv.name)

    def __invert__(self) -> Expression:
        return self._bv


class NDVarArray(np.ndarray):
    """
    N-dimensional numpy array of ExprLike's (the name of this class is historically misleading...).

    Do not create this object directly, use one of the functions in this module

    ``_has_subexpr`` caches :meth:`has_subexpr` (``None`` = not computed yet; ``True`` / ``False`` = cached).

    Operator overloading follows NumPy's ndarray-subclass rule: all logic lives in
    :meth:`__array_ufunc__` (not in ``__add__`` / ``__eq__`` / ...). Python operators
    and ``np.add`` / ``np.equal`` / ... therefore share one path.
    """
    _has_subexpr: Optional[bool] = None  # will be overwritten in instance, here for type hinting

    def __array_finalize__(self, obj: Optional[np.ndarray]) -> None:
        # views / copies / ufunc outputs: __init__ is not called
        self._has_subexpr = None

    def has_subexpr(self) -> bool:
        """True if :meth:`flat` has an :class:`Expression` that is not a variable (:class:`_NumVarImpl`) or :class:`~cpmpy.expressions.core.BoolVal`."""
        if self._has_subexpr is not None:
            return self._has_subexpr

        for e in self.flat:
            if isinstance(e, Expression) and not isinstance(e, (_NumVarImpl, BoolVal)):
                self._has_subexpr = True
                return True
        self._has_subexpr = False
        return False

    def value(self) -> np.ndarray:
        """ the values, for each of the stored variables, obtained in the last solve call
            (or 'None')
        """
        return np.reshape([argval(x) for x in self], self.shape)

    def clear(self) -> None:
        """ clear, for each of the stored variables, the value obtained from the last solve call
        """
        for e in self.flat:
            if isinstance(e, _NumVarImpl):
                e.clear()
            elif isinstance(e, NDVarArray):
                e.clear()
            else:
                raise ValueError(f"NDVarArray.clear is only supported if it contains variables or nested NDVarArrays, cannot clear value of {type(e)}")

    def __getitem__(self, index):  # TODO: any typing would have to be compatible with supertype "numpy.ndarray"
        # array access, check if variables are used in the indexing

        # index is single expression: direct element
        if isinstance(index, Expression):
            if self.ndim == 1:
                return cp.Element(self, index)
            index = (index,)  # e.g. arr[a] on a 2D array, same as arr[a, :]

        # multi-dimensional index
        if isinstance(index, tuple) and any(isinstance(el, Expression) for el in index):

            # ellipsis support
            # x[a, ...], x[..., a], x[a, ..., b]
            ellipsis_pos = [i for i, idx in enumerate(index) if idx is Ellipsis]
            if len(ellipsis_pos) > 1:
                raise IndexError("an index can only have a single ellipsis ('...')")
            # `...` and new axes (`None`) do not index a dimension of the array
            n_indexed = sum(1 for idx in index if idx is not Ellipsis and idx is not None)
            if n_indexed > self.ndim:
                raise IndexError(f"too many indices for array: array is {self.ndim}-dimensional, but {n_indexed} were indexed")
            if ellipsis_pos:  # expand `...` into as many full slices as needed
                pos = ellipsis_pos[0]
                index = index[:pos] + (slice(None),) * (self.ndim - n_indexed) + index[pos + 1:]
                
            # eliminate constant indices to reduce dimensionality
            selector = []
            new_indices = []
            var_axes = []  # position of the axes indexed by an expression, in the reduced array
            n_kept = 0
            for idx in index:
                if isinstance(idx, Expression):
                    selector.append(slice(None))  # keep this axis (equivalent to `:` when used as index), to pass to element constraint
                    new_indices.append(idx)
                    var_axes.append(n_kept)
                    n_kept += 1
                elif isinstance(idx, slice):
                    selector.append(idx)  # constant slice, axis is kept in the result
                    n_kept += 1
                elif idx is None:
                    selector.append(None)  # numpy new axis of length 1, kept in the result
                    n_kept += 1
                elif is_bool(idx):
                    raise TypeError(f"Boolean constant {idx} cannot be combined with decision variable indices: "
                                    f"numpy treats boolean indices as masks. Use an integer index instead.")
                elif is_int(idx):
                    selector.append(idx)  # constant index, axis is removed
                else:
                    raise NotImplementedError(f"CPMpy does not support combining decision variable indices with index {idx}. If you really need this, please report on github.")
            arr = self[tuple(selector)]

            # move the axes indexed by an expression to the front, remaining (sliced) axes form the shape of the result
            k = len(new_indices)
            arr = np.moveaxis(arr, var_axes, list(range(k)))
            out_shape = arr.shape[k:]

            def make_element(sub):
                if k == 1:
                    return cp.Element(sub, new_indices[0])
                return cp.NDElement(sub, new_indices)

            if len(out_shape) == 0:
                return make_element(arr)
            # one element constraint per position in the sliced axes, e.g. arr[:, a] -> [arr[0, a], arr[1, a], ...]
            return cpm_array([make_element(arr[(slice(None),) * k + pos]) for pos in np.ndindex(*out_shape)]).reshape(out_shape)

        # vectorized indexing: arr[idx_array] -> [arr[idx0], arr[idx1], ...] (shape of index)
        if isinstance(index, (list, np.ndarray)):
            index_arr = np.asarray(index)
            if any(isinstance(i, Expression) for i in index_arr.flat):
                if self.ndim != 1:
                    raise NotImplementedError("CPMpy does not support vectorized indexing into multi-dimensional arrays. If you really need this, please report on github.")
                if any(isinstance(i, Expression) and i.is_bool() for i in index_arr.flat):
                    raise TypeError("Boolean decision variables cannot be used as a mask (result length would depend on their values). Use integer decision variables as indices instead.")
                return cpm_array([self[i] for i in index_arr.flat]).reshape(index_arr.shape)

        return super().__getitem__(index)

    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """
        NumPy ufunc entry point for symbolic element-wise ops.

        Supported ``__call__`` ufuncs map to :mod:`operator` and build Expression trees
        via :meth:`_elementwise`. Unsupported ufuncs raise :class:`TypeError` (never
        fall through to object-dtype ufuncs that boolify comparisons).
        """
        out = kwargs.pop("out", None)
        if out is not None:
            raise NotImplementedError("out= is not supported for NDVarArray operators, if you need this, please report on github.")
        if kwargs:
            raise TypeError(
                f"NDVarArray does not support ufunc keyword arguments {sorted(kwargs)}; "
                "use Python operators or cp.*"
            )
        if method != "__call__":
            # .prod(axis=...) used to call multiply.reduce; we no longer rely on that
            raise TypeError(
                f"NDVarArray does not support np.{ufunc.__name__}.{method}; "
                "use Python operators or cp.*"
            )
        op = _ND_UFUNCS.get(ufunc)
        if op is None:
            raise TypeError(
                f"NDVarArray does not support np.{ufunc.__name__}; use Python operators or cp.*"
            )
        result = self._elementwise(op, *inputs)
        return result
        
    def sum(self, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
        """
            overwrite np.sum(NDVarArray) as people might use it
        """
        if out is not None or dtype is not None or keepdims or kwargs:
            raise NotImplementedError("out/dtype/keepdims and other kwargs not supported for NDVarArray operators")

        if axis is None:    # simple case where we want the sum over the whole array
            return cp.sum(self)

        return cpm_array(np.apply_along_axis(cp.sum, axis=axis, arr=self))


    def prod(self, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
        """
            overwrite np.prod(NDVarArray) as people might use it
        """
        if out is not None or dtype is not None or keepdims or kwargs:
            raise NotImplementedError("out/dtype/keepdims and other kwargs not supported for NDVarArray operators")

        if axis is None:  # simple case where we want the product over the whole array
            return reduce(lambda a, b: a * b, self.flatten())

        return cpm_array(np.apply_along_axis(
            lambda a: reduce(lambda x, y: x * y, a), axis=axis, arr=self
        ))

    def max(self, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
        """
            overwrite np.max(NDVarArray) as people might use it
        """
        if out is not None or dtype is not None or keepdims or kwargs:
            raise NotImplementedError("out/dtype/keepdims and other kwargs not supported for NDVarArray operators")

        if axis is None:    # simple case where we want the maximum over the whole array
            return cp.max(self)

        return cpm_array(np.apply_along_axis(cp.max, axis=axis, arr=self))

    def min(self, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
        """
            overwrite np.min(NDVarArray) as people might use it
        """
        if out is not None or dtype is not None or keepdims or kwargs:
            raise NotImplementedError("out/dtype/keepdims and other kwargs not supported for NDVarArray operators")

        if axis is None:    # simple case where we want the minimum over the whole array
            return cp.min(self)

        return cpm_array(np.apply_along_axis(cp.min, axis=axis, arr=self))

    def any(self, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
        """
            overwrite np.any(NDVarArray)
        """
        if any(not is_boolexpr(x) for x in self.flat):
            raise TypeError("Cannot call .any() in an array not consisting only of bools")

        if out is not None or dtype is not None or keepdims or kwargs:
            raise NotImplementedError("out/dtype/keepdims and other kwargs not supported for NDVarArray operators")

        if axis is None:    # simple case where we want a disjunction over the whole array
            return cp.any(self)

        return cpm_array(np.apply_along_axis(cp.any, axis=axis, arr=self))


    def all(self, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
        """
            overwrite np.all(NDVarArray)
        """
        if any(not is_boolexpr(x) for x in self.flat):
            raise TypeError("Cannot call .all() in an array not consisting only of bools")

        if out is not None or dtype is not None or keepdims or kwargs:
            raise NotImplementedError("out/dtype/keepdims and other kwargs not supported for NDVarArray operators")

        if axis is None:  # simple case where we want a conjunction over the whole array
            return cp.all(self)

        return cpm_array(np.apply_along_axis(cp.all, axis=axis, arr=self))

    def get_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.size == 0:  # believe it or not, this does happen... e.g. in test_int2bool and an example
            z = np.empty(self.shape, dtype=np.int64)
            return z, z

        lbs, ubs = zip(*[get_bounds(e) for e in self.flat])
        return np.asarray(lbs).reshape(self.shape), \
               np.asarray(ubs).reshape(self.shape)

    @staticmethod
    def _elementwise(op: Callable[..., Any], *inputs: Any) -> NDVarArray:
        """Broadcast ``inputs`` and apply ``op`` element-wise; return an :class:`NDVarArray`."""
        arrays = [
            np.asarray(x, dtype=object) if not np.isscalar(x) else np.array(x, dtype=object)
            for x in inputs
        ]
        try:
            arrays = list(np.broadcast_arrays(*arrays))
        except ValueError as e:
            shapes = " ".join(str(a.shape) for a in arrays)
            raise ValueError(
                f"operands could not be broadcast together with shapes {shapes}"
            ) from e
        out = np.empty(arrays[0].shape, dtype=object)
        for i, elems in enumerate(zip(*(a.flat for a in arrays))):
            # unwrap numpy scalars so Expression ops get Python ints/bools
            args = [e.item() if isinstance(e, np.generic) else e for e in elems]
            out.flat[i] = op(*args)
        return out.view(NDVarArray)

    def implies(self, other: BoolExprLike|Iterable[BoolExprLike], simplify: bool = False) -> NDVarArray:
        def _impl(a: Any, b: Any) -> Any:
            return a.implies(b, simplify=simplify)
        return self._elementwise(_impl, self, other)

    #in	  __contains__(self, value) 	Check membership
    # CANNOT meaningfully overwrite, python always returns True/False
    # regardless of what you return in the __contains__ function

    # TODO?
    #object.__matmul__(self, other)


def _gen_var_names(name: Optional[str|ListLike[str]],
                   shape: int|np.integer|tuple[int|np.integer, ...]
                  ) -> list[Optional[str]]:
    """
    Helper function to collect the name of all decision variables (in np.ndindex(shape) order)

    `name` can be None, str, or an enumerable with the same shape as `shape`.
    Raises errors if invalid name
    """
    if name is None or isinstance(name, str):
        return [_genname(name, idx) for idx in np.ndindex(shape)]
    elif isinstance(name, (list, tuple, np.ndarray)):
        # special case: should match shape of decision variables
        name_arr = np.array(name)
        if isinstance(shape, int):
            shape = (shape,)
        if name_arr.shape != shape:
            raise ValueError(f"The shape of name sequence {name_arr.shape} does not match {shape}.")
        if len(name_arr.flat) != len(np.unique(name_arr)):
            raise ValueError(f"Duplicated names in {name_arr}.")
        if any(_is_invalid_name(n) for n in name_arr.flat):
            raise ValueError(_VAR_ERR)
        # same order as np.ndindex(shape): C-order, last axis varies fastest
        return list(name_arr.flat)
    else:
        raise TypeError(f"Unsupported type for name: {type(name)}")

def _genname(basename: Optional[str], idxs: tuple[int|np.integer, ...]) -> Optional[str]:
    """
    Helper function to 'name' array variables
    - idxs: list of indices, one for every dimension of the array
    - basename: base name to prepend

    if basename is 'None', then it returns None

    output: something like "basename[0,1]"
    """
    if basename is None:
        return None
    if _is_invalid_name(basename):
        raise ValueError(_VAR_ERR)
    stridxs = ",".join(map(str, idxs))
    return f"{basename}[{stridxs}]" # "<name>[<idx0>,<idx1>,...]"

def _is_invalid_name(name: Any) -> bool:
    """
    Check if a variable name is invalid.

    In 'strict' mode, the name is invalid if it starts with {_IV_PREFIX} or {_BV_PREFIX}.
    In 'non-strict' mode, the name is invalid if it starts with {_IV_PREFIX} or {_BV_PREFIX} 
    and the variables' counter is greater than the index, i.e. the name is already in use.

    Toggle the strict mode with `_enable_strict_variable_name_check()` and `_disable_strict_variable_name_check()`,
    or use the context manager `_ignore_strict_variable_name_check()`.
    """
    if name.startswith(_IV_PREFIX):
        if _get_strict_variable_name_check():
            return True
        else:
            id = int(name[len(_IV_PREFIX):])
            if _IntVarImpl.counter > id:
                warnings.warn("Creating a variable with a name that is already in use. Both variables will be linked together. If not intended this could lead to unexpected behavior.")
            return False
    
    elif name.startswith(_BV_PREFIX):
        if _get_strict_variable_name_check():
            return True
        else:
            id = int(name[len(_BV_PREFIX):])
            if _BoolVarImpl.counter > id:
                warnings.warn("Creating a variable with a name that is already in use. Both variables will be linked together. If not intended this could lead to unexpected behavior.")
            return False
    
    return False

def _get_strict_variable_name_check():
    return _VAR_NAME_CHECK_STATE.strict

def _enable_strict_variable_name_check():
    _VAR_NAME_CHECK_STATE.strict = True

def _disable_strict_variable_name_check():
    _VAR_NAME_CHECK_STATE.strict = False


class _IgnoreStrictVariableNameCheck:
    def __enter__(self):
        depth = getattr(_VAR_NAME_CHECK_STATE, "ignore_check_depth", 0)
        if depth > 0:
            raise RuntimeError("_ignore_strict_variable_name_check() cannot be nested")
        _VAR_NAME_CHECK_STATE.ignore_check_depth = depth + 1
        _disable_strict_variable_name_check()

    def __exit__(self, exc_type, exc_value, traceback):
        _VAR_NAME_CHECK_STATE.ignore_check_depth = 0
        _enable_strict_variable_name_check()
        # _update_variable_counters() # TODO: add automatic support for this later (different PR)
        return False  # propagate exceptions


def _ignore_strict_variable_name_check():
    """
    Context manager to temporarily disable strict variable name check.

    Example:

        .. code-block:: python
        
            with _ignore_strict_variable_name_check():
                ... create CPMpy model based on file contents here ...
    """
    if _IntVarImpl.counter > 0 or _BoolVarImpl.counter > 0:
        warnings.warn("Loading a model whilst there are already variables created. This could lead to unexpected behavior due to variables with the same name being linked together.")
    return _IgnoreStrictVariableNameCheck()
