# Modeling and solving with CPMpy

This page explains and demonstrates how to use CPMpy to model and solve combinatorial problems, so you can use it to solve for example routing, scheduling, assignment and other problems.

## Installation

Installation is available through the `pip` Python package manager. This will also install and use `ortools` as default solver:

```commandline
pip install cpmpy
```

Additional solvers can be downloaded as optional dependencies (see how to use alternative solvers [here](#selecting-a-solver)):

```commandline
pip install cpmpy[gurobi, choco, exact] # installs 3 additional solving backends
```

An overview of the available backends can be found [here](index.rst#supported-solvers).

CPMpy requires python version  3.10 or higher.

See [installation instructions](./installation_instructions.rst) for more details. 

```{warning}
CPMpy does not enforce hard version upper limits on its dependencies. For settings where robustness and reproducability are of great importance, have a look at the above detailed installation instructions.
```

## Using the library

We recommend that you import it as a package, to avoid overloading the Python built-ins and having side-effects in the rest of your code:
```python
import cpmpy as cp
```

The Python built-ins we overload are `all()`, `any()`, `max()`, `min()`, `sum()`, `abs()`, such that they create CPMpy expressions when used on decision variables (see below). With the impove import, they can be accessed as `cp.any()`, `cp.sum()` etc.

You can also import all CPMpy expressions and overloaded functions as follows:
```python
from cpmpy import *
```
This makes the code 'look' more like a native language (you can write `sum()` instead of `cp.sum()`), but it comes at the cost of some overhead for all uses of these Python built-ins when they don't involve expressions.


## Decision variables

Constraint modeling consists of expressing _constraints_ on _decision variables_, after which a solver will find a satisfying _assignment_ to these decision variables.

CPMpy supports discrete decision variables, namely Boolean and integer decision variables:

```python
import cpmpy as cp

b = cp.boolvar(name="b")        # a Boolean decision variable
x = cp.intvar(1,10, name="x")   # an Integer decision variable
```

Decision variables have a **domain**, a set of allowed values. For Boolean variables this is implicitly the values 'False' and 'True'. For Integer decision variables, you have to specify the lower-bound and upper-bound (`1` and `10` respectively in the above example).

If you want a **sparse domain**, containing only a few values, you can either define a suitable lower/upper bound and then forbid specific values, e.g. `x != 3, x != 5, x != 7`; or you can use the shorthand *InDomain* global constraint: `InDomain(x, [1,2,4,6,8,9])`.

Decision variables have a **unique name**. You can set it yourself, otherwise a unique name will automatically be assigned. If you print decision variables (`print(b)` or `print(x)`), it will display the name. Did we already say the name <u>must be unique</u>? Many solvers use the name as unique identifier, and it is near-impossible to debug with non-uniquely named decision variables.

A solver will set the **value** of the decision variables for which it solved, if it can find a solution. You can retrieve it with `v.value()`. The same `.value()` call works on any CPMpy expression (a constraint, a sum, `arr[idx]`, …): it evaluates the expression under the current assignment, or returns `None` if some variable is still unassigned. See [Partial functions and value()](#partial-functions-and-value) for undefined values of partial functions.

Variables are not tied to a solver, so you can use the same variable across multiple models and solvers. When a solve call finishes, it will overwrite the value of all its decision variables. Before solving, this value will be `None`. After solving it has either taken a boolean or integer value, or it is still None. For example when the solver didn't find any solution or when the decision variable was never used in the model, i.e. a "stale" decision variable which never appeared in a constraint or the objective function.

Finally, by providing a **shape** you automatically create a **numpy n-dimensional array** of decision variables. These variables automatically get their index appended to their name (the name is provided on the array-level) as to ensure its uniqueness:

```python
import cpmpy as cp

b = cp.boolvar(shape=4, name="b")
print(b)  # [b[0] b[1] b[2] b[3]]

x = cp.intvar(1,10, shape=(2,2), name="x")
print(x)  # [[x[0,0] x[0,1]]
          #  [x[1,0] x[1,1]]]
```
Similar to individual decision variables, you can call `v.value()` on these n-dimensional arrays. This will return an n-dimensional **numpy** array of values, one value for each of the included decision variables. 

Since the arrays of decision variables are based on numpy, you can do **vectorized operations** and **comparisons** on them. As we will see below, this is very convenient and avoids having to write out many loops. It also makes it compatible with many existing scientific Python tools, including machine learning and visualisation libraries. A lot less glue code will need to be written!

See [the API documentation on variables](./api/expressions/variables.rst) for more detailed information.

Note that decision variables are not tied to a model. You can use the same variable in different models; its value() will be the one of the last solve call. Hence, when the last solve call was unsatisfiable, it's value will again be `None`.

## Creating a model

A **model** is a collection of constraints over decision variables, optionally with an objective function. It represents a problem for which a solution must be found, e.g. through the use of a solver. A solution is an assignment of values to the decision variables, such that the values lie within their respective variables' domain and such that each of the constraints is satisfied.

In CPMpy, the `Model()` object is a simple container that stores a list of CPMpy expressions representing constraints. In the case of an optimisation problem, it can also store a CPMpy expression representing an objective function that must be minimized or maximized. Constraints are added in the constructor, or using the built-in `+=` addition operator that corresponds to calling the `__add__()` function.

Here is an example, where we explain how to express constraints in the next section:

```python
import cpmpy as cp

# Decision variables
(x,y,z) = cp.intvar(1,10, shape=3)  # Python unpacks the array into the individual variables

# Initialise the model, here with 2 constraints
m = cp.Model(
   x == 1,
   x + y > 5
)

# Adding more constraints
m.add(y - z != x)
m.add(x + y + z <= 15)
# you can also add a list of constraints, which is interpreted as a conjunction of constraints
m.add([v <= 9 for v in [x,y,z]])

print(f"The model contains {len(m.constraints)} constraints")
print(m)  # pretty printing of the model, very useful for debugging
```
The `Model()` object has a number of other helpful functions, such as `to_file()` to store the model and `copy()` for creating a copy.

See [the API documentation on models](./api/model.rst) for more detailed information.

## Expressing constraints

A constraint is a relation between decision variables that restricts what values these variables can take.

We now review the different types of constraints in CPMpy.

### Logical constraints

To express **conjunction, disjunction and negation** of a constraint, we overwite the Python bitwise operators: `&` for conjunction (read as 'and'), `|` for disjunction (read as 'or') and `~` for negation (read as 'not').  

Some examples:

```python
import cpmpy as cp

# Decision variables
(a,b,c) = cp.boolvar(shape=3)

m = cp.Model(
   a | b,
   ~(a & c),
   (b | c) & ~a
)
```

Unfortunately, we can not overwite the `and`, `or` and `not` expression that we typically use in `if` expressions, so remember to use `&`,`|`,`~` instead. Also unfortunate is that Python bitwise operators have precedence over all other operators, so `a == 0 | b == 1` is **wrongly** interpreted by Python as `a == (0 | b) == 1` instead of the `(a == 0) | (b == 1)` that you probably intend. So make sure to **always write explicit brackets** when using `&`,`|`,`~`!

For **n-ary** conjunctions and disjunctions we overloaded the `all()` and `any()` functions:

```python
import cpmpy as cp

# Decision variables
bv = cp.boolvar(shape=3)

m = cp.Model(
    cp.any([bv[0], bv[1], bv[2]]),
    cp.any(v for v in bv),  # equivalent to above
    cp.any(bv),  # equivalent to above
    ~cp.all(bv)
)
```

These functions accept manually created arrays, iterators or n-dimensional arrays alike.

For **equivalence**, also called reification, we overload the `==` comparison:
```python
import cpmpy as cp

# Decision variables
a,b,c = cp.boolvar(shape=3)

m = cp.Model(
    a == b,  # equivalence: (a -> b) & (b -> a)
    a != b   # same as ~(a==b) and same as (a == ~b)
)
```

Finally for **implication** we decided that it would be most readable to introduce a function `implies()` to our (Boolean) expression objects, e.g.:
```python
import cpmpy as cp

# Decision variables
a,b,c = cp.boolvar(shape=3)

m = cp.Model(
    a.implies(b),       # a -> b
    b.implies(a),       # b -> a
    a.implies(~c),      # a -> (~c)
    (~c).implies(a)     # (~c) -> a
)
```
For reverse implication, you switch the arguments yourself; it is difficult to read reverse implications out loud anyway. And as before, always use brackets around subexpressions to avoid surprises!



### Simple comparison constraints

We overload Python's comparison operators: `==, !=, <, <=, >, >=`. Comparisons are allowed between any CPMpy expressions as well as Boolean and integer constants.

On a technical note, we treat Booleans as a subclass of integer expressions. This means that a Boolean (output) expression can be used anywhere a numeric expression can be used, where `True` is treated as `1` and `False` as `0`. But the inverse is not true: integers can NOT be used with Boolean operators, even when you intialise their domain to (0,1) they are still not Boolean:

```python
import cpmpy as cp

bv = cp.boolvar()
iv = cp.intvar(0,10)
iv01 = cp.intvar(0,1)

m = cp.Model(
    bv == True,         # allowed
    bv > 0,             # allowed but silly
    iv > 3,             # allowed
    iv != 6,            # allowed
    iv == True,         # allowed but avoid, means `iv == 1`
    iv == bv,           # allowed but avoid, means `(iv == 1) == bv`
    # bv & iv,          # not allowed, choose one of:
    bv & (iv == 1),     # allowed
    bv & (iv != 0),     # allowed
    # bv & iv01,        # not allowed, still an integer
)
```

CPMpy's array of decision variables is numpy-compatible, so it accepts **vectorized** operations on arrays of expressions:

```python
import cpmpy as cp

iv = cp.intvar(0, 10, shape=3)

m = cp.Model(
    iv == 1,  # a vectorized operation, equivalent to:
    [iv[0] == 1, iv[1] == 1, iv[2] == 1]
)
```
You can convert a pure Python list of expressions into a numpy-compatible array by using `cpm_array()`:
```python
import cpmpy as cp

x,y,z = cp.intvar(0, 10, shape=3)

m = cp.Model(
    # [x,y,z] == 1,  # does not work on plain Python arrays
    cp.cpm_array([x,y,z]) == 1  # does work, vectorized
)
```


### Arithmetic constraints

We overload Python's built-in arithmetic operators `+,-,*,//,%`. These can be used to build arbitrarily nested numeric expressions, which can then be turned into a constraint by adding a comparison to it.

We also overwrite the built-in functions `abs(),sum(),min(),max()` which can be used for creating numeric expressions. Some examples:

```python
import cpmpy as cp

xs = cp.intvar(0, 10, shape=3, name="xs")
ys = cp.intvar(1, 10, shape=3, name="ys")

m = cp.Model(
    xs[0] - ys[0] == 5,
    cp.sum(xs) != 1,
    3*xs[0] < cp.abs(5 - cp.max(xs) + cp.min(ys))
)
```

All these operations can also be performed **vectorized** on arrays of the same shape, like in typical numpy code:
```python
import cpmpy as cp
import numpy as np

xs = cp.intvar(0, 10, shape=3, name="xs")
w = np.array([1,3,-5])

m = cp.Model( 
    cp.sum(w*xs) > 3,  # 1*xs[0] + 3*xs[1] + (-5)*xs[2] > 3
    xs + w != 0,  # [xs[0] + 1 != 0, xs[1] + 3 != 0, xs[2] + (-5) != 0]
    cp.max(xs - w) == np.arange(3),  # max(xs[0] - 1) == 0, max(xs[1] - 3) == 1, max(xs[2] + 5) == 2]
)
```

### NumPy operations

CPMpy's arrays of decision variables are subclasses of `numpy.ndarray`, so many NumPy operations work on them. The rule of thumb is that an operation is supported when its **result shape is known at modeling time**. Element-wise operators (`+,-,*,//,%`, comparisons, `&|^~`), aggregations (`sum/min/max/...`), reshaping (`reshape`, transpose, slicing, ...) and dot products like `np.dot(x,w)` all fall in this category:

```python
import cpmpy as cp
import numpy as np

x = cp.intvar(0, 10, shape=3)
w = np.array([1, 2, 3])
M = cp.intvar(0, 10, shape=(2, 3))

x + w          # element-wise
M + w          # broadcasts w over the rows of M
M.sum(axis=0)  # vector of column sums
M.T            # transpose
np.dot(x, w)   # dot-product
```

Numpy broadcasting is also supported on CPMpy arrays: e.g., `M + w` with `M.shape==(2,3)` and `w.shape==(3,)` works, while incompatible shapes raise a `ValueError`. 
What does **not** work are operations whose result depends on the (still unknown) values of the decision variables. In particular, you cannot use Boolean decision variables as a mask, because the length of the result would depend on how many are `True`:

```python
import cpmpy as cp
import numpy as np

b = cp.boolvar(shape=10)
# np.arange(10)[b]  # IndexError
```

Element-wise NumPy ufuncs that map to Python operators — including `np.add`, `np.equal`, `np.logical_and`, `np.absolute`, … — result in the same array of expressions as using plain `+`, `==`, `&`, `abs`... . Unsupported functions (e.g. `np.sin`, `np.maximum`, `np.where`) raise a `TypeError`. To **avoid surprises**, prefer the Python operators and the CPMpy functions `cp.sum()`, `cp.max()` etc. when in doubt.

Also note that `np.concatenate` / `stack` / `hstack` / `vstack` return a plain `ndarray`, so wrap the result with `cp.cpm_array(...)` before doing further CPMpy operations on it.

If you encounter a NumPy operation that you think should work, but doesn't, please reach out to us on GitHub! We are keen to improve NumPy compatibility.

### Global constraints

You may wonder if you are allowed to use functions like `abs(),min(),max()` because some solvers might not have support for it? The answer is _yes you can use them_, because they are **global constraints**. 

In constraint solving, a global constraint is a function that expresses a relation between decision variables. There are **two pathways when solving** a model with global constraints: 1) the solver natively supports them, or 2) the constraint modelling library automatically _decomposes_ the constraint into an equivalent set of simpler constraints.

A good example is the `AllDifferent()` global constraint that ensures all its arguments have distinct values. `AllDifferent(x,y,z)` can be decomposed into `[x!=y, x!=z, y!=z]`. For AllDifferent, the decomposition consists of _n*(n-1)_ pairwise inequalities, which are simpler constraints that most solvers support.

However, a solver that has specialised datastructures for this constraint specifically does not need to create the decomposition. Furthermore, solvers can implement specialised algorithms that can propagate strictly stronger than the decomposed constraints can.



#### Global constraints

Many global constraints are available in CPMpy. Some include `Xor(), AllDifferent(), AllDifferentExcept0(), Table(), Circuit(), Cumulative(), Reservoir(), ReservoirOptional(), GlobalCardinalityCount()`.   

For a complete list of global constraints, their meaning and more information on how to define your own, see [the API documentation on global constraints](./api/expressions/globalconstraints.rst). 

Global constraints can also be reified (e.g. used in an implication or equality constraint). 

CPMpy will automatically decompose them if needed. If you want to see the decomposition yourself, you can call the `decompose()` function on them.

```python
import cpmpy as cp
x = cp.intvar(1,4, shape=4, name="x")
b = cp.boolvar()
cp.Model(
    cp.AllDifferent(x),
    cp.AllDifferent(x).decompose()[0],  # equivalent: [(x[0]) != (x[1]), (x[0]) != (x[2]), ...
    b.implies(cp.AllDifferent(x)),
    cp.Xor(b, cp.AllDifferent(x)),  # etc...
)
```
`decompose()` returns two values, one that represents the constraints and another that defines any newly created decision variables during the decomposition process. This is technical, but important to make negation work, if you want to know more check the [the API documentation on global constraints](./api/expressions/globalconstraints.rst).

#### Global functions

Coming back to the Python-builtin functions `min(),max(),abs()`, these are a bit special because they have a numeric return type. In fact, constraint solvers typically implement a global constraint `MinimumEq(args, var)` that represents `min(args) == var`, so it combines a numeric function with a comparison, where it will ensure that the bounds of the expressions on both sides satisfy the comparison relation.

However, CPMpy also wishes to support the expressions `min(xs) > v` as well as `v + min(xs) != 4` and other nested expressions.

In CPMpy we do this by instantiating min/max/abs as **global functions**. E.g. `min([x,y,z])` becomes `Minimum([x,y,z])` which inherits from `GlobalFunction` because it has a numeric return type. Our library will transform the constraint model, including arbitrarily nested expressions, such that the global function is used within a comparison with a variable. Then, the solver will either support it, or we will call `decompose_comparison()` ([link](./api/expressions/globalfunctions.rst#cpmpy.expressions.globalfunctions.Abs.decompose_comparison)) on the global function.

A non-exhaustive list of **numeric global constraints** that are available in CPMpy is: `Minimum(), Maximum(), Count(), Element()`.   

For their meaning and more information on how to define your own global functions, see [the API documentation on global functions](./api/expressions/globalfunctions.rst).

```python
import cpmpy as cp
x = cp.intvar(1,4, shape=4, name="x")
s = cp.SolverLookup.get("ortools")
print(s.transform(cp.min(x) + cp.max(x) - 5 > 2*cp.Count(x, 2)))
# [(sum([IV5, IV6, -5])) > (IV4),
#  (min(x[0],x[1],x[2],x[3])) == (IV5), (max(x[0],x[1],x[2],x[3])) == (IV6),
#  (sum([2] * [IV3])) == (IV4),
#  (sum([BV0, BV1, BV2, BV3])) == (IV3),
#  (~BV0) -> (x[0] != 2), (BV0) -> (x[0] == 2),
#  (~BV1) -> (x[1] != 2), (BV1) -> (x[1] == 2),
#  (~BV2) -> (x[2] != 2), (BV2) -> (x[2] == 2),
#  (~BV3) -> (x[3] != 2), (BV3) -> (x[3] == 2)]

```

#### The Element global function

The `Element(Arr,Idx)` global function enforces that the result equals `Arr[Idx]` with `Arr` an array of constants or variables (the first argument) and `Idx` an integer decision variable, representing the index into the array.

```python
import cpmpy as cp

arr = cp.intvar(1,10, shape=4)
idx = cp.intvar(0,len(arr)-1)  # indexing is offset 0

m = cp.Model(
    cp.AllDifferent(arr),
    arr[idx] == 2
)
m.solve()
print(f"arr: {arr.value()}, idx: {idx.value()}, val: {arr[idx].value()}")
# example output -- arr: [2 1 3 4], idx: 0, val: 2
```

The `arr[idx]` works because `arr` is a CPMpy `NDVarArray()` and we overloaded the `__getitem__()` Python function. It even supports multi-dimensional access, e.g. `arr[idx1,idx2]`. Indexing with an array of integer decision variables is also supported (vectorized): `arr[idx_array]` creates an array of `Element` expressions, one per index.

```python
import cpmpy as cp

arr = cp.intvar(1, 10, shape=5)
idx = cp.intvar(0, 4, shape=3)

m = cp.Model(
    cp.AllDifferent(idx),
    arr[idx] == [1, 2, 3]  # equivalent to: [arr[idx[0]] == 1, arr[idx[1]] == 2, arr[idx[2]] == 3]
)
```

This does not work on NumPy arrays though, as they don't know CPMpy. So you have to **wrap the array** using `cp.cpm_array()`

```python
import numpy as np
import cpmpy as cp

arr = np.arange(4)  # array([0, 1, 2, 3])
idx = cp.intvar(0,len(arr))  # indexing is offset 0

m = cp.Model()
#m.add(arr[idx] == 2)             # does not work, numpy does not know what to do
# IndexError: only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or boolean arrays are valid indices

cparr = cp.cpm_array(arr)         # wrap in CPMpy array
m.add(cparr[idx] == 2)            # works

m.add(cp.Element(arr, idx) == 2)  # also works, identical to above

m.solve()
print(f"arr: {arr.value()}, idx: {idx.value()}, val: {arr[idx].value()}")
# arr: [0 1 2 3], idx: 2, val: 2
```

### Partial functions and value()

Integer division `x // y`, modulo `x % y`, and `Element` (`arr[idx]`) are partial: they are undefined for some inputs (divisor `0`, or an index outside the array). After solving, you can still ask for the value of a constraint that nests such a function:

- On a Boolean expression, `.value()` follows *relational semantics*: if a nested partial function is undefined, the Boolean expression evaluates to `False`. So `(x // y >= 3).value()` is `False` when `y` is `0`, rather than raising.
- On the undefined numeric expression, `.value()` raises `IncompleteFunctionError`. So `(x // y).value()` with `y.value() = 0` returns an error as the result is undefined. 

This matches how CPMpy (and the solver, after [safening](./api/transformations/safening.rst)) treat undefinedness in reified or nested constraints: the nearest Boolean parent becomes false, the unsafe argument is not forced in-bounds.

```python
import cpmpy as cp

x, y = cp.intvar(0, 5, shape=2, name=("x","y"))
b = cp.boolvar(name="b")
cons = x // y >= 3
cp.Model(cons, y == 0).solve() # b :: False allows for solution where y == 0
print(cons.value())          # False
# print((x // y).value())    # IncompleteFunctionError
```

## Objective functions

If a model has no objective function specified, then it represents a satisfaction problem: the goal is to find out whether a solution, any solution, exists. When an objective function is added, this function needs to be minimized or maximized.

Any CPMpy expression can be added as objective function. Solvers are especially good in optimizing linear functions or the minimum/maximum of a set of expressions. Other (non-linear) expressions are supported too, just give it a try.

### Float coefficients (advanced)

CPMpy constraints and model objectives use integer (and boolean) expressions. For a weighted sum with **float coefficients**, some solvers also support [`FloatSum`](api/expressions/globalfunctions.html#cpmpy.expressions.globalfunctions.FloatSum) as argument to minimize/maximize, FLOBJ capability in the [supported solvers](index.rst#supported-solvers) table.

This is for advanced users only, e.g. `solver.objective_value()` is always integer, so you must keep the floatsum and call `FloatSum.value()` to get the float objective value.

```python
import cpmpy as cp

x, y, z = cp.boolvar(3)
fs = cp.FloatSum([0.3, 0.4, 0.5], [x, y, z], const=0.8)  # 0.3x + 0.4y + 0.5z + 0.8
s = cp.SolverLookup.get("ortools")
s.maximize(fs)
assert s.solve()
print(fs.value())  # s.objective_value() is None here
```

```python
import cpmpy as cp
m = cp.Model()

# Variables
b = cp.boolvar(name="b")
x = cp.intvar(1,10, shape=3, name="x")

# Constraints
m.add(x[0] == 1)
m.add(cp.AllDifferent(x))
m.add(b.implies(x[1] + x[2] > 5))

# Objective function (optional)
m.maximize(cp.sum(x) + 100*b)

print(m)
if m.solve():
    print(x.value(), b.value())
else:
    print("No solution found.")
```

## Solving a model

CPMpy can be used as a declarative modeling language: you create a `Model()`, add constraints and call `solve()` on it. See the example above.

The return value of `solve()` is a Boolean indicating whether a solution was found. So regardless of whether it was a satisfaction or optimisation problem or with a timeout, it returns true if 'a' solution has been found in the process.

To know the exact solver state and runtime after solve, call `status()`. In case of an optimisation problem, you can get the objective value of the solution with `objective_value()`.

```python
import cpmpy as cp
xs = cp.intvar(1,10, shape=3)
m = cp.Model(cp.AllDifferent(xs), maximize=cp.sum(xs))

hassol = m.solve()
print("Status:", m.status())  # Status: ExitStatus.OPTIMAL (0.03033301 seconds)
print(m.status().runtime, m.status().solve_time)  # total runtime, solver time
if hassol:
    print(m.objective_value(), xs.value())  # 27 [10  9  8]
else:
    print("No solution found.")
```
The status of solve-call can be the following:
1. `ExitStatus.OPTIMAL`: The solver found a solution to an optimisation problem and proved its optimality.
2. `ExitStatus.FEASIBLE`: The solver found a solution to a satisfaction problem, or a feasible solution to an optimization problem but did not prove optimality
3. `ExitStatus.UNSATIFIABLE`: The solver proved the input problem is unsatisfiable.
4. `ExitStatus.UNKNOWN`: The solver did not find a feasible solution, nor proved the problem is unsatisfiable. Can happen when a time-limit is reached.
5. `ExitStatus.NOT_RUN`: The solver is not run yet (default when initializing a solver)

The status object also contains timing information:
1. `runtime`: The total wallclock time of the `solve()` call, including the time spent transforming and posting the constraints.
2. `solve_time`: The time spent by the solver itself solving the problem.

## Finding all solutions

You can also conveniently use CPMpy to find all solutions using the `solveAll()` function:

```python
import cpmpy as cp
x = cp.intvar(0, 3, shape=2)
m = cp.Model(x[0] > x[1])

n = m.solveAll()
print("Nr of solutions:", n)  # Nr of solutions: 6
```

The status of solveAll-call can be the following:
1. `ExitStatus.OPTIMAL`: The solver found all possible solutions to a problem and proved there to be none remaining.
2. `ExitStatus.FEASIBLE`: The solver found a subset of all solutions, or found all solutions but did not prove there to be none remaining.
3. `ExitStatus.UNSATIFIABLE`: The solver proved the input problem is unsatisfiable.
4. `ExitStatus.UNKNOWN`: The solver did not find a feasible solution, nor proved the problem is unsatisfiable. Can happen when a time-limit is reached.
5. `ExitStatus.NOT_RUN`: The solver is not run yet (default when initializing a solver)

When using `solveAll()`, a solver will use an optimized native implementation behind the scenes when that exists. Otherwise it will be emulated with an iterative approach, resulting in a performance impact.

It has a `display=...` argument that can be used to display expressions (provide a list of expressions to be evaluated) or as a more generic callback (provide a function), both to be evaluated for each found solution.
It has a `solution_limit=...` argument to set a limit on the number of solutions to solve for. 
It also accepts any named argument, like `time_limit=...`, that the underlying solver accepts. For more information about the available arguments, look at [the solver API documentation](./api/solvers.rst) for the solver in question.
```python
# Using list of expressions
n = m.solveAll(display=[x,cp.sum(x)], solution_limit=3)
# [array([1, 0]), 1]
# [array([2, 0]), 2]
# [array([3, 0]), 3]

# Using callback function
n = m.solveAll(display=lambda: print([x.value(), cp.sum(x).value()]), solution_limit=3)
# ...
```
(Note that the Exact solver, unlike other solvers, takes most of its arguments at construction time.)

There is much more to say on enumerating solutions and the use of callbacks or blocking clauses. See the [the detailed documentation on finding multiple solutions](./multiple_solutions.md).

## Debugging a model

If the solver is complaining about your model, then a good place to start debugging is to **print** the model (or individual constraints) that you have created. If they look fine (e.g. no integers, or shorter or longer expressions then what you intended) and you don't know which constraint specifically is causing the error, then you can feed the constraints incrementally to the solver you are using:

```python
import cpmpy as cp

cons = []  # ... imagine a list of constraints
print(cons)

m = cp.Model(cons)  # any model created
# visually inspect that the constraints match what you wanted to express
# e.g. if you wrote `all(x)` instead of `cp.all(x)` it will contain 'True' instead of the conjunction
print(m)

s = cp.SolverLookup.get("ortools") # will be explained later
# feed the constraints one-by-one 
for c in m.constraints:
    s.add(c)  # add the constraints incrementally until you hit the error
```

If that is not sufficient or you want to debug an unexpected (non)solution, have a look at our detailed [Debugging guide](./how_to_debug.md).

## Selecting a solver

The default solver is [OR-Tools CP-SAT](https://developers.google.com/optimization), an award winning constraint solver. But CPMpy supports multiple other solvers: a MIP solver (gurobi), SAT solvers (those in PySAT), the Z3 SMT solver, even a knowledge compiler (PySDD) and any CP solver supported by the text-based MiniZinc language.



The list of supported solver interfaces can be found in [the API documentation](./api/solvers.rst) or by using the following:

```python
import cpmpy as cp
cp.SolverLookup.base_solvers() # returns a list of tuples, 
                               # where each tuple is a pair of (<solver name>, <cpmpy solver class>)
# [('ortools', <class 'cpmpy.solvers.ortools.CPM_ortools'>), ('z3', <class 'cpmpy.solvers.z3.CPM_z3'>), ('minizinc', <class 'cpmpy.solvers.minizinc.CPM_minizinc'>), ('gcs', <class 'cpmpy.solvers.gcs.CPM_gcs'>), ('gurobi', <class 'cpmpy.solvers.gurobi.CPM_gurobi'>), ('pysat', <class 'cpmpy.solvers.pysat.CPM_pysat'>), ('pysdd', <class 'cpmpy.solvers.pysdd.CPM_pysdd'>), ('exact', <class 'cpmpy.solvers.exact.CPM_exact'>), ('choco', <class 'cpmpy.solvers.choco.CPM_choco'>), ('cpo', <class 'cpmpy.solvers.cpo.CPM_cpo'>)]
```

To get some information on which solvers are currently available on your system, you can make use of our convenient CLI:

```bash
cpmpy version
```
```console
CPMpy version: 0.9.26
Solver               Installed  Version        
--------------------------------------------------
ortools              Yes        9.12.4544
z3                   Yes        4.14.1.0       
minizinc             Yes        0.10.0
 ↪ cplex             Yes        22.1.2.0
 ↪ gecode            Yes        6.3.0
 ↪ cp-sat            Yes        9.12.4544
 ↪ highs             Yes        1.9.0
 ↪ chuffed           Yes        0.13.2
 ↪ coin-bc           Yes        2.10.12/1.17.10
gcs                  No         -
gurobi               No         -
pysat                No         -    
pysdd                No         -
exact                Yes        2.1.0
choco                No         -
cpo                  No         -
...                  ...        ...
```


Additionally, we provide programatic access to that same information:

```python
import cpmpy as cp
cp.SolverLookup.version() # returns list of per-solver version reports: {name: ..., installed: ..., version: ...}
# [{'name': 'ortools', 'installed': True, 'version': '9.12.4544'}, {'name': 'pysat', 'installed': True, 'version': '1.8.dev16'}, ...]
cp.SolverLookup.print_version() # prints 'solver version' table to stdout, same as the CLI
```


Some solvers (like minizinc and pysat) also provide a collection of subsolvers:
```python
import cpmpy as cp
cp.SolverLookup.get('pysat').solvernames()
# ['cadical103', 'cadical153', 'cadical195', 'gluecard3', 'gluecard4', 'glucose3', 'glucose4', 'glucose42', 'lingeling', 'maplechrono', 'maplecm', 'maplesat', 'mergesat3', 'minicard', 'minisat22', 'minisat-gh']
```


To get a list of all installed solvers (with subsolvers):
```python
import cpmpy as cp
cp.SolverLookup.solvernames()
```

On a system with pysat and minizinc installed, this for example gives `['ortools', 'minizinc', 'minizinc:chuffed', 'minizinc:coin-bc', ..., 'pysat:minicard', 'pysat:minisat22', 'pysat:minisat-gh']`


You can specify a solvername when calling `solve()` on a model:

```python
import cpmpy as cp
x = cp.intvar(0,10, shape=3)
m = cp.Model(cp.sum(x) <= 5)
# use named solver
m.solve(solver="minizinc:chuffed") # <solver> or <solver>:<subsolver>
```

You can even use the same model across different solvers to see which one you like best:
```python
# m = same model as above
for solvername in cp.SolverLookup.solvernames() # all solvers (+subsolvers) installed on the system
    m.solve(solver=solvername)
    print(m.status())
```

```{Note}
For solvers other than "ortools", you will need to **install additional package(s)**. You can check if a solver, e.g. "gurobi", is supported by calling `cp.SolverLookup.get("gurobi")` and it will raise a helpful error if it is not yet installed on your system. Most solvers can easily be installed through `pip install cpmpy[<solver_name>]`. See [the API documentation](./api/solvers.rst) of the solver for detailed installation instructions.
```console
    ModuleNotFoundError: CPM_gurobi: Install the python package 'cpmpy[gurobi]' to use this solver interface.
```

## Input and output

CPMpy can read and write several common constraint programming and optimization formats, such as OPB, DIMACS/CNF/WCNF, XCSP3, and SCIP-compatible formats like MPS and LP. Additionally, it can read application-specific formats, such as JSPLIB for job-shop scheduling, RCPSP for resource-constrained project scheduling, and Nurse rostering instances.

The generic `load()` and `write()` helpers choose the right parser or writer based on the file extension when possible, or you can pass the format explicitly.

```python
import cpmpy as cp
from cpmpy.tools.io import load, write

# Load an instance from a file
model = load("ft06.jsp", format="jsplib")

# Or write your own model to a file/string
x = cp.boolvar(shape=3, name="x")
model = cp.Model(cp.sum(x) >= 2)

opb_text = write(model, format="opb")   # returns a string
write(model, "model.opb")               # writes to file, format from extension
```

For raw instance strings, pass `format=` explicitly. Format-specific helpers such as `load_opb()`, `write_opb()`, `load_dimacs()` and `write_dimacs()` are also available when you want direct access to one parser or writer.

Because all loaders return a CPMpy `Model`, you can also use CPMpy as a small translation layer between formats. This is useful when working with datasets: load each benchmark instance once, then export it to the format expected by another tool or solver.

```python
from pathlib import Path
from cpmpy.tools.datasets import XCSP3Dataset
from cpmpy.tools.io import load, write

dataset = XCSP3Dataset(year=2024, track="CSP", download=True)

for instance_file, metadata in dataset:
    model = load(instance_file, format="xcsp3")
    out_file = Path("converted") / f"{metadata['name']}.opb"
    write(model, out_file, format="opb")
```

See the [I/O API documentation](./api/tools/io.rst) for the available formats and options.

(modeling-datasets)=
## Datasets

When experimenting with models or comparing solvers, it is useful to benchmark them against standard problem collections from the community. CPMpy datasets provide a small, PyTorch-style interface for downloading benchmark instances, iterating over them, and accessing their metadata.

For example, the XCSP3 dataset gives access to instances from the XCSP3 competitions:

```python
from cpmpy.tools.datasets import XCSP3Dataset

dataset = XCSP3Dataset(year=2024, track="CSP", download=True)

instance_file, metadata = dataset[0]
print(instance_file)
print(metadata["name"], metadata["categories"])

for instance_file, metadata in dataset:
    print("Instance:", metadata["name"])
```

The dataset interface supports PyTorch-style transforms. You can pass a CPMpy loader as
the `transform` argument so that iterating over the dataset immediately returns CPMpy
models instead of file paths:

```python
from functools import partial
from cpmpy.tools.datasets import XCSP3Dataset
from cpmpy.tools.io import load_xcsp3

dataset = XCSP3Dataset(
    year=2024,
    track="CSP",
    download=True,
    transform=load_xcsp3
)

for model, metadata in dataset:
    print("Solving", metadata["name"])
    model.solve()
```

If CPMpy does not yet provide the dataset you need, you can still use the same interface by creating your own dataset class on top of {class}`~cpmpy.tools.datasets.core.Dataset` with minimal effort. 

For a local directory of instance files, the convenience function `from_files()` is often enough:

```python
from cpmpy.tools.datasets.core import from_files

dataset = from_files("./my_instances/", extension=".txt")

for instance_file, metadata in dataset:
    print(metadata["name"], instance_file)
```

See the [datasets API documentation](./api/tools/datasets.rst) for the available datasets and the full dataset interface.

## Model versus solver interface

A `Model()` is a **lazy container**. It simply stores the constraints. Only when `solve()` is called will it instantiate a solver instance, and send the entire model to it at once. So `m.solve("ortools")` is equivalent to:
```python
s = SolverLookup.get("ortools", m)
s.solve()
```


Solver interfaces allow more than the generic model interface, because, well, they can support solver-specific features. Such as solver-specific parameters, passing a previous solution to start from, incremental solving, unsat core extraction, solver-specific callbacks etc.

Importantly, the solver interface supports the same functions as the `Model()` object (for adding constraints, an objective, solve, solveAll, status, ...). So if you want to make use of some features of a solver, simply replace `m = Model()` by `m = SolverLookup.get("your-preferred-solvername")` and your code remains valid. Below, we replace `m` by `s` for readability.

```python
import cpmpy as cp
x = cp.intvar(0,10, shape=3) 
s = cp.SolverLookup.get("ortools")
# we are operating on the ortools interface here
s.add(cp.sum(x) <= 5)
s.solve()
print(s.status())
```

On a technical note, remark that a solver object does not modify the Model object with which it is initialised. So adding constraints to the solver does not add them to that model, and calling `s.solve()` does not update the status of `m.status()`, only of `s.status()`.

## Setting solver parameters

Now lets use our solver-specific powers.
For example, with `m` a CPMpy `Model()`, you can do the following to make OR-Tools use 8 parallel cores and print search progress:

```python
import cpmpy as cp
s = cp.SolverLookup.get("ortools", m)
# we are operating on the ortools interface here
s.solve(num_search_workers=8, log_search_progress=True)
```

Modern CP-solvers support a variety of hyperparameters. (See the full list of [OR-Tools parameters](https://github.com/google/or-tools/blob/stable/ortools/sat/sat_parameters.proto) for example).
Using the solver interface, any parameter that the solver supports can be passed using the `.solve()` call.
These parameters will be posted to the native solver before solving the model.

```python
s.solve(cp_model_probing_level = 2,
        linearization_level = 0,
        symmetry_level = 1)
```

See [the API documentation of the solvers](./api/solvers.rst) for information and links on the parameters supported. See our documentation page on [solver parameters](./solver_parameters.md) if you want to tune your hyperparameters automatically. 

## Accessing the underlying solver object

After solving, we can access the underlying solver object to retrieve some information about the solve.
For example in OR-Tools we can find the number of search branches like this (expanding on our previous example):
```python
import cpmpy as cp
x = cp.intvar(0,10, shape=3) 
s = cp.SolverLookup.get("ortools")
# we are operating on the ortools interface here
s.add(cp.sum(x) <= 5)
s.solve()
print(s.ort_solver.NumBranches())
```

Other solvers, like Minizinc, might have other native objects stored.
You can see which solver native objects are initialized for each solver in [the API documentation](./api/solvers.rst) of the solver.
We can access the solver statistics from the `mzn_result` object like this:

```python
import cpmpy as cp
x = cp.intvar(0,10, shape=3) 
s = cp.SolverLookup.get("minizinc")
# we are operating on the minizinc interface here
s.add(cp.sum(x) <= 5)
s.solve()
print(s.mzn_result.statistics)
print(s.mzn_result.statistics['nodes']) # if we are only interested in the nb of search nodes

```
## Incremental solving
It is important to realize that a CPMpy solver interface is _eager_. That means that when a CPMpy constraint is added to a solver object, CPMpy _immediately_ translates it and posts the constraints to the underlying solver. That is why the debugging trick of posting it one-by-one works.

This has two potential benefits for incremental solving, whereby you add more constraints and variables inbetween solve calls:

  1) CPMpy only translates and posts each constraint once, even if the model is solved multiple times; and 
  2) if the solver itself is incremental then it can reuse any information from call to call, as the state of the native solver object is kept between solver calls and can therefore rely on information derived during a previous `.solve()` call.

```python
import cpmpy as cp
s = cp.SolverLookup.get("gurobi")

s.add(cp.sum(ivar) <= 5)
s.solve()

s.add(cp.sum(ivar) == 3)
# the underlying gurobi instance is reused, only the new constraint is added to it.
# gurobi is an incremental solver and will look for solutions starting from the previous one.
s.solve()
```
 
_Technical note_: OR-Tools' model representation is incremental but its solving itself is not (yet?). Gurobi and the PySAT solvers are fully incremental, as is Z3. The text-based MiniZinc language is not incremental.

### Assumption-based solving
SAT and CP-SAT solvers oftentimes support solving under assumptions, which is also supported by their CPMpy interface.
Assumptions are usefull for incremental solving when you want to activate/deactivate different subsets of constraints without copying (parts of) the model or removing constraints and re-solving.
By relying on the solver interface directly as in the previous section, the state of the solver is kept in between solve-calls.
Many explanation-generation algorithms ([see](./api/tools/explain.rst) `cpmpy.tools.explain`) make use of this feature to speed up the solving.

```python
import cpmpy as cp

x = cp.intvar(1,5, shape=5, name="x")

c1 = cp.AllDifferent(x)
c2 = (x[0] == cp.min(x))
c3 = (x[-1] == 1) # this one makes it UNSAT

cp.Model([c1,c2,c3]).solve() # Will be UNSAT

s = cp.SolverLookup.get("exact") # OR-tools, PySAT and Exact support solving under assumptions
assump = cp.boolvar(shape=3, name="assump")
s.add(assump.implies([c1,c2,c3])) # assump[0] -> c1, assump[1] -> c2, assump[2] -> c3

# Underlying solver state will be kept inbetween solve-calls
s.solve(assumptions=assump[0,1]) # Will be SAT
s.solve(assumptions=assump[0,1,2]) # Will be UNSAT
s.solve(assumptions=assump[1,2]) # Will be SAT
```



## Using solver-specific CPMpy features

We sometimes add solver-specific functions to the CPMpy interface, for convenient access. Two examples of this are `solution_hint()` and `get_core()` which is supported by the OR-Tools, PySAT and Exact solvers and interfaces. Other solvers may work differently and not have these concepts.

`solution_hint()` tells the solver that it could start from these value-to-variable assignments during search, e.g. start from a previous solution:
```python
import cpmpy as cp
x = cp.intvar(0,10, shape=3)
s = cp.SolverLookup.get("ortools")
s.add(cp.sum(x) <= 5)
# we are operating on an ortools' interface here
s.solution_hint(x, [1,2,3])
s.solve()
print(x.value())
```

`get_core()` asks the solver for an unsatisfiable core, in case a solution did not exist and assumptions were used. See the documentation on [Unsat core extraction](./unsat_core_extraction.md).

See [the API documentation of the solvers](./api/solvers.rst) to learn about their special functions.


## Direct solver access
Some solvers implement more constraints than available in CPMpy. But CPMpy offers direct access to the underlying solver, so there are two ways to post such solver-specific constraints.

### DirectConstraint
The `DirectConstraint` will directly call a function of the underlying solver  when the constraint is added to a CPMpy solver. 

You provide the DirectConstraint with the name of the function you want to call, as well as the arguments:

```python
import cpmpy as cp
iv = cp.intvar(1,9, shape=3)

s =  cp.SolverLookup.get("ortools")
s.add(cp.AllDifferent(iv))
s.add(cp.DirectConstraint("AddAllDifferent", iv))  # a DirectConstraint equivalent to the above for OR-Tools
```

This requires knowledge of the API of the underlying solver, as any function name that you give to it will be called. The only special thing that the DirectConstraint does, is automatically translate any CPMpy variable in the arguments to the native solver variable.

Note that any argument given will be checked for whether it needs to be mapped to a native solver variable. This may give errors on complex arguments, or be inefficient. You can tell the `DirectConstraint` not to scan for variables with the `novar` argument, for example:

```python
import cpmpy as cp
trans_vars = cp.boolvar(shape=4, name="trans")

s = cp.SolverLookup.get("ortools")

trans_tabl = [ # corresponds to regex 0* 1+ 0+
    (0, 0, 0),
    (0, 1, 1),
    (1, 1, 1),
    (1, 0, 2),
    (2, 0, 2)
]
s.add(cp.DirectConstraint("AddAutomaton", (trans_vars, 0, [2], trans_tabl),
                          novar=[1, 2, 3])  # optional, what arguments not to scan for vars
```

A minimal example of the DirectConstraint for every supported solver is [in the test suite](https://github.com/CPMpy/cpmpy/tree/master/tests/test_direct.py).

The `DirectConstraint` is a very powerful primitive to get the most out of specific solvers. See the following examples: 
- [nonogram_ortools.ipynb](https://github.com/CPMpy/cpmpy/tree/master/examples/nonogram_ortools.ipynb) which uses a helper function that generates automatons with DirectConstraints; 
- [vrp_ortools.py](https://github.com/CPMpy/cpmpy/blob/master/examples/vrp_ortools.py) demonstrating OR-Tools' newly introduced multi-circuit global constraint through DirectConstraint; and 
- [pctsp_ortools.py](https://github.com/CPMpy/cpmpy/blob/master/examples/pctsp_ortools.py) that uses a DirectConstraint to use OR-Tools circuit to post a sub-circuit constraint as needed for this price-collecting TSP variant.

### Directly accessing the underlying solver

The `DirectConstraint("AddAllDifferent", iv)` is equivalent to the following code, which demonstrates that you can mix the use of CPMpy with calling the underlying solver directly: 

```python
import cpmpy as cp

iv = cp.intvar(1,9, shape=3)

s = cp.SolverLookup.get("ortools")

s.add(AllDifferent(iv))  # the traditional way, equivalent to:
s.native_model.AddAllDifferent(s.solver_vars(iv))  # directly calling the API (OR-Tools' python library), has to be with native variables
```

Observe how we first map the CPMpy variables to native variables by calling `s.solver_vars()`, and then give these to the native solver API directly (in the case of OR-Tools, the `native_model` property returns a `CpModel` instance). This is in fact what happens behind the scenes when posting a DirectConstraint, or any CPMpy constraint. Consult [the solver API documentation](./api/solvers.rst) for more information on the available solver specific objects which can be accessed directly.

While directly calling the solver offers a lot of freedom, it is a bit more cumbersome as you have to map the variables manually each time. Also, you no longer have a declarative model that you can pass along, print or inspect. In contrast, a `DirectConstraint` is a CPMpy expression so it can be part of a model like any other CPMpy constraint. Note that it can only be used as top-level (non-nested, non-reified) constraint.

## Hyperparameter search across different parameters
Because CPMpy offers programmatic access to the solver API, hyperparameter search can be straightforwardly done with little overhead between the calls.

### Built-in tuners

The tools directory contains a [utility](https://github.com/CPMpy/cpmpy/blob/master/cpmpy/tools/tune_solver.py) to efficiently search through the hyperparameter space defined by the solvers' `tunable_params`.

Solver interfaces not providing the set of tunable parameters can still be tuned by using this utility and providing the parameter (values) yourself.

```python
import cpmpy as cp
from cpmpy.tools import ParameterTuner

model = cp.Model(...)

tunables = {
    "search_branching":[0,1,2],
    "linearization_level":[0,1],
    'symmetry_level': [0,1,2]}
defaults = {
    "search_branching": 0,
    "linearization_level": 1,
    'symmetry_level': 2
}

tuner = ParameterTuner("ortools", model, tunables, defaults)
best_params = tuner.tune(max_tries=100)
best_runtime = tuner.best_runtime
```
This utlity is based on the SMBO framework and speeds up the search by starting from the default configuration, and implementing adaptive capping meaning that the best runtime is used as timeout to avoid wasting time.

The parameter tuner is based on the following publication: 
>Ignace Bleukx, Senne Berden, Lize Coenen, Nicholas Decleyre, Tias Guns (2022). Model-Based Algorithm
>Configuration with Adaptive Capping and Prior Distributions. In: Schaus, P. (eds) Integration of Constraint
>Programming, Artificial Intelligence, and Operations Research. CPAIOR 2022. Lecture Notes in Computer Science,
>vol 13292. Springer, Cham. https://doi.org/10.1007/978-3-031-08011-1_6

Another built-in tuner is `GridSearchTuner`, which does random gridsearch (with adaptive capping).

### External tuners

You can also use external hyperparameter optimisation libraries, such as `hyperopt`:
```python
from hyperopt import tpe, hp, fmin
import cpmpy as cp

# model = Model(...)

def time_solver(model, solver, param_dict):
    s = cp.SolverLookup.get(solver, model)
    s.solve(**param_dict)
    return s.status().solve_time

space = {
    'cp_model_probing_level': hp.choice('cp_model_probing_level', [0, 1, 2, 3]),
    'linearization_level': hp.choice('linearization_level', [0, 1, 2]),
    'symmetry_level': hp.choice('symmetry_level', [0, 1, 2]),
    'search_branching': hp.choice('search_branching', [0, 1, 2]),
}

best = fmin(
    fn=lambda p: time_solver(model, "ortools", p), # Objective Function to optimize
    space=space, # Hyperparameter's Search Space
    algo=tpe.suggest, # Optimization algorithm (representative TPE)
    max_evals=10 # Number of optimization attempts
)
print(best)
time_solver(model, "ortools", best)
```

