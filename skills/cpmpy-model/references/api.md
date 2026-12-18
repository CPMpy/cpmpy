# Constraint and function catalogue

Names below are the public modelling API (`import cpmpy as cp`). Full signatures:
[global constraints](https://cpmpy.readthedocs.io/en/latest/api/expressions/globalconstraints.html),
[global functions](https://cpmpy.readthedocs.io/en/latest/api/expressions/globalfunctions.html).

## Global constraints

| Constraint | Meaning |
|---|---|
| `cp.AllDifferent(*args)` | all arguments take different values |
| `cp.AllDifferentExcept0(*args)` | all nonzero arguments differ |
| `cp.AllDifferentExceptN(args, n)` | all arguments not equal to a value in `n` differ |
| `cp.AllEqual(*args)` | all arguments take the same value |
| `cp.AllEqualExceptN(args, n)` | all arguments not equal to a value in `n` are equal |
| `cp.Circuit(*args)` | the successor array forms one Hamiltonian circuit |
| `cp.Inverse(array1, array2)` | channelling: `array1[i]` is the index of `i` in `array2` |
| `cp.Table(array, table)` | the assignment matches a row of `table` |
| `cp.ShortTable(array, table)` | as `Table`, with wildcards allowed in `table` |
| `cp.NegativeTable(array, table)` | the assignment matches no row of `table` |
| `cp.IfThenElse(cond, if_true, if_false)` | all three are Boolean expressions |
| `cp.InDomain(expr, domain)` | non-interval domain for an expression |
| `cp.Xor(arg_list)` | exclusive or |
| `cp.Cumulative(start, duration, end=None, demand=None, capacity=None)` | resource capacity is never exceeded; a zero-duration task uses no resource |
| `cp.CumulativeOptional(..., is_present=None)` | `Cumulative` with optional tasks |
| `cp.NoOverlap(start, duration, end=None)` | intervals do not overlap; a zero-duration task overlaps nothing |
| `cp.NoOverlapOptional(..., is_present=None)` | `NoOverlap` with optional tasks |
| `cp.Reservoir(start, demand, min_capacity, max_capacity)` | reservoir level stays within the given bounds; `demand` is integer constants (positive produces, negative consumes); the bounds must contain 0; events at the same time are applied together |
| `cp.ReservoirOptional(start, demand, min_capacity, max_capacity, is_present)` | `Reservoir` where only events with `is_present` change the level |
| `cp.Precedence(vars, precedence)` | values must appear in the given order |
| `cp.GlobalCardinalityCount(vars, vals, occ)` | each `vals[i]` occurs `occ[i]` times |
| `cp.Increasing(array)` / `cp.IncreasingStrict(array)` | non-decreasing / strictly increasing |
| `cp.Decreasing(array)` / `cp.DecreasingStrict(array)` | non-increasing / strictly decreasing |
| `cp.LexLess(l1, l2)` / `cp.LexLessEq(l1, l2)` | lexicographic order between two lists |
| `cp.LexChainLess(X)` / `cp.LexChainLessEq(X)` | rows of a matrix in lexicographic order |
| `cp.Regular(array, transitions, start, accepting)` | the sequence is accepted by an automaton (the right tool for row/column pattern constraints such as nonograms) |
| `cp.MDD(array, transitions, start=None, reduce=True)` | the sequence is accepted by a decision diagram |
| `cp.DirectConstraint(name, arguments, novar=None)` | call a native solver method by its name; the name is the solver's own (OR-Tools: `"AddAllDifferent"`, CamelCase); an unknown name raises `AttributeError` |

## Global functions

| Function | Meaning |
|---|---|
| `cp.Minimum(arg_list)` / `cp.Maximum(arg_list)` | minimum / maximum of the arguments; `cp.min` / `cp.max` build the same expressions and also accept several arguments |
| `cp.Abs(expr)` | absolute value (`cp.abs` is the same) |
| `cp.Multiplication(x, y)` | product; writing `x * y` builds the same expression |
| `cp.Division(x, y)` | integer division toward zero; `x // y` builds it. With negative arguments this differs from Python floor division |
| `cp.Modulo(x, y)` | remainder of that division; `x % y` builds it; the sign follows `x` |
| `cp.Power(base, exponent)` | `base ** exponent`; the exponent is a non-negative integer constant |
| `cp.Element(arr, idx)` | `arr[idx]`; prefer writing `arr[idx]` directly |
| `cp.NDElement(arr, indices)` | index a multi-dimensional array; prefer writing `arr[i, j, ...]` |
| `cp.Count(arr, val)` | how many entries of `arr` equal `val` |
| `cp.Among(arr, vals)` | how many entries of `arr` take a value in `vals` |
| `cp.NValue(arr)` / `cp.NValueExcept(arr, n)` | number of distinct values, optionally ignoring `n` |
| `cp.BoolVal(arg)` | wrap a Python or NumPy Boolean as an expression |
| `cp.FloatSum(coeffs, vars, const=0.0)` | objective-only weighted sum with float coefficients. Call `s.minimize(fs)` or `s.maximize(fs)` on a solver object (OR-Tools, MiniZinc, Z3, Hexaly, and the MIP solvers). `model.minimize(fs)` rejects it, because a `FloatSum` is not an expression and cannot be nested in a constraint. After solving, read `fs.value()`; `objective_value()` is `None` when the optimum is not integral |
