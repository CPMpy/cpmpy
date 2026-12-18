---
name: cpmpy-model
description: CPMpy is a Python constraint modelling library (Python package cpmpy) for constraint satisfaction and optimisation, solved by OR-Tools CP-SAT by default, transparently supporting many alternative solver backends across CP, SMT, ILP, PB and (max)SAT . Use when writing, debugging or explaining CPMpy models, or when the user has chosen CPMpy for scheduling, assignment, packing, sequencing or other combinatorial problems.
license: Apache-2.0
compatibility: Python 3.10+. Solver backends other than OR-Tools need their own packages through extras.
metadata:
  author: CPMpy team
  domain: constraint-programming
  library: cpmpy
---

# CPMpy

CPMpy is a modelling layer: you write NumPy-like expressions and constraints, and a
backend solver searches. The same model runs on constraint programming, SMT, integer
linear programming, pseudo-Boolean and (max)SAT backends; CPMpy rewrites only the
expressions that the chosen solver does not support. OR-Tools CP-SAT is the default and is
installed with the package. Expressions are lazy: nothing is computed until the model
is solved.

Which solvers are available, and what each can do:
[supported solvers](https://cpmpy.readthedocs.io/en/latest/index.html#supported-solvers).

## Install

```bash
pip install cpmpy
cpmpy version
```

Python 3.10 or newer. Other backends are extras, for example `pip install "cpmpy[z3]"`.
`cpmpy version` prints the CPMpy version and which solver backends are installed.

## Contents
- [Modelling](#modelling) · [Solving](#solving) · [All solutions](#all-solutions)
- [Common issues](#common-issues) · [Further reading](#further-reading)
- Interface in [Python](python.md); sources in [sources.md](sources.md)

## Modelling

Integer and Boolean variables (scalar or arrays), constraints from comparisons, arithmetic and
logic operators, reification and implication, and global constraints (all different, element,
table, cumulative, reservoir, no-overlap, number of distinct values) and functions (sum,
absolute value, max, min, product, division, modulo, power). One objective, minimised or
maximised. The exact calls are in the interface file; full list:
[API catalogue](references/api.md) and the
[model and variable reference](https://cpmpy.readthedocs.io/en/latest/api/model.html).
Constraints, and `model.minimize` / `model.maximize`, are integer only: a float coefficient
in an expression fails. A float objective is still `minimize` or `maximize`, with a
`cp.FloatSum` argument, on the solver object (`s.minimize(fs)`). See the catalogue.

**Readable models.** Write for a student reading the model for the first time, in the words
of the problem statement, not of the API:

- a docstring or opening comment that states the problem in a sentence or two;
- a comment on each input field, saying what it holds (`weights[i]: the weight of item i`);
- a comment on each decision variable, saying what it means (`x[i] is true when item i is packed`);
- a comment on each group of constraints and on the objective;
- the plainest expression that says it: array arithmetic such as `cp.sum(x * weights)` over
  index loops, and variables kept as CPMpy arrays rather than rebuilt as lists;
- constraints added with `model.add(...)`, not `model += ...`.

For example:

```python
values = instance["values"]      # values[i]: the value of item i
weights = instance["weights"]    # weights[i]: the weight of item i
capacity = instance["capacity"]  # the most weight the backpack can carry

# x[i] is true when the hiker packs item i
x = cp.boolvar(shape=len(values), name="x")

model = cp.Model()
# The packed items weigh no more than the backpack can carry.
model.add(cp.sum(x * weights) <= capacity)
# Pack the most valuable selection.
model.maximize(cp.sum(x * values))
```

## Solving

Status values: [solver interface](https://cpmpy.readthedocs.io/en/latest/api/solvers/solver_interface.html).

| Status | Meaning |
|---|---|
| `OPTIMAL` | optimisation: objective proven optimal |
| `FEASIBLE` | solution found, optimality not proven (time limit), or a satisfaction problem solved |
| `UNSATISFIABLE` | proven: no solution |
| `UNKNOWN` | limit reached with no solution found |

Satisfaction problems report `FEASIBLE`, not `OPTIMAL`. Solver parameters (time limit, workers,
seed) go to the backend, which must then be named. Calls: [python.md](python.md#solving).

## All solutions

- **The OR-Tools backend rejects enumeration on a model with an objective.** Build the
  enumeration model without the objective.
- **Solutions are counted over all variables of the model.** A variable the outputs do not
  determine (a free auxiliary variable) multiplies the count. An auxiliary variable fixed by the
  outputs does not duplicate, and expressions over decision variables create no counted variables.
  Either enumerate a model whose variables are all outputs, or loop with blocking clauses.
- **All optimal solutions**: solve with the objective to get the optimum, then enumerate a model
  without objective that fixes `objective == optimum`.

Code: [python.md](python.md#all-solutions).
[Solution enumeration](https://cpmpy.readthedocs.io/en/latest/api/model.html).

## Common issues

| Problem | Likely cause | Fix |
|---|---|---|
| `solveAll` returns more solutions than expected | a free auxiliary variable the outputs do not determine | enumerate over outputs only, or use blocking clauses; see [All solutions](#all-solutions) |
| `solve()` is `False` but the cause is unclear | expected | read `model.status().exitstatus`: `UNSATISFIABLE` is proof, `UNKNOWN` is a limit |
| status `FEASIBLE` on a minimisation | time limit reached | the solution is valid but not proven optimal; raise the limit |


Issues specific to the Python API are in [python.md](python.md#common-issues).

## Further reading

- Documentation: [cpmpy.readthedocs.io](https://cpmpy.readthedocs.io/en/latest/)
- API reference: [model](https://cpmpy.readthedocs.io/en/latest/api/model.html), [global constraints](https://cpmpy.readthedocs.io/en/latest/api/expressions/globalconstraints.html), [OR-Tools backend](https://cpmpy.readthedocs.io/en/latest/api/solvers/ortools.html)
- Examples: [CPMpy examples folder](https://github.com/CPMpy/cpmpy/tree/master/examples)
