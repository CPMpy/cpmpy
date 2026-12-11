# Cube Sudoku with shared decision variables

In ordinary Sudoku, every row, column and 3×3 box contains each digit from 1
to 9 exactly once. Cube Sudoku applies these rules to all six faces of a cube.
Two adjacent faces share the nine cells along their common edge. At a corner,
three faces meet at the same cell. This gives a worked example of how to reuse
decision variables across several groups of constraints.

## Share cells by coordinate

Place each face on one of the boundary planes of the integer grid
`{0, …, 8}³`. Fix one coordinate to 0 or 8 and use the other two coordinates
for the column and row. Traverse the planes in the order `x=0`, `x=8`, `y=0`,
`y=8`, `z=0`, `z=8`, visiting each face row by row. The first visit to a
coordinate assigns its index. Later visits reuse that index.

For example, `faces["x=0"][0][4]` and `faces["z=0"][4][0]` both refer to
`(0, 4, 0)`. A clue at either location fixes the variable used by both faces.
The corner `(0, 0, 0)` is shared by three faces using the same rule.
The cube has 386 cells in total, made up of 6 × 49 face-interior cells,
12 × 7 edge-interior cells and 8 corner cells.

Each face contributes nine rows, nine columns and nine boxes. The two faces
meeting at an edge both contribute the same nine-cell group along that edge,
as a row or column on each face. Sorting indices within each group allows
the set of groups to remove these 12 duplicates, leaving 150 Sudoku units.

```{literalinclude} ../examples/sudoku_cube.py
:language: python
:pyobject: cube_topology
```

## Model the puzzle in CPMpy

Use `cp.intvar` to create one variable per cell, with domain 1 to 9. Each
unit needs one `cp.AllDifferent` constraint. Since there are nine variables
and nine possible values, this ensures every digit occurs exactly once.
A clue fixes the variable at its index. A zero in the clue string marks an
empty cell.

```{literalinclude} ../examples/sudoku_cube.py
:language: python
:pyobject: build_model
```

## Run the embedded instance

From the CPMpy checkout with CPMpy installed, run the example script.

```sh
python examples/sudoku_cube.py
```

The script calls `model.solve()` and prints the six solved grids. Look up
`(0, 4, 0)` as row 1, column 5 on `x=0` and row 5, column 1 on `z=0` in the
output. Both entries are `4`. They are two views of the same solved variable.

```{literalinclude} ../examples/sudoku_cube.py
:language: python
:pyobject: main
```

For an exercise, save the values from the first solve and add a constraint
requiring at least one cell to have a different value. A solver result of
`UNSATISFIABLE` for this second query proves uniqueness. See
[Obtaining multiple solutions](multiple_solutions.md) for related techniques.

## Instance and methodology

The example uses the Easy puzzle `cs-003184e3b4268dccde586ca1` from Patrick
Schibli / Dream Factory's Cube Sudoku Benchmark v1.0.0. The example preserves
the published order of the 386 cells and embeds the original clue string.
The [Cube Sudoku Benchmark methodology](https://www.dream-factory.app/cubesudoku/en/datasets)
describes the topology file, data format and independent uniqueness checks.
The [benchmark release](https://doi.org/10.5281/zenodo.24342566) contains more
instances. The instance data are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

{download}`Download the complete Python example <../examples/sudoku_cube.py>`
