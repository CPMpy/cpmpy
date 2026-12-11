"""Cube Sudoku with one decision variable per physical cell."""

import cpmpy as cp


# Easy instance cs-003184e3b4268dccde586ca1, in benchmark cell order.
# Patrick Schibli / Dream Factory, Cube Sudoku Benchmark v1.0.0 (CC BY 4.0)
# https://doi.org/10.5281/zenodo.24342566
# https://creativecommons.org/licenses/by/4.0/
GIVENS = (
    "0613000004091020008320590160700350000132040606280070001000006902060700"
    "3004500070100000070300600540907203056070040090606000010850000600002406"
    "0010030051000600948007900046802689000370102210058308193003480010000205"
    "0009060009510007005000000006080000500070405090253000930000000020200030"
    "6300608920018038006024500000009173001762509083000606702001692000206340"
    "800050670210635000401068090419480156"
)


def cube_topology():
    """Return the ordered coordinates, face grids and distinct Sudoku units."""
    index_by_coordinate = {}
    faces = {}
    units = set()
    for axis, axis_name in enumerate("xyz"):
        for boundary in (0, 8):
            face = []
            for row in range(9):
                indices = []
                for column in range(9):
                    point = [column, row]
                    point.insert(axis, boundary)
                    # Adjacent faces look up the same index for a shared cell.
                    coordinate = tuple(point)
                    index = index_by_coordinate.setdefault(coordinate, len(index_by_coordinate))
                    indices.append(index)
                face.append(indices)
            faces[f"{axis_name}={boundary}"] = face

            groups = [*face, *zip(*face)]
            for top in range(0, 9, 3):
                for left in range(0, 9, 3):
                    box = [index for row in face[top:top + 3] for index in row[left:left + 3]]
                    groups.append(box)
            units.update(tuple(sorted(group)) for group in groups)

    return tuple(index_by_coordinate), faces, tuple(sorted(units))


def build_model(givens: str, cell_count: int, units: tuple[tuple[int, ...], ...]):
    """Return the model and its variables for a digit string in cell order."""
    if len(givens) != cell_count or any(digit not in "0123456789" for digit in givens):
        raise ValueError(f"Expected {cell_count} digits, with 0 for empty cells")

    cells = cp.intvar(1, 9, shape=cell_count, name="cells")
    model = cp.Model([cp.AllDifferent([cells[index] for index in unit]) for unit in units])
    model += [cells[index] == int(digit) for index, digit in enumerate(givens) if digit != "0"]
    return model, cells


def main() -> None:
    """Solve the embedded puzzle and show the grid on each face."""
    coordinates, faces, units = cube_topology()
    model, cells = build_model(GIVENS, len(coordinates), units)
    if not model.solve():
        raise RuntimeError("No solution found for the embedded example")

    solution = cells.value()
    for name, face in faces.items():
        print(name)
        for row in face:
            print(" ".join(str(solution[index]) for index in row))
        print()


if __name__ == "__main__":
    main()
