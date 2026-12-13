"""Small exact elimination routines, used only after a numerical proposal."""

from fractions import Fraction as F


def independent_indices(vectors):
    basis, selected = [], []
    for index, original in enumerate(vectors):
        row = list(map(F, original))
        for pivot, normalized in basis:
            factor = row[pivot]
            if factor:
                row = [a - factor * b for a, b in zip(row, normalized)]
        pivot = next((i for i, value in enumerate(row) if value), None)
        if pivot is not None:
            value = row[pivot]
            basis.append((pivot, [entry / value for entry in row]))
            selected.append(index)
    return selected


def solve_square(matrix, rhs):
    n = len(rhs)
    if len(matrix) != n or any(len(row) != n for row in matrix):
        raise ValueError("expected square matrix")
    rows = [list(map(F, row)) + [F(value)] for row, value in zip(matrix, rhs)]
    for column in range(n):
        pivot = next((r for r in range(column, n) if rows[r][column]), None)
        if pivot is None:
            raise ValueError("singular exact system")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        scale = rows[column][column]
        rows[column] = [entry / scale for entry in rows[column]]
        for r in range(n):
            if r != column and rows[r][column]:
                factor = rows[r][column]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[column])]
    return tuple(row[-1] for row in rows)
