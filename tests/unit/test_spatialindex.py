from __future__ import annotations

import random

import pytest

from skerry6.geometry.spatialindex import BruteForceBoxIndex, GridBoxIndex
from skerry6.utils.errors import InputValidationError, ResourceLimitError


def _random_boxes(seed: int, count: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    rng = random.Random(seed)
    items = []
    for item_id in range(count):
        x = rng.uniform(-50.0, 200.0)
        y = rng.uniform(-50.0, 200.0)
        width = rng.uniform(0.5, 40.0)
        height = rng.uniform(0.5, 40.0)
        items.append((item_id, (x, y, x + width, y + height)))
    return items


def test_grid_candidates_match_brute_force():
    items = _random_boxes(7, 120)
    brute = BruteForceBoxIndex()
    grid = GridBoxIndex(cell_size=16.0)
    for item_id, box in items:
        brute.add(item_id, box)
        grid.add(item_id, box)
    assert len(grid) == len(brute) == 120
    rng = random.Random(11)
    for _ in range(60):
        x = rng.uniform(-60.0, 220.0)
        y = rng.uniform(-60.0, 220.0)
        query = (x, y, x + rng.uniform(0.5, 50.0), y + rng.uniform(0.5, 50.0))
        for expansion in (0.0, 2.5):
            assert grid.query(query, expansion=expansion) == brute.query(query, expansion=expansion)


def test_duplicate_geometry_removal_and_edge_cases():
    grid = GridBoxIndex(cell_size=10.0)
    grid.add(1, (0.0, 0.0, 5.0, 5.0))
    grid.add(2, (0.0, 0.0, 5.0, 5.0))
    assert grid.query((0.0, 0.0, 5.0, 5.0)) == [1, 2]
    grid.remove(1)
    assert grid.query((0.0, 0.0, 5.0, 5.0)) == [2]
    grid.remove(2)
    assert len(grid) == 0
    assert grid.query((0.0, 0.0, 5.0, 5.0)) == []
    with pytest.raises(KeyError):
        grid.remove(2)
    grid.add(3, (0.0, 0.0, 5.0, 5.0))
    with pytest.raises(InputValidationError):
        grid.add(3, (0.0, 0.0, 5.0, 5.0))
    with pytest.raises(InputValidationError):
        grid.add(4, (5.0, 0.0, 5.0, 5.0))
    with pytest.raises(InputValidationError):
        grid.query((0.0, 0.0, 5.0, 5.0), expansion=-1.0)
    with pytest.raises(InputValidationError):
        GridBoxIndex(cell_size=0.0)


def test_grid_cell_limit_is_enforced():
    grid = GridBoxIndex(cell_size=1.0, max_query_cells=4)
    with pytest.raises(ResourceLimitError):
        grid.add(1, (0.0, 0.0, 10.0, 10.0))
