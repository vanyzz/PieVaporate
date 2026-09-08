"""Геометрические утилиты на scipy.cKDTree.

Все функции принимают координаты в ЛЮБЫХ согласованных единицах
(cutoff в тех же единицах, что и координаты).
"""

import numpy as np
from scipy.spatial import cKDTree


def coordination_numbers(coords, cutoff):
    """CN каждого атома: число соседей строго в пределах cutoff (сам атом не в счёт)."""
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    tree = cKDTree(coords)
    counts = tree.query_ball_point(coords, r=cutoff, return_length=True,
                                   workers=-1)
    return np.asarray(counts, dtype=np.int64) - 1


def within_distance_of(coords, center_coords, distance):
    """Маска точек coords, лежащих не дальше distance от любой из center_coords."""
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    center_coords = np.ascontiguousarray(center_coords, dtype=np.float64)
    if len(center_coords) == 0:
        return np.zeros(len(coords), dtype=bool)
    tree = cKDTree(center_coords)
    dist, _ = tree.query(coords, k=1, distance_upper_bound=distance, workers=-1)
    return np.isfinite(dist)


def match_points(reference_coords, query_coords):
    """Для каждой точки query — индекс ближайшей точки reference и расстояние."""
    reference_coords = np.ascontiguousarray(reference_coords, dtype=np.float64)
    query_coords = np.ascontiguousarray(query_coords, dtype=np.float64)
    tree = cKDTree(reference_coords)
    dist, idx = tree.query(query_coords, k=1, workers=-1)
    return np.asarray(idx, dtype=np.int64), np.asarray(dist, dtype=np.float64)
