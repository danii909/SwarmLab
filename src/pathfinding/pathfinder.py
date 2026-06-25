"""
Algoritmi di pathfinding sulla griglia.

Le funzioni bfs() e astar() sono wrapper Python che delegano il calcolo
pesante ai kernel Numba in numba_pathfinding.py, convertendo i parametri
OOP (Grid, set) in array NumPy grezzi.

La classe Pathfinder è una piccola facade che mantiene le maschere
pre-computate per evitare riallocazioni.
"""

from __future__ import annotations

from typing import List, Optional, Set, Tuple

import numpy as np

from src.environment.grid import Grid, CellType
from src.pathfinding.numba_pathfinding import astar_numba, bfs_numba


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _build_blocked_mask(
    grid_size: int,
    blocked: Optional[Set[Tuple[int, int]]],
) -> np.ndarray:
    """Costruisce una maschera booleana H×W dalle posizioni bloccate."""
    mask = np.zeros((grid_size, grid_size), dtype=np.bool_)
    if blocked:
        for r, c in blocked:
            mask[r, c] = True
    return mask


def bfs(
    grid: Grid,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    blocked: Optional[set] = None,
    allow_warehouse: bool = False,
) -> Optional[List[Tuple[int, int]]]:
    """
    BFS sulla griglia. Restituisce il percorso [start, ..., goal] oppure None.

    Parameters
    ----------
    grid            : Grid
    start           : (row, col) di partenza
    goal            : (row, col) di destinazione
    blocked         : celle aggiuntive da considerare non percorribili
    allow_warehouse : se True usa delivery_neighbors (include celle WAREHOUSE)
    """
    # Scegli la maschera di attraversamento
    traversable_mask = grid.nonwall_mask if allow_warehouse else grid.walkable_mask
    blocked_mask = _build_blocked_mask(grid.size, blocked)
    filter_doors = not allow_warehouse

    path_arr = bfs_numba(
        np.int32(start[0]), np.int32(start[1]),
        np.int32(goal[0]), np.int32(goal[1]),
        traversable_mask,
        blocked_mask,
        grid.door_mask,
        filter_doors,
    )

    if path_arr.shape[0] == 0:
        return None

    return [(int(path_arr[i, 0]), int(path_arr[i, 1])) for i in range(path_arr.shape[0])]


def astar(
    grid: Grid,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    blocked: Optional[set] = None,
    allow_warehouse: bool = False,
) -> Optional[List[Tuple[int, int]]]:
    """
    A* sulla griglia con euristica Manhattan.
    Restituisce il percorso [start, ..., goal] oppure None.
    """
    traversable_mask = grid.nonwall_mask if allow_warehouse else grid.walkable_mask
    blocked_mask = _build_blocked_mask(grid.size, blocked)
    filter_doors = not allow_warehouse

    path_arr = astar_numba(
        np.int32(start[0]), np.int32(start[1]),
        np.int32(goal[0]), np.int32(goal[1]),
        traversable_mask,
        blocked_mask,
        grid.door_mask,
        filter_doors,
    )

    if path_arr.shape[0] == 0:
        return None

    return [(int(path_arr[i, 0]), int(path_arr[i, 1])) for i in range(path_arr.shape[0])]


class Pathfinder:
    """Piccola facade che mantiene in cache i percorsi recenti."""

    def __init__(self, grid: Grid, use_astar: bool = True) -> None:
        self.grid = grid
        self._fn = astar if use_astar else bfs

    def find_path(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        blocked: Optional[set] = None,
        allow_warehouse: bool = False,
    ) -> Optional[List[Tuple[int, int]]]:
        return self._fn(self.grid, start, goal, blocked, allow_warehouse)

    def next_step(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        blocked: Optional[set] = None,
        allow_warehouse: bool = False,
    ) -> Optional[Tuple[int, int]]:
        """Restituisce solo il prossimo passo verso goal, oppure None.

        Se il percorso è bloccato da altri agenti, ritenta ignorandoli come
        ostacoli: il conflitto viene poi risolto da _apply_moves (deadlock
        testa-a-testa → swap; coda → scorrimento).
        """
        path = self.find_path(start, goal, blocked, allow_warehouse)
        if path and len(path) > 1:
            return path[1]
        # Fallback: ricalcola ignorando gli agenti (solo muri come ostacoli)
        if blocked:
            path = self.find_path(start, goal, blocked=None, allow_warehouse=allow_warehouse)
            if path and len(path) > 1:
                return path[1]
        return None
