"""
Costanti e utilità relative alla griglia dell'ambiente.

La griglia è memorizzata internamente come array NumPy 2D (np.int8).
Le maschere booleane (walkable, wall, nonwall, door) sono pre-computate
all'inizializzazione e riusate da Numba per pathfinding e percezione.
"""

from __future__ import annotations
from enum import IntEnum
from typing import List, Optional, Tuple

import numpy as np

from src.environment.numba_grid import (
    build_walkable_mask,
    build_wall_mask,
    build_nonwall_mask,
    build_door_mask,
    get_walkable_neighbors,
    get_empty_cells,
    get_all_walkable_cells,
)


class CellType(IntEnum):
    EMPTY = 0       # Corridoio libero (percorribile)
    WALL = 1        # Ostacolo / scaffale (non percorribile)
    WAREHOUSE = 2   # Interno magazzino
    ENTRANCE = 3    # Ingresso magazzino (porta verde)
    EXIT = 4        # Uscita magazzino (porta rossa)


# Celle percorribili da un agente
WALKABLE = {CellType.EMPTY, CellType.ENTRANCE, CellType.EXIT}

# Mosse cardinali (riga, colonna)
DIRECTIONS: List[Tuple[int, int]] = [
    (-1,  0),   # su
    ( 1,  0),   # giù
    ( 0, -1),   # sinistra
    ( 0,  1),   # destra
]


class Grid:
    """Wrapper della griglia 2D con utilità di accesso e walkability.

    La griglia è memorizzata come array NumPy int8 e le maschere
    booleane sono pre-computate per l'uso con le funzioni Numba.
    """

    def __init__(self, data: List[List[int]], size: int) -> None:
        self.size: int = size

        # --- Array NumPy come base ---
        self.data_np: np.ndarray = np.array(data, dtype=np.int8)

        # Mantiene self.data come riferimento all'array NumPy
        # (backward-compatibility con eventuale codice che accede per indice)
        self.data = self.data_np

        # --- Maschere pre-computate ---
        self.walkable_mask: np.ndarray = build_walkable_mask(self.data_np)
        self.wall_mask: np.ndarray = build_wall_mask(self.data_np)
        self.nonwall_mask: np.ndarray = build_nonwall_mask(self.data_np)
        self.door_mask: np.ndarray = build_door_mask(self.data_np)

        # --- Cache per celle statiche ---
        self._empty_cells_cache: Optional[List[Tuple[int, int]]] = None
        self._all_walkable_cache: Optional[List[Tuple[int, int]]] = None

    # ------------------------------------------------------------------
    # Accesso celle
    # ------------------------------------------------------------------

    def cell(self, row: int, col: int) -> CellType:
        return CellType(self.data_np[row, col])

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.size and 0 <= col < self.size

    def is_walkable(self, row: int, col: int) -> bool:
        if not self.in_bounds(row, col):
            return False
        return bool(self.walkable_mask[row, col])

    def is_wall(self, row: int, col: int) -> bool:
        if not self.in_bounds(row, col):
            return True
        return bool(self.wall_mask[row, col])

    # ------------------------------------------------------------------
    # Iteratori
    # ------------------------------------------------------------------

    def walkable_neighbors(self, row: int, col: int) -> List[Tuple[int, int]]:
        """Restituisce le coordinate delle celle adiacenti percorribili."""
        arr = get_walkable_neighbors(
            self.data_np, np.int32(row), np.int32(col), self.walkable_mask
        )
        return [(int(arr[i, 0]), int(arr[i, 1])) for i in range(arr.shape[0])]

    def delivery_neighbors(self, row: int, col: int) -> List[Tuple[int, int]]:
        """Celle adiacenti percorribili incluso l'interno magazzino (per consegna/uscita)."""
        arr = get_walkable_neighbors(
            self.data_np, np.int32(row), np.int32(col), self.nonwall_mask
        )
        return [(int(arr[i, 0]), int(arr[i, 1])) for i in range(arr.shape[0])]

    def all_walkable_cells(self) -> List[Tuple[int, int]]:
        if self._all_walkable_cache is None:
            arr = get_all_walkable_cells(self.data_np)
            self._all_walkable_cache = [
                (int(arr[i, 0]), int(arr[i, 1])) for i in range(arr.shape[0])
            ]
        return self._all_walkable_cache

    def empty_cells(self) -> List[Tuple[int, int]]:
        """Restituisce tutte le celle EMPTY (corridoi liberi percorribili)."""
        if self._empty_cells_cache is None:
            arr = get_empty_cells(self.data_np)
            self._empty_cells_cache = [
                (int(arr[i, 0]), int(arr[i, 1])) for i in range(arr.shape[0])
            ]
        return self._empty_cells_cache

    # ------------------------------------------------------------------
    # Rappresentazione
    # ------------------------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover
        return f"Grid(size={self.size})"
