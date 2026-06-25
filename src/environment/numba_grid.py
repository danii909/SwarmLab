"""
Funzioni Numba per operazioni sulla griglia.

Tutte le funzioni operano su array NumPy grezzi (np.int8[:, :]) e
restituiscono array/maschere NumPy. Nessuna dipendenza da classi Python.

Codifica celle (da CellType):
    EMPTY     = 0
    WALL      = 1
    WAREHOUSE = 2
    ENTRANCE  = 3
    EXIT      = 4
"""

from __future__ import annotations

import numpy as np
from numba import njit, types
from numba import int8, int32, boolean


# -----------------------------------------------------------------------
# Costanti direzioni (4-connesso: su, giù, sinistra, destra)
# -----------------------------------------------------------------------

DIRECTIONS_NP = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int32)

# -----------------------------------------------------------------------
# Valori CellType come costanti intere per @njit
# -----------------------------------------------------------------------

_EMPTY     = int8(0)
_WALL      = int8(1)
_WAREHOUSE = int8(2)
_ENTRANCE  = int8(3)
_EXIT      = int8(4)


# -----------------------------------------------------------------------
# Costruttori di maschere booleane
# -----------------------------------------------------------------------

@njit(boolean[:, :](int8[:, :]), cache=True)
def build_walkable_mask(grid_data):
    """Maschera True per celle percorribili: EMPTY, ENTRANCE, EXIT."""
    H, W = grid_data.shape
    mask = np.empty((H, W), dtype=np.bool_)
    for r in range(H):
        for c in range(W):
            v = grid_data[r, c]
            mask[r, c] = (v == _EMPTY) or (v == _ENTRANCE) or (v == _EXIT)
    return mask


@njit(boolean[:, :](int8[:, :]), cache=True)
def build_wall_mask(grid_data):
    """Maschera True per celle WALL."""
    H, W = grid_data.shape
    mask = np.empty((H, W), dtype=np.bool_)
    for r in range(H):
        for c in range(W):
            mask[r, c] = grid_data[r, c] == _WALL
    return mask


@njit(boolean[:, :](int8[:, :]), cache=True)
def build_nonwall_mask(grid_data):
    """Maschera True per tutto tranne WALL. Per allow_warehouse=True."""
    H, W = grid_data.shape
    mask = np.empty((H, W), dtype=np.bool_)
    for r in range(H):
        for c in range(W):
            mask[r, c] = grid_data[r, c] != _WALL
    return mask


@njit(boolean[:, :](int8[:, :]), cache=True)
def build_door_mask(grid_data):
    """Maschera True per ENTRANCE e EXIT (porte direzionali)."""
    H, W = grid_data.shape
    mask = np.empty((H, W), dtype=np.bool_)
    for r in range(H):
        for c in range(W):
            v = grid_data[r, c]
            mask[r, c] = (v == _ENTRANCE) or (v == _EXIT)
    return mask


# -----------------------------------------------------------------------
# Query su vicini
# -----------------------------------------------------------------------

@njit(int32[:, :](int8[:, :], int32, int32, boolean[:, :]), cache=True)
def get_walkable_neighbors(grid_data, row, col, traversable_mask):
    """
    Restituisce un array Nx2 (int32) con le coordinate dei vicini
    percorribili della cella (row, col) secondo traversable_mask.
    """
    H, W = grid_data.shape
    # Al massimo 4 vicini
    result = np.empty((4, 2), dtype=np.int32)
    count = int32(0)
    for d in range(4):
        nr = row + DIRECTIONS_NP[d, 0]
        nc = col + DIRECTIONS_NP[d, 1]
        if 0 <= nr < H and 0 <= nc < W:
            if traversable_mask[nr, nc]:
                result[count, 0] = nr
                result[count, 1] = nc
                count += 1
    return result[:count]


# -----------------------------------------------------------------------
# Iteratori celle
# -----------------------------------------------------------------------

@njit(int32[:, :](int8[:, :]), cache=True)
def get_empty_cells(grid_data):
    """Restituisce un array Nx2 (int32) di tutte le celle EMPTY."""
    H, W = grid_data.shape
    # Pre-conta per allocare esattamente
    count = int32(0)
    for r in range(H):
        for c in range(W):
            if grid_data[r, c] == _EMPTY:
                count += 1
    result = np.empty((count, 2), dtype=np.int32)
    idx = int32(0)
    for r in range(H):
        for c in range(W):
            if grid_data[r, c] == _EMPTY:
                result[idx, 0] = r
                result[idx, 1] = c
                idx += 1
    return result


@njit(int32[:, :](int8[:, :]), cache=True)
def get_all_walkable_cells(grid_data):
    """Restituisce un array Nx2 (int32) di tutte le celle walkable
    (EMPTY, ENTRANCE, EXIT)."""
    H, W = grid_data.shape
    count = int32(0)
    for r in range(H):
        for c in range(W):
            v = grid_data[r, c]
            if v == _EMPTY or v == _ENTRANCE or v == _EXIT:
                count += 1
    result = np.empty((count, 2), dtype=np.int32)
    idx = int32(0)
    for r in range(H):
        for c in range(W):
            v = grid_data[r, c]
            if v == _EMPTY or v == _ENTRANCE or v == _EXIT:
                result[idx, 0] = r
                result[idx, 1] = c
                idx += 1
    return result
