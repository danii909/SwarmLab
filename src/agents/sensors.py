"""
Sensori dell'agente: visibilità e comunicazione.

Visibilità
----------
Raggio configurabile (1-3 celle, distanza Manhattan).
L'occlusione è modellata con ray-casting semplice:
una cella è visibile solo se il segmento diretto con il centro
non attraversa muri.

Il calcolo pesante è delegato al kernel Numba in numba_sensors.py.
La conversione maschera → set Python avviene qui nel wrapper.

Comunicazione
-------------
Due agenti possono comunicare se la distanza Manhattan tra
le loro posizioni è ≤ raggio di comunicazione.
"""

from __future__ import annotations

from typing import Set, Tuple

import numpy as np

from src.environment.grid import Grid
from src.agents.numba_sensors import compute_visible_cells_numba


def compute_visible_cells(
    grid: Grid,
    row: int,
    col: int,
    radius: int,
) -> Set[Tuple[int, int]]:
    """
    Restituisce l'insieme delle celle visibili dall'agente in (row, col)
    con il raggio specificato, considerando l'occlusione dei muri.

    Delega il calcolo al kernel Numba e converte la maschera risultante
    in un set Python per compatibilità con il resto del codice.
    """
    visible_mask = compute_visible_cells_numba(
        grid.wall_mask,
        np.int32(row),
        np.int32(col),
        np.int32(radius),
    )

    # Conversione maschera booleana → set di tuple
    # np.argwhere restituisce un array Nx2 di coordinate True
    coords = np.argwhere(visible_mask)
    return {(int(coords[i, 0]), int(coords[i, 1])) for i in range(coords.shape[0])}


def can_communicate(
    pos_a: Tuple[int, int],
    pos_b: Tuple[int, int],
    comm_radius: int,
) -> bool:
    """True se i due agenti sono entro il raggio di comunicazione."""
    return abs(pos_a[0] - pos_b[0]) + abs(pos_a[1] - pos_b[1]) <= comm_radius
