"""
Kernel Numba per percezione visiva (raycasting Bresenham).

Tutte le funzioni sono @njit(nopython=True) e operano su array NumPy grezzi.
La conversione maschera → set Python avviene nei wrapper in sensors.py.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from numba import int32, boolean


# -----------------------------------------------------------------------
# Bresenham ray-casting
# -----------------------------------------------------------------------

@njit(boolean(boolean[:, :], int32, int32, int32, int32), cache=True)
def _bresenham_blocked(wall_mask, r0, c0, r1, c1):
    """
    Controlla se il raggio da (r0,c0) a (r1,c1) è bloccato da un muro
    prima di raggiungere il target. Non controlla la cella di partenza
    né quella di destinazione, solo le celle intermedie.

    Restituisce True se il raggio è bloccato.
    """
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = int32(1) if r0 < r1 else int32(-1)
    sc = int32(1) if c0 < c1 else int32(-1)
    err = dr - dc

    cr = r0
    cc = c0
    while True:
        # Avanza di un passo
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            cr += sr
        if e2 < dr:
            err += dr
            cc += sc

        # Se abbiamo raggiunto il target, il raggio non è bloccato
        if cr == r1 and cc == c1:
            return False

        # Se la cella intermedia è un muro, il raggio è bloccato
        if wall_mask[cr, cc]:
            return True

    # Non raggiungibile, ma per sicurezza
    return False


# -----------------------------------------------------------------------
# Calcolo celle visibili
# -----------------------------------------------------------------------

@njit(boolean[:, :](boolean[:, :], int32, int32, int32), cache=True)
def compute_visible_cells_numba(wall_mask, row, col, radius):
    """
    Calcola la maschera booleana delle celle visibili dall'agente
    in posizione (row, col) con raggio Manhattan dato.

    Usa ray-casting Bresenham per verificare l'occlusione dei muri.

    Parameters
    ----------
    wall_mask : np.bool_[:, :]
        Maschera True dove ci sono muri.
    row, col : int32
        Posizione dell'agente.
    radius : int32
        Raggio di visibilità (distanza Manhattan).

    Returns
    -------
    np.bool_[:, :]
        Maschera H×W con True per le celle visibili.
    """
    H, W = wall_mask.shape
    visible = np.zeros((H, W), dtype=np.bool_)

    # La cella dell'agente è sempre visibile
    visible[row, col] = True

    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            # Filtra per distanza Manhattan
            if abs(dr) + abs(dc) > radius:
                continue
            if dr == 0 and dc == 0:
                continue

            tr = row + dr
            tc = col + dc

            # Bounds check
            if tr < 0 or tr >= H or tc < 0 or tc >= W:
                continue

            # Ray-casting: verifica che nessuna cella intermedia sia un muro
            # Per celle adiacenti (Manhattan dist 1) non c'è nulla da controllare
            if abs(dr) + abs(dc) == 1:
                visible[tr, tc] = True
            else:
                if not _bresenham_blocked(wall_mask, int32(row), int32(col),
                                          int32(tr), int32(tc)):
                    visible[tr, tc] = True

    return visible
