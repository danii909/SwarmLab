"""
Kernel Numba per A* e BFS su griglia.

Tutte le funzioni sono @njit(nopython=True) e operano su array NumPy grezzi.
Nessun uso di dict, set, deque o liste di tuple Python.

Strutture dati interne:
  - g_score:  np.int32[:, :]  inizializzato a MAX_INT32
  - came_from_r/c: np.int32[:, :] inizializzato a -1
  - visited:  np.bool_[:, :]
  - Min-heap: 4 array paralleli (f, g, row, col) con sift-up / sift-down
  - BFS queue: array circolare con head/tail
"""

from __future__ import annotations

import numpy as np
from numba import njit
from numba import int32, boolean


# -----------------------------------------------------------------------
# Costanti
# -----------------------------------------------------------------------

_MAX_INT32 = int32(2147483647)

# Direzioni cardinali (su, giù, sinistra, destra)
_DR = np.array([-1, 1, 0, 0], dtype=np.int32)
_DC = np.array([0, 0, -1, 1], dtype=np.int32)

# Costanti CellType
_ENTRANCE = int32(3)
_EXIT = int32(4)


# -----------------------------------------------------------------------
# Min-Heap array-based per A* (nopython-compatibile)
# -----------------------------------------------------------------------

@njit(inline="always")
def _heap_push(heap_f, heap_g, heap_r, heap_c, size, f, g, r, c):
    """Inserisce un elemento nell'heap con sift-up."""
    idx = size
    heap_f[idx] = f
    heap_g[idx] = g
    heap_r[idx] = r
    heap_c[idx] = c
    # Sift-up
    while idx > 0:
        parent = (idx - 1) >> 1
        # Confronto: f minore vince; a parità di f, g maggiore vince (più vicino al goal)
        if heap_f[parent] > heap_f[idx] or (
            heap_f[parent] == heap_f[idx] and heap_g[parent] < heap_g[idx]
        ):
            # Swap tutti e 4 gli array
            heap_f[parent], heap_f[idx] = heap_f[idx], heap_f[parent]
            heap_g[parent], heap_g[idx] = heap_g[idx], heap_g[parent]
            heap_r[parent], heap_r[idx] = heap_r[idx], heap_r[parent]
            heap_c[parent], heap_c[idx] = heap_c[idx], heap_c[parent]
            idx = parent
        else:
            break
    return size + 1


@njit(inline="always")
def _heap_pop(heap_f, heap_g, heap_r, heap_c, size):
    """Estrae il minimo dall'heap con sift-down. Restituisce (f, g, r, c, new_size)."""
    f_out = heap_f[0]
    g_out = heap_g[0]
    r_out = heap_r[0]
    c_out = heap_c[0]

    size -= 1
    # Sposta l'ultimo elemento in cima
    heap_f[0] = heap_f[size]
    heap_g[0] = heap_g[size]
    heap_r[0] = heap_r[size]
    heap_c[0] = heap_c[size]

    # Sift-down
    idx = int32(0)
    while True:
        left = 2 * idx + 1
        right = 2 * idx + 2
        smallest = idx

        if left < size:
            if heap_f[left] < heap_f[smallest] or (
                heap_f[left] == heap_f[smallest]
                and heap_g[left] > heap_g[smallest]
            ):
                smallest = left

        if right < size:
            if heap_f[right] < heap_f[smallest] or (
                heap_f[right] == heap_f[smallest]
                and heap_g[right] > heap_g[smallest]
            ):
                smallest = right

        if smallest != idx:
            heap_f[idx], heap_f[smallest] = heap_f[smallest], heap_f[idx]
            heap_g[idx], heap_g[smallest] = heap_g[smallest], heap_g[idx]
            heap_r[idx], heap_r[smallest] = heap_r[smallest], heap_r[idx]
            heap_c[idx], heap_c[smallest] = heap_c[smallest], heap_c[idx]
            idx = smallest
        else:
            break

    return f_out, g_out, r_out, c_out, size


# -----------------------------------------------------------------------
# A* con euristica Manhattan
# -----------------------------------------------------------------------

@njit(int32[:, :](
    int32, int32, int32, int32,
    boolean[:, :], boolean[:, :], boolean[:, :], boolean
), fastmath=True, cache=True)
def astar_numba(
    start_r, start_c,
    goal_r, goal_c,
    traversable_mask,
    blocked_mask,
    door_mask,
    filter_doors,
):
    """
    A* su griglia con euristica Manhattan.

    Parameters
    ----------
    start_r, start_c : int32
        Coordinate di partenza.
    goal_r, goal_c : int32
        Coordinate di destinazione.
    traversable_mask : np.bool_[:, :]
        Maschera delle celle percorribili (walkable o nonwall).
    blocked_mask : np.bool_[:, :]
        Maschera delle celle bloccate dinamicamente (es. agenti).
    door_mask : np.bool_[:, :]
        Maschera ENTRANCE/EXIT (filtro direzionale).
    filter_doors : bool
        Se True, le porte sono percorribili solo come destinazione finale.

    Returns
    -------
    np.int32[:, :]
        Percorso come array Nx2 [start, ..., goal].
        Array vuoto (0, 2) se nessun percorso trovato.
    """
    H, W = traversable_mask.shape

    # Caso banale: start == goal
    if start_r == goal_r and start_c == goal_c:
        path = np.empty((1, 2), dtype=np.int32)
        path[0, 0] = start_r
        path[0, 1] = start_c
        return path

    # Strutture dati
    capacity = H * W
    g_score = np.full((H, W), _MAX_INT32, dtype=np.int32)
    came_from_r = np.full((H, W), int32(-1), dtype=np.int32)
    came_from_c = np.full((H, W), int32(-1), dtype=np.int32)

    # Heap arrays
    heap_f = np.empty(capacity, dtype=np.int32)
    heap_g = np.empty(capacity, dtype=np.int32)
    heap_r = np.empty(capacity, dtype=np.int32)
    heap_c = np.empty(capacity, dtype=np.int32)
    heap_size = int32(0)

    # Inizializza start
    g_score[start_r, start_c] = int32(0)
    h0 = abs(start_r - goal_r) + abs(start_c - goal_c)
    heap_size = _heap_push(heap_f, heap_g, heap_r, heap_c, heap_size,
                           int32(h0), int32(0), start_r, start_c)

    found = False

    while heap_size > 0:
        _f, cur_g, cur_r, cur_c, heap_size = _heap_pop(
            heap_f, heap_g, heap_r, heap_c, heap_size
        )

        # Goal raggiunto
        if cur_r == goal_r and cur_c == goal_c:
            found = True
            break

        # Skip se abbiamo già trovato un percorso migliore per questa cella
        if cur_g > g_score[cur_r, cur_c]:
            continue

        # Esplora i 4 vicini
        for d in range(4):
            nr = cur_r + _DR[d]
            nc = cur_c + _DC[d]

            # Bounds check
            if nr < 0 or nr >= H or nc < 0 or nc >= W:
                continue

            # La cella non è percorribile
            if not traversable_mask[nr, nc]:
                continue

            # Bloccata dinamicamente (e non è il goal)
            if blocked_mask[nr, nc] and not (nr == goal_r and nc == goal_c):
                continue

            # Filtro porte: le porte sono percorribili solo come goal
            if filter_doors and door_mask[nr, nc] and not (nr == goal_r and nc == goal_c):
                continue

            tentative_g = cur_g + int32(1)
            if tentative_g < g_score[nr, nc]:
                g_score[nr, nc] = tentative_g
                came_from_r[nr, nc] = cur_r
                came_from_c[nr, nc] = cur_c
                f_val = tentative_g + abs(nr - goal_r) + abs(nc - goal_c)
                heap_size = _heap_push(
                    heap_f, heap_g, heap_r, heap_c, heap_size,
                    int32(f_val), tentative_g, int32(nr), int32(nc),
                )

    if not found:
        return np.empty((0, 2), dtype=np.int32)

    # Ricostruzione percorso
    # Prima contiamo la lunghezza
    path_len = int32(1)
    pr, pc = goal_r, goal_c
    while not (pr == start_r and pc == start_c):
        pr2 = came_from_r[pr, pc]
        pc2 = came_from_c[pr, pc]
        pr = pr2
        pc = pc2
        path_len += 1

    # Poi costruiamo il percorso al contrario e lo invertiamo
    path = np.empty((path_len, 2), dtype=np.int32)
    idx = path_len - 1
    pr, pc = goal_r, goal_c
    path[idx, 0] = pr
    path[idx, 1] = pc
    while not (pr == start_r and pc == start_c):
        idx -= 1
        pr2 = came_from_r[pr, pc]
        pc2 = came_from_c[pr, pc]
        pr = pr2
        pc = pc2
        path[idx, 0] = pr
        path[idx, 1] = pc

    return path


# -----------------------------------------------------------------------
# BFS
# -----------------------------------------------------------------------

@njit(int32[:, :](
    int32, int32, int32, int32,
    boolean[:, :], boolean[:, :], boolean[:, :], boolean
), cache=True)
def bfs_numba(
    start_r, start_c,
    goal_r, goal_c,
    traversable_mask,
    blocked_mask,
    door_mask,
    filter_doors,
):
    """
    BFS su griglia. Identica firma ad astar_numba.

    Returns
    -------
    np.int32[:, :]
        Percorso come array Nx2 [start, ..., goal].
        Array vuoto (0, 2) se nessun percorso trovato.
    """
    H, W = traversable_mask.shape

    # Caso banale
    if start_r == goal_r and start_c == goal_c:
        path = np.empty((1, 2), dtype=np.int32)
        path[0, 0] = start_r
        path[0, 1] = start_c
        return path

    # Strutture dati
    capacity = H * W
    visited = np.zeros((H, W), dtype=np.bool_)
    came_from_r = np.full((H, W), int32(-1), dtype=np.int32)
    came_from_c = np.full((H, W), int32(-1), dtype=np.int32)

    # Coda circolare (array pre-allocato)
    queue_r = np.empty(capacity, dtype=np.int32)
    queue_c = np.empty(capacity, dtype=np.int32)
    head = int32(0)
    tail = int32(0)

    # Inserisci start
    queue_r[tail] = start_r
    queue_c[tail] = start_c
    tail += 1
    visited[start_r, start_c] = True

    found = False

    while head < tail:
        cur_r = queue_r[head]
        cur_c = queue_c[head]
        head += 1

        for d in range(4):
            nr = cur_r + _DR[d]
            nc = cur_c + _DC[d]

            if nr < 0 or nr >= H or nc < 0 or nc >= W:
                continue

            if visited[nr, nc]:
                continue

            if not traversable_mask[nr, nc]:
                continue

            # Bloccata dinamicamente (e non è il goal)
            if blocked_mask[nr, nc] and not (nr == goal_r and nc == goal_c):
                continue

            # Filtro porte
            if filter_doors and door_mask[nr, nc] and not (nr == goal_r and nc == goal_c):
                continue

            visited[nr, nc] = True
            came_from_r[nr, nc] = cur_r
            came_from_c[nr, nc] = cur_c

            # Goal raggiunto
            if nr == goal_r and nc == goal_c:
                found = True
                break

            queue_r[tail] = int32(nr)
            queue_c[tail] = int32(nc)
            tail += 1

        if found:
            break

    if not found:
        return np.empty((0, 2), dtype=np.int32)

    # Ricostruzione percorso
    path_len = int32(1)
    pr, pc = goal_r, goal_c
    while not (pr == start_r and pc == start_c):
        pr2 = came_from_r[pr, pc]
        pc2 = came_from_c[pr, pc]
        pr = pr2
        pc = pc2
        path_len += 1

    path = np.empty((path_len, 2), dtype=np.int32)
    idx = path_len - 1
    pr, pc = goal_r, goal_c
    path[idx, 0] = pr
    path[idx, 1] = pc
    while not (pr == start_r and pc == start_c):
        idx -= 1
        pr2 = came_from_r[pr, pc]
        pc2 = came_from_c[pr, pc]
        pr = pr2
        pc = pc2
        path[idx, 0] = pr
        path[idx, 1] = pc

    return path
