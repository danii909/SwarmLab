from src.agents.strategies.base import ExplorationStrategy
from src.environment.grid import CellType
import random
import numpy as np
from numba import njit
from typing import Optional, Set, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from src.agents.agent import Agent
    from src.environment.environment import Environment
    from src.pathfinding.pathfinder import Pathfinder


@njit(cache=True)
def compute_info_gain_numba(tr: int, tc: int, radius: int, seen_grid: np.ndarray) -> int:
    gain = 0
    size = seen_grid.shape[0]
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if abs(dr) + abs(dc) > radius:
                continue
            nr, nc = tr + dr, tc + dc
            if 0 <= nr < size and 0 <= nc < size:
                if not seen_grid[nr, nc]:
                    gain += 1
    return gain


class GreedyStrategy(ExplorationStrategy):
    """Esplorazione orientata al guadagno informativo con bias warehouse."""

    def __init__(self) -> None:
        super().__init__()
        self._current_targets: dict[int, Tuple[int, int]] = {}

    def next_move(self, agent: 'Agent', env: 'Environment', pathfinder: 'Pathfinder', occupied: Set[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        # 1) Regole universali: se trasporto consegno, se vedo un pacco vado al pacco.
        move = self._priority_move(agent, env, pathfinder, occupied)
        if move:
            return move

        # 2) Target di esplorazione: celle di copertura (unseen/stale/patrol).
        # nearest_wh e' usato come tie-break per favorire zone utili alla logistica.
        nearest_wh = self._nearest_known_warehouse(agent, env)
        targets = self._coverage_targets(agent, env)

        if targets:
            # Pre-filtra i 20 target più vicini per risparmiare tempo (O(N) -> O(1))
            best_targets = sorted(targets, key=lambda p: abs(p[0] - agent.row) + abs(p[1] - agent.col))[:20]

            curr_target = self._current_targets.get(agent.id)

            def score_target(p: Tuple[int, int]) -> float:
                base_score = (
                    abs(p[0] - agent.row) + abs(p[1] - agent.col) 
                    + (abs(p[0] - nearest_wh[0]) + abs(p[1] - nearest_wh[1]) if nearest_wh else 0) 
                    - self._information_gain(p, agent)
                )
                # Isteresi (Target Persistence): forte bonus al target già scelto
                # per evitare che oscillazioni di punteggio +/- 1 causino loop di movimento
                if p == curr_target:
                    return base_score - 20.0
                return base_score + ((p[0] * 73 + p[1] * 199 + agent.random_offset) % 100000) * 0.00001

            best = min(best_targets, key=score_target)
            self._current_targets[agent.id] = best

            step = pathfinder.next_step(agent.pos, best, occupied - {agent.pos})
            if step:
                return step

        # 3) Se non ho un buon target, provo a riavvicinarmi a un altro agente
        # per aumentare chance di comunicazione/scambio mappa.
        if agent.known_agents:
            nearest_agent_pos = min((pos for pos, _tick in agent.known_agents.values()), key=lambda p: abs(p[0] - agent.row) + abs(p[1] - agent.col))
            if abs(nearest_agent_pos[0] - agent.row) + abs(nearest_agent_pos[1] - agent.col) > agent.comm_radius:
                step = pathfinder.next_step(agent.pos, nearest_agent_pos, occupied - {agent.pos})
                if step:
                    return step

        # 4) Fallback robusto: random walk tra vicini liberi (anti-stallo).
        neighbors = env.grid.walkable_neighbors(agent.row, agent.col)
        free = [n for n in neighbors if n not in occupied]
        return random.choice(free) if free else (random.choice(neighbors) if neighbors else None)

    def _nearest_known_warehouse(self, agent: 'Agent', env: 'Environment') -> Optional[Tuple[int, int]]:
        """Usa i magazzini noti dall'ambiente per il tie-break, molto più veloce."""
        entrances = [wh.entrance for wh in env.warehouses]
        if not entrances:
            return None
        return min(entrances, key=lambda p: abs(p[0] - agent.row) + abs(p[1] - agent.col))

    def _information_gain(self, target: Tuple[int, int], agent: 'Agent') -> int:
        """Conta quante celle non viste ricadono nel raggio visivo se andassi su target."""
        if hasattr(agent, "seen_grid"):
            return compute_info_gain_numba(target[0], target[1], agent.visibility_radius, agent.seen_grid)
        
        radius = agent.visibility_radius
        tr, tc = target
        gain = 0
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if abs(dr) + abs(dc) > radius:
                    continue
                nr, nc = tr + dr, tc + dc
                if (nr, nc) not in agent.seen_cells:
                    gain += 1
        return gain
