from src.agents.strategies.base import ExplorationStrategy
from src.environment.grid import CellType
import random
from typing import List, Optional, Set, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from src.agents.agent import Agent
    from src.environment.environment import Environment
    from src.pathfinding.pathfinder import Pathfinder


class RepulsionStrategy(ExplorationStrategy):
    def __init__(self) -> None:
        super().__init__()

    def next_move(self, agent: 'Agent', env: 'Environment', pathfinder: 'Pathfinder', occupied: Set[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        move = self._priority_move(agent, env, pathfinder, occupied)
        if move:
            return move

        known_positions: List[Tuple[int, int]] = [pos for pos, _tick in agent.known_agents.values()]

        targets = self._coverage_targets(agent, env)
        if not targets:
            neighbors = env.grid.walkable_neighbors(agent.row, agent.col)
            free = [n for n in neighbors if n not in occupied]
            return random.choice(free) if free else (random.choice(neighbors) if neighbors else None)

        def repulsion_penalty(p: Tuple[int, int]) -> float:
            if not known_positions:
                return 0.0
            return -sum(abs(p[0] - k[0]) + abs(p[1] - k[1]) for k in known_positions) / len(known_positions)

        best_targets = sorted(targets, key=lambda p: abs(p[0] - agent.row) + abs(p[1] - agent.col))[:20]

        best = min(
            best_targets,
            key=lambda p: abs(p[0] - agent.row) + abs(p[1] - agent.col) + repulsion_penalty(p) + ((p[0] * 73 + p[1] * 199 + getattr(agent, 'random_offset', 0)) % 100000) * 0.00001,
        )
        return pathfinder.next_step(agent.pos, best, occupied - {agent.pos})

    def _score(self, frontier: Tuple[int, int], agent: 'Agent', known_positions: List[Tuple[int, int]]) -> float:
        if known_positions:
            isolation = sum(abs(frontier[0] - p[0]) + abs(frontier[1] - p[1]) for p in known_positions) / len(known_positions)
        else:
            isolation = 0.0

        travel = abs(frontier[0] - agent.row) + abs(frontier[1] - agent.col)
        return isolation - travel
