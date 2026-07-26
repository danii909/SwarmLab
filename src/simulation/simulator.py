"""
Loop principale della simulazione.

Ad ogni tick:
  1. Ogni agente percepisce l'ambiente (aggiorna mappa locale)
  2. Gli agenti comunicano tra loro se entro raggio
  3. Ogni agente decide la prossima mossa
  4. Le mosse vengono applicate (con gestione collisioni)
  5. Gli agenti raccolgono/consegnano oggetti
  6. Le metriche vengono aggiornate
  7. Si verifica la condizione di terminazione
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Set, Tuple, TYPE_CHECKING

from src.environment.environment import Environment
from src.environment.grid import CellType
from src.agents.agent import Agent, AgentState
from src.agents.strategies.frontier import FrontierStrategy
from src.agents.strategies.Repulsion import RepulsionStrategy
from src.agents.strategies.sector import SectorStrategy
from src.agents.strategies.greedy import GreedyStrategy
from src.communication.protocol import communicate_agents
from src.pathfinding.pathfinder import Pathfinder
from src.simulation.metrics import Metrics


# ---------------------------------------------------------------------------
# Factory agenti di default
# ---------------------------------------------------------------------------

def _create_default_agents(num_agents: int = 5) -> List[Agent]:
    """Crea 5 agenti, uno per strategia, con raggio visibilità variato."""
    strategies = [
        FrontierStrategy(),
        RepulsionStrategy(),
        SectorStrategy(num_agents=num_agents),
        GreedyStrategy(),
    ]
    agents = []
    for i in range(num_agents):
        strategy = strategies[i % len(strategies)]
        # Raggio di visibilità varia tra 1 e 3
        vis_radius = 1 + (i % 3)
        agents.append(Agent(agent_id=i, strategy=strategy, visibility_radius=vis_radius))
    return agents


# ---------------------------------------------------------------------------
# Simulatore
# ---------------------------------------------------------------------------

class Simulator:
    """
    Coordina l'esecuzione della simulazione multi-agente.

    Parameters
    ----------
    env        : Environment      — ambiente già caricato da JSON
    agents     : List[Agent]      — se None, vengono creati 5 agenti di default
    max_ticks  : int              — numero massimo di tick (default 500)
    seed       : int | None       — seed per la riproducibilità
    verbose    : bool             — stampa log a schermo
    log_every  : int              — ogni quanti tick salvare snapshot nelle metriche
    visualizer : BaseVisualizer | None — se fornito, chiama update() ad ogni tick
    """

    def __init__(
        self,
        env: Environment,
        agents: Optional[List[Agent]] = None,
        max_ticks: int = 500,
        seed: Optional[int] = None,
        verbose: bool = True,
        log_every: int = 10,
        visualizer=None,
    ) -> None:
        if seed is not None:
            random.seed(seed)

        self.env = env
        self.agents: List[Agent] = agents or _create_default_agents()
        for agent in self.agents:
            agent.random_offset = random.randint(0, 1000000)
        self.max_ticks = max_ticks
        self.verbose = verbose
        self.log_every = log_every
        self.visualizer = visualizer

        self.pathfinder = Pathfinder(env.grid)
        self.metrics = Metrics()
        self.metrics.initialize(
            self.agents,
            env.total_objects,
            empty_cells=set(env.grid.empty_cells()),
        )

        self._tick: int = 0
        self._agent_pickup_tick: Dict[int, int] = {}

    # ------------------------------------------------------------------
    # Esecuzione
    # ------------------------------------------------------------------

    def run(self) -> Metrics:
        """Esegue la simulazione completa. Restituisce le metriche finali."""
        if self.verbose:
            print(f"Avvio simulazione | agenti={len(self.agents)} "
                  f"| oggetti={self.env.total_objects} "
                  f"| max_tick={self.max_ticks}")

        # Inizializza visualizzatore (se presente)
        if self.visualizer is not None:
            self.visualizer.setup(self.env, self.agents)

        try:
            while self._tick < self.max_ticks:
                self._tick += 1
                self.env.advance_tick()

                # 0. Spawn sequenziale agenti (Fase 0)
                # Spawna il prossimo agente in (0, 0) se la cella è libera
                spawn_pos = (0, 0)
                is_spawn_clear = not any(a.is_active and a.pos == spawn_pos for a in self.agents)
                if is_spawn_clear:
                    for agent in self.agents:
                        if agent.state == AgentState.UNSPAWNED:
                            agent.state = AgentState.EXPLORING
                            agent.row, agent.col = spawn_pos
                            agent._just_spawned = True
                            break

                # 1. Percezione
                visible_by_agent: Dict[int, Set[Tuple[int, int]]] = {}
                for agent in self.agents:
                    if agent.is_active:
                        visible_by_agent[agent.id] = agent.perceive(self.env)

                # 1b. Aggiorna known_agents con agenti realmente visibili
                for agent in self.agents:
                    if not agent.is_active:
                        continue
                    visible = visible_by_agent.get(agent.id, set())
                    for other in self.agents:
                        if other.id == agent.id or not other.is_active:
                            continue
                        if other.pos in visible:
                            agent.known_agents[other.id] = (other.pos, self._tick)

                # 2. Comunicazione (propaga anche known_agents transitivamente)
                communicating_pairs = communicate_agents(self.agents)

                # 3. Pianificazione mosse (Fase 1: Dichiarazione)
                for agent in self.agents:
                    if getattr(agent, "_just_spawned", False):
                        agent.intended_move = None
                    else:
                        agent.declare_intent(self.env, self.pathfinder)

                # Raccogli statistiche richieste di movimento
                move_requests = sum(1 for a in self.agents if a.is_active and a.intended_move is not None)

                # 4. Validazione mosse (Fase 2: Negoziazione Sola-Lettura)
                # Limite di 2 passate con ordine casuale per evitare
                # cascate di annullamento che paralizzano lo sciame
                agents_dict = {a.id: a for a in self.agents}
                for _round in range(2):
                    changed = False
                    active_agents = [a for a in self.agents
                                     if a.is_active and a.intended_move is not None]
                    random.shuffle(active_agents)
                    for agent in active_agents:
                        prev = agent.intended_move
                        agent.validate_intent(agents_dict)
                        if agent.intended_move is None and prev is not None:
                            changed = True
                    if not changed:
                        break

                # Raccogli statistiche esecuzioni e conflitti
                moves_executed = sum(1 for a in self.agents if a.is_active and a.intended_move is not None)
                conflicts = move_requests - moves_executed

                # 4b. Applica mosse (Fase 3: Esecuzione/Commit)
                for agent in self.agents:
                    if agent.is_active and agent.intended_move is not None:
                        agent.move_to(*agent.intended_move)

                move_stats = {
                    "move_requests": move_requests,
                    "moves_executed": moves_executed,
                    "conflicts": conflicts,
                }

                # 5. Raccolta / consegna oggetti
                for agent in self.agents:
                    if not agent.is_active:
                        continue
                    if agent.state == AgentState.EXITING_WAREHOUSE:
                        # Agente ha consegnato, sta uscendo: quando raggiunge EXIT
                        # torna in esplorazione
                        if self.env.grid.cell(agent.row, agent.col) == CellType.EXIT:
                            agent.state = AgentState.EXPLORING
                    elif not agent.carrying_object:
                        picked = agent.pick_up(self.env)
                        if picked and agent.id not in self._agent_pickup_tick:
                            self._agent_pickup_tick[agent.id] = self._tick
                    else:
                        delivered = agent.deliver(self.env)
                        if delivered:
                            start_tick = self._agent_pickup_tick.pop(agent.id, self._tick)
                            self.metrics.record_delivery_trip_time(self._tick - start_tick)

                # 6. Visualizzazione (se attiva)
                if self.visualizer is not None:
                    should_continue = self.visualizer.update(
                        self._tick, self.agents, self.env
                    )
                    if not should_continue:
                        break

                # 7. Metriche
                log_this_tick = (self._tick % self.log_every == 0)
                self.metrics.record_tick(
                    self._tick,
                    self.agents,
                    self.env,
                    visible_by_agent=visible_by_agent,
                    communicating_pairs=communicating_pairs,
                    move_requests=move_stats["move_requests"],
                    moves_executed=move_stats["moves_executed"],
                    conflicts=move_stats["conflicts"],
                    log=log_this_tick,
                )

                # 8. Log verboso
                if self.verbose and log_this_tick:
                    print(
                        f"  Tick {self._tick:4d} | "
                        f"consegnati={self.env.delivered}/{self.env.total_objects} | "
                        f"rimanenti={self.env.remaining_objects}"
                    )

                # 9. Condizioni di terminazione
                if self.env.all_delivered:
                    if self.verbose:
                        print(f"\nTutti gli oggetti consegnati al tick {self._tick}!")
                    break
                # batteria esaurita: la simulazione continua fino a max_ticks

                # Rimuovi il flag di spawn
                for agent in self.agents:
                    if getattr(agent, "_just_spawned", False):
                        agent._just_spawned = False

        finally:
            self.metrics.finalize(self.agents)
            if self.verbose:
                self.metrics.print_summary()
            if self.visualizer is not None:
                self.visualizer.close()
        return self.metrics

    # ------------------------------------------------------------------
    # Generatore tick-by-tick (per UI in tempo reale)
    # ------------------------------------------------------------------

    def step_gen(self):
        """
        Generatore che esegue la simulazione un tick alla volta.
        Ad ogni tick cede (tick, agents, env) per aggiornamenti UI.
        Le metriche vengono finalizzate automaticamente al termine.
        """
        try:
            while self._tick < self.max_ticks:
                self._tick += 1
                self.env.advance_tick()

                # 0. Spawn sequenziale agenti (Fase 0)
                spawn_pos = (0, 0)
                is_spawn_clear = not any(a.is_active and a.pos == spawn_pos for a in self.agents)
                if is_spawn_clear:
                    for agent in self.agents:
                        if agent.state == AgentState.UNSPAWNED:
                            agent.state = AgentState.EXPLORING
                            agent.row, agent.col = spawn_pos
                            agent._just_spawned = True
                            break

                # 1. Percezione
                visible_by_agent: Dict[int, Set[Tuple[int, int]]] = {}
                for agent in self.agents:
                    if agent.is_active:
                        visible_by_agent[agent.id] = agent.perceive(self.env)

                # 1b. Aggiorna known_agents con agenti realmente visibili
                for agent in self.agents:
                    if not agent.is_active:
                        continue
                    visible = visible_by_agent.get(agent.id, set())
                    for other in self.agents:
                        if other.id == agent.id or not other.is_active:
                            continue
                        if other.pos in visible:
                            agent.known_agents[other.id] = (other.pos, self._tick)

                # 2. Comunicazione
                communicating_pairs = communicate_agents(self.agents)

                # 3. Pianificazione mosse (Fase 1: Dichiarazione)
                for agent in self.agents:
                    if getattr(agent, "_just_spawned", False):
                        agent.intended_move = None
                    else:
                        agent.declare_intent(self.env, self.pathfinder)

                # Raccogli statistiche
                move_requests = sum(1 for a in self.agents if a.is_active and a.intended_move is not None)

                # 4. Validazione mosse (Fase 2: Negoziazione Sola-Lettura)
                agents_dict = {a.id: a for a in self.agents}
                for _round in range(2):
                    changed = False
                    active_agents = [a for a in self.agents
                                     if a.is_active and a.intended_move is not None]
                    random.shuffle(active_agents)
                    for agent in active_agents:
                        prev = agent.intended_move
                        agent.validate_intent(agents_dict)
                        if agent.intended_move is None and prev is not None:
                            changed = True
                    if not changed:
                        break

                moves_executed = sum(1 for a in self.agents if a.is_active and a.intended_move is not None)
                conflicts = move_requests - moves_executed

                # 4b. Applica mosse (Fase 3: Esecuzione/Commit)
                for agent in self.agents:
                    if agent.is_active and agent.intended_move is not None:
                        agent.move_to(*agent.intended_move)

                move_stats = {
                    "move_requests": move_requests,
                    "moves_executed": moves_executed,
                    "conflicts": conflicts,
                }

                # 5. Raccolta / consegna oggetti
                for agent in self.agents:
                    if not agent.is_active:
                        continue
                    if agent.state == AgentState.EXITING_WAREHOUSE:
                        if self.env.grid.cell(agent.row, agent.col) == CellType.EXIT:
                            agent.state = AgentState.EXPLORING
                    elif not agent.carrying_object:
                        picked = agent.pick_up(self.env)
                        if picked and agent.id not in self._agent_pickup_tick:
                            self._agent_pickup_tick[agent.id] = self._tick
                    else:
                        delivered = agent.deliver(self.env)
                        if delivered:
                            start_tick = self._agent_pickup_tick.pop(agent.id, self._tick)
                            self.metrics.record_delivery_trip_time(self._tick - start_tick)

                # 6. Metriche
                log_this_tick = (self._tick % self.log_every == 0)
                self.metrics.record_tick(
                    self._tick,
                    self.agents,
                    self.env,
                    visible_by_agent=visible_by_agent,
                    communicating_pairs=communicating_pairs,
                    move_requests=move_stats["move_requests"],
                    moves_executed=move_stats["moves_executed"],
                    conflicts=move_stats["conflicts"],
                    log=log_this_tick,
                )

                # Rimuovi il flag di spawn
                for agent in self.agents:
                    if getattr(agent, "_just_spawned", False):
                        agent._just_spawned = False

                # 7. Cedi il controllo all'UI
                yield self._tick, self.agents, self.env

                # 8. Condizioni di terminazione
                if self.env.all_delivered:
                    break
                # batteria esaurita: la simulazione continua fino a max_ticks

        finally:
            self.metrics.finalize(self.agents)

    # (Gestione collisioni decentralizzata tramite declare_intent e validate_intent)
