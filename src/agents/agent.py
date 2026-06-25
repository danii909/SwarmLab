"""
Classe principale dell'agente autonomo.

Ogni agente ha:
  - Posizione corrente
  - Batteria (500 unità, -1 per mossa)
  - Mappa locale esplorabile (celle viste + tipo cella)
  - Insieme di oggetti noti (rilevati ma non ancora raccolt)
  - Stato interno (esplora / trasporta / consegna / fermo)
  - Strategia di esplorazione (iniettata alla creazione)
  - Raggio di visibilità e comunicazione
"""

from __future__ import annotations

from enum import Enum, auto
import time
from typing import Dict, Optional, Set, Tuple, TYPE_CHECKING

from src.environment.grid import CellType
from src.agents.sensors import compute_visible_cells, can_communicate

if TYPE_CHECKING:
    from src.environment.environment import Environment
    from src.agents.strategies.base import ExplorationStrategy
    from src.pathfinding.pathfinder import Pathfinder


class AgentState(Enum):
    EXPLORING = auto()              # nessun oggetto noto / in esplorazione
    MOVING_TO_OBJECT = auto()       # si sposta verso un oggetto noto
    CARRYING = auto()               # ha un oggetto, si dirige all'ingresso magazzino
    DELIVERING = auto()             # dentro il magazzino, cerca cella interna
    EXITING_WAREHOUSE = auto()      # ha consegnato, si dirige all'uscita
    DEPLETED = auto()               # batteria esaurita


class Agent:
    """Agente autonomo per il recupero oggetti."""

    INITIAL_BATTERY: int = 500
    VISIBILITY_RADIUS: int = 2   # default, sovrascrivibile
    COMM_RADIUS: int = 2
    DEFERRED_PICKUP_MESSAGE_SECONDS: float = 3.0

    def __init__(
        self,
        agent_id: int,
        strategy: "ExplorationStrategy",
        visibility_radius: int = VISIBILITY_RADIUS,
        comm_radius: int = COMM_RADIUS,
    ) -> None:
        self.id: int = agent_id
        self.strategy: "ExplorationStrategy" = strategy
        self.visibility_radius: int = visibility_radius
        self.comm_radius: int = comm_radius

        # Stato dinamico
        self.row: int = 0
        self.col: int = 0
        self.battery: int = self.INITIAL_BATTERY
        self.state: AgentState = AgentState.EXPLORING
        self.carrying_object: bool = False

        # Mappa locale: (row, col) → CellType
        self.local_map: Dict[Tuple[int, int], CellType] = {}

        # Celle osservate (per tracciamento copertura): {(row, col)}
        self.seen_cells: Set[Tuple[int, int]] = set()

        # Ultimo tick di osservazione per una cella: {(row, col): tick}
        self.cell_last_seen: Dict[Tuple[int, int], int] = {}

        # Oggetti rilevati ma non ancora raccolti
        self.known_objects: Set[Tuple[int, int]] = set()

        # Pacco visto mentre era occupato: usato dal renderer per mostrare
        # il fumetto "Ora torno a prenderlo" finche' non viene raccolto.
        self.deferred_pickup_target: Optional[Tuple[int, int]] = None
        self.deferred_pickup_message_deadline: Optional[float] = None

        # Posizioni note di altri agenti: id → (posizione, tick_osservazione)
        # Aggiornato per visibilità diretta e per comunicazione transitiva.
        self.known_agents: Dict[int, Tuple[Tuple[int, int], int]] = {}

        # Prenotazione consegna locale (ingresso scelto + lock temporale)
        self.delivery_reservation: Optional[Tuple[int, int]] = None
        self.delivery_lock_until: int = -1

        # Prenotazioni note di altri agenti:
        # id -> (entrance_pos, tick_osservazione, lock_until_tick)
        self.known_reservations: Dict[int, Tuple[Tuple[int, int], int, int]] = {}

        # Statistiche
        self.steps_taken: int = 0
        self.objects_delivered: int = 0

        # Percorso pianificato verso destinazione corrente
        self._current_path: list = []
        self._delivery_target: Optional[Tuple[int, int]] = None
        # Porta di uscita del magazzino corrente (impostata quando si entra)
        self._exit_target: Optional[Tuple[int, int]] = None
        
        # Intento di movimento per il tick corrente (Fase 1: Dichiarazione)
        self.intended_move: Optional[Tuple[int, int]] = None

    # ------------------------------------------------------------------
    # Posizione
    # ------------------------------------------------------------------

    @property
    def pos(self) -> Tuple[int, int]:
        return (self.row, self.col)

    @property
    def is_active(self) -> bool:
        return self.state != AgentState.DEPLETED

    @property
    def has_deferred_pickup_message(self) -> bool:
        """True se il messaggio "Ora torno a prenderlo" deve essere visibile."""
        if self.deferred_pickup_target is None:
            return False
        if self.deferred_pickup_message_deadline is None:
            return True
        return time.monotonic() <= self.deferred_pickup_message_deadline

    # ------------------------------------------------------------------
    # Percezione
    # ------------------------------------------------------------------

    def perceive(self, env: "Environment") -> Set[Tuple[int, int]]:
        """
        Calcola le celle visibili, aggiorna la mappa locale e
        rileva eventuali oggetti nel campo visivo.
        Restituisce l'insieme delle celle visibili.
        """
        visible = compute_visible_cells(
            env.grid, self.row, self.col, self.visibility_radius
        )

        # Aggiorna mappa locale
        for (r, c) in visible:
            self.local_map[(r, c)] = env.grid.cell(r, c)
            # Traccia celle osservate e tick di osservazione
            self.seen_cells.add((r, c))
            self.cell_last_seen[(r, c)] = env.tick

        # Rileva oggetti nel campo visivo
        detected = env.sense_objects(visible)

        # Se trasporta gia' un oggetto e ne scopre uno nuovo, marca il target
        # per mostrare il messaggio nel renderer.
        newly_detected = detected - self.known_objects
        if self.carrying_object and self.deferred_pickup_target is None and newly_detected:
            self.deferred_pickup_target = min(
                newly_detected,
                key=lambda p: abs(p[0] - self.row) + abs(p[1] - self.col),
            )
            self.deferred_pickup_message_deadline = (
                time.monotonic() + self.DEFERRED_PICKUP_MESSAGE_SECONDS
            )

        self.known_objects.update(detected)

        # Rimuovi voci stale: celle visibili senza più un oggetto
        # (oggetti già raccolti da altri agenti)
        self.known_objects -= (visible - detected)

        # Se il pacco target non esiste piu', rimuovi il messaggio.
        if self.deferred_pickup_target is not None:
            message_expired = (
                self.deferred_pickup_message_deadline is not None
                and time.monotonic() > self.deferred_pickup_message_deadline
            )
            if self.deferred_pickup_target not in self.known_objects or message_expired:
                self.deferred_pickup_target = None
                self.deferred_pickup_message_deadline = None

        return visible

    # ------------------------------------------------------------------
    # Movimento
    # ------------------------------------------------------------------

    def move_to(self, row: int, col: int) -> None:
        """Esegue un singolo passo verso (row, col). Consuma 1 unità di batteria."""
        if not self.is_active:
            return
        self.row = row
        self.col = col
        self.battery -= 1
        self.steps_taken += 1
        if self.battery <= 0:
            self.state = AgentState.DEPLETED

    # ------------------------------------------------------------------
    # Inventario
    # ------------------------------------------------------------------

    def pick_up(self, env: "Environment") -> bool:
        """
        Tenta di raccogliere l'oggetto nella cella corrente.
        Restituisce True se la raccolta è avvenuta.
        """
        if self.carrying_object:
            return False
        if env.pickup_object(self.row, self.col):
            self.carrying_object = True
            self.known_objects.discard(self.pos)
            if self.deferred_pickup_target == self.pos:
                self.deferred_pickup_target = None
                self.deferred_pickup_message_deadline = None
            self.state = AgentState.CARRYING
            return True
        return False

    def deliver(self, env: "Environment") -> bool:
        """
        Gestisce la sequenza di consegna in tre fasi:
          1. ENTRANCE  → entra nel magazzino (stato DELIVERING)
          2. WAREHOUSE → deposita l'oggetto (stato EXITING_WAREHOUSE)
        Restituisce True quando l'oggetto viene effettivamente depositato.
        """
        if not self.carrying_object:
            return False

        cell = env.grid.cell(self.row, self.col)

        if cell == CellType.ENTRANCE:
            # Fase 1: agente sull'ingresso — transizione verso interno
            wh = env.warehouse_for_entrance(self.row, self.col)
            if wh is not None:
                self._exit_target = wh.exit
            self.state = AgentState.DELIVERING
            return False

        if cell == CellType.WAREHOUSE:
            # Fase 2: agente sull'interno — deposita
            env.deliver_object(self.pos)
            self.carrying_object = False
            self.objects_delivered += 1
            self.state = AgentState.EXITING_WAREHOUSE
            return True

        return False

    # ------------------------------------------------------------------
    # Comunicazione (merge mappa e oggetti noti)
    # ------------------------------------------------------------------

    def communicate_with(self, other: "Agent") -> None:
        """Scambia informazioni con un altro agente entro il raggio di comunicazione."""
        if not can_communicate(self.pos, other.pos, self.comm_radius):
            return
        # Merge bidirezionale
        self.local_map.update(other.local_map)
        other.local_map.update(self.local_map)
        self.known_objects.update(other.known_objects)
        other.known_objects.update(self.known_objects)

        # Merge prenotazioni conosciute (mantieni l'osservazione piu' recente)
        merged_res = dict(self.known_reservations)
        for aid, entry in other.known_reservations.items():
            if aid not in merged_res or merged_res[aid][1] < entry[1]:
                merged_res[aid] = entry
        self.known_reservations = merged_res.copy()
        other.known_reservations = merged_res.copy()

    # ------------------------------------------------------------------
    # Decisione (delegata alla strategia)
    # ------------------------------------------------------------------

    def declare_intent(
        self,
        env: "Environment",
        pathfinder: "Pathfinder",
    ) -> None:
        """
        Fase 1 (Dichiarazione): L'agente calcola la sua mossa ideale ignorando gli 
        altri agenti (eccetto celle non calpestabili).
        Salva l'intento in `self.intended_move`. NESSUNA mutazione di stato altrui.
        """
        if not self.is_active:
            self.intended_move = None
            return

        # Fase interna al magazzino: gestita direttamente
        if self.state == AgentState.DELIVERING:
            target = env.nearest_warehouse_interior(self.row, self.col)
            if target:
                step = pathfinder.next_step(
                    self.pos, target, set(), allow_warehouse=True
                )
                self.intended_move = step
            else:
                self.intended_move = None
            return

        if self.state == AgentState.EXITING_WAREHOUSE:
            if self._exit_target:
                # Blocca le celle ENTRANCE: l'agente deve uscire dalla porta rossa
                entrance_cells = {wh.entrance for wh in env.warehouses}
                blocked = entrance_cells - {self.pos}
                step = pathfinder.next_step(
                    self.pos, self._exit_target, blocked, allow_warehouse=True
                )
                self.intended_move = step
            else:
                self.intended_move = None
            return

        # Esplorazione: evita porte (entrance/exit) come transito
        door_cells = {wh.entrance for wh in env.warehouses} | {wh.exit for wh in env.warehouses}
        self.intended_move = self.strategy.next_move(self, env, pathfinder, door_cells)

    def validate_intent(self, known_agents: Dict[int, "Agent"]) -> None:
        """
        Fase 2 (Validazione Sola-Lettura): L'agente esamina gli altri agenti 
        per decidere se auto-annullare la propria mossa (settando a None).
        
        Regole:
        1. Swap: se io vado da lui e lui viene da me, è sicuro.
        2. Conflitto target vuoto: priorità a chi trasporta, poi a chi ha ID minore.
        3. Ostacolo stazionario: se il bersaglio è fermo, mi fermo anch'io.
        """
        if not self.is_active or self.intended_move is None:
            return

        dest = self.intended_move

        for other_id, other in known_agents.items():
            if not other.is_active or other.id == self.id:
                continue

            # 1. Ostacolo Stazionario: L'altro agente è fermo sulla mia destinazione
            if other.pos == dest and other.intended_move is None:
                self.intended_move = None
                return

            # 2. Lo Swap (Consentito): Se io vado verso di lui, e lui viene verso di me
            if other.pos == dest and other.intended_move == self.pos:
                continue

            # 3. Conflitto su Target Vuoto: Entrambi puntiamo alla stessa cella
            if other.intended_move == dest:
                # Priorità: 1) chi trasporta un pacco, 2) ID minore
                self_priority = (1 if self.carrying_object else 0, -self.id)
                other_priority = (1 if other.carrying_object else 0, -other.id)

                # Se l'altro ha priorità strettamente maggiore, IO cedo il passo
                if other_priority > self_priority:
                    self.intended_move = None
                    return

    # ------------------------------------------------------------------
    # Rappresentazione
    # ------------------------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Agent(id={self.id}, pos={self.pos}, "
            f"battery={self.battery}, state={self.state.name}, "
            f"delivered={self.objects_delivered})"
        )
