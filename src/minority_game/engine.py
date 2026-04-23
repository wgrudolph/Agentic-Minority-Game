"""
Pure game-state functions. No I/O, no asyncio. All monetary values stored
in integer cents; callers convert to/from dollars at the boundary.
"""
from dataclasses import dataclass, field
from typing import Literal
import time

from .config import GameConfig


@dataclass
class Bet:
    agent_id: str
    option: Literal["A", "B"]
    amount_cents: int
    timestamp: float


@dataclass
class ChatMessage:
    agent_id: str
    text: str
    timestamp: float
    sequence_id: int


@dataclass
class PlaceBetResult:
    success: bool
    bet_on_A_cents: int
    bet_on_B_cents: int
    remaining_budget_cents: int
    error: str | None = None


@dataclass
class GameState:
    config: GameConfig
    started_at: float
    bets: list[Bet] = field(default_factory=list)
    messages: list[ChatMessage] = field(default_factory=list)
    budgets: dict[str, int] = field(default_factory=dict)
    _sequence_counter: int = field(default=0, repr=False)

    def initialize_agents(self, agent_ids: list[str]) -> None:
        for aid in agent_ids:
            self.budgets[aid] = self.config.starting_budget_cents

    # ------------------------------------------------------------------ #
    # Mutation                                                             #
    # ------------------------------------------------------------------ #

    def place_bet(self, agent_id: str, option: Literal["A", "B"],
                  amount_cents: int, timestamp: float) -> PlaceBetResult:
        if amount_cents < self.config.minimum_bet_cents:
            return PlaceBetResult(
                success=False,
                bet_on_A_cents=self._agent_total(agent_id, "A"),
                bet_on_B_cents=self._agent_total(agent_id, "B"),
                remaining_budget_cents=self.budgets.get(agent_id, 0),
                error=f"Minimum bet is ${self.config.minimum_bet_cents / 100:.2f}",
            )
        if self.budgets.get(agent_id, 0) < amount_cents:
            return PlaceBetResult(
                success=False,
                bet_on_A_cents=self._agent_total(agent_id, "A"),
                bet_on_B_cents=self._agent_total(agent_id, "B"),
                remaining_budget_cents=self.budgets.get(agent_id, 0),
                error="Insufficient funds",
            )

        self.bets.append(Bet(
            agent_id=agent_id,
            option=option,
            amount_cents=amount_cents,
            timestamp=timestamp,
        ))
        self.budgets[agent_id] -= amount_cents

        return PlaceBetResult(
            success=True,
            bet_on_A_cents=self._agent_total(agent_id, "A"),
            bet_on_B_cents=self._agent_total(agent_id, "B"),
            remaining_budget_cents=self.budgets[agent_id],
        )

    def record_message(self, agent_id: str, text: str,
                       timestamp: float) -> ChatMessage:
        self._sequence_counter += 1
        msg = ChatMessage(
            agent_id=agent_id,
            text=text,
            timestamp=timestamp,
            sequence_id=self._sequence_counter,
        )
        self.messages.append(msg)
        return msg

    # ------------------------------------------------------------------ #
    # Queries                                                              #
    # ------------------------------------------------------------------ #

    def _agent_total(self, agent_id: str, option: Literal["A", "B"]) -> int:
        return sum(b.amount_cents for b in self.bets
                   if b.agent_id == agent_id and b.option == option)

    def option_total(self, option: Literal["A", "B"]) -> int:
        return sum(b.amount_cents for b in self.bets if b.option == option)

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.started_at

    def remaining_seconds(self) -> float:
        return max(0.0, self.config.duration_seconds - self.elapsed_seconds())

    def is_game_over(self) -> bool:
        return self.elapsed_seconds() >= self.config.duration_seconds

    def public_state_for(self, agent_id: str) -> dict:
        return {
            "agent_id": agent_id,
            "bet_on_A": self._agent_total(agent_id, "A") / 100,
            "bet_on_B": self._agent_total(agent_id, "B") / 100,
            "remaining_budget": self.budgets.get(agent_id, 0) / 100,
            "elapsed_seconds": round(self.elapsed_seconds(), 1),
            "remaining_seconds": round(self.remaining_seconds(), 1),
        }

    # ------------------------------------------------------------------ #
    # Payouts                                                              #
    # ------------------------------------------------------------------ #

    def compute_payouts(self) -> dict[str, int]:
        """
        Returns final balances (remaining budget + winnings) for every agent.
        Uses largest-remainder method to distribute integer cents without loss.
        """
        total_A = self.option_total("A")
        total_B = self.option_total("B")
        total_pool = total_A + total_B

        # Agents keep whatever budget they didn't bet
        payouts: dict[str, int] = dict(self.budgets)

        if total_pool == 0:
            return payouts

        if total_A == total_B:
            # Tie: refund all bets
            for bet in self.bets:
                payouts[bet.agent_id] = payouts.get(bet.agent_id, 0) + bet.amount_cents
            return payouts

        winner: Literal["A", "B"] = "A" if total_A < total_B else "B"
        winning_total = total_A if winner == "A" else total_B

        winning_bets = [(b.agent_id, b.amount_cents)
                        for b in self.bets if b.option == winner]

        # Distribute pool with largest-remainder to avoid rounding loss
        exact_shares = [(aid, total_pool * stake / winning_total)
                        for aid, stake in winning_bets]
        floor_shares = [(aid, int(share)) for aid, share in exact_shares]
        allocated = sum(s for _, s in floor_shares)
        remainder = total_pool - allocated

        # Sort by fractional part descending to assign remainder cents
        fractions = sorted(
            enumerate(exact_shares),
            key=lambda x: x[1][1] - int(x[1][1]),
            reverse=True,
        )
        floor_list = list(floor_shares)
        for i, (idx, _) in enumerate(fractions):
            if i < remainder:
                aid, base = floor_list[idx]
                floor_list[idx] = (aid, base + 1)

        for aid, amount in floor_list:
            payouts[aid] = payouts.get(aid, 0) + amount

        return payouts

    def payout_summary(self) -> dict:
        total_A = self.option_total("A")
        total_B = self.option_total("B")
        total_pool = total_A + total_B

        if total_pool == 0:
            winner = None
        elif total_A == total_B:
            winner = "tie"
        elif total_A < total_B:
            winner = "A"
        else:
            winner = "B"

        payouts = self.compute_payouts()
        return {
            "total_A": total_A,
            "total_B": total_B,
            "winner": winner,
            "payouts_by_agent": {aid: v / 100 for aid, v in payouts.items()},
            "payouts_by_agent_cents": payouts,
        }
