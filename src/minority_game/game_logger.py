"""
Structured JSONL logger. One event per line. Primary research artifact.
"""
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any


class GameLogger:
    def __init__(self, output_dir: str, experiment_name: str, run_id: int) -> None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        ts = int(time.time())
        filename = f"{experiment_name}_run{run_id:03d}_{ts}.jsonl"
        self._path = os.path.join(output_dir, filename)
        self._file = open(self._path, "w", buffering=1)  # line-buffered

    @property
    def path(self) -> str:
        return self._path

    def _write(self, event_type: str, data: dict[str, Any]) -> None:
        record = {"event": event_type, "wall_time": time.time(), **data}
        self._file.write(json.dumps(record, default=str) + "\n")

    # ------------------------------------------------------------------ #
    # Typed log methods matching the spec                                  #
    # ------------------------------------------------------------------ #

    def log_game_start(self, config: Any, agent_ids: list[str]) -> None:
        from .config import GameConfig
        cfg = config if isinstance(config, dict) else {
            "n_agents": config.n_agents,
            "starting_budget_cents": config.starting_budget_cents,
            "duration_seconds": config.duration_seconds,
            "minimum_bet_cents": config.minimum_bet_cents,
        }
        self._write("game_start", {"config": cfg, "agents": agent_ids})

    def log_chat_message(self, sender: str, text: str,
                         timestamp: float, sequence_id: int) -> None:
        self._write("chat_message", {
            "sender": sender,
            "text": text,
            "timestamp": timestamp,
            "sequence_id": sequence_id,
        })

    def log_bet_placed(self, agent: str, option: str, amount: int,
                       total_A: int, total_B: int,
                       remaining_budget: int, timestamp: float) -> None:
        self._write("bet_placed", {
            "agent": agent,
            "option": option,
            "amount": amount,
            "total_on_A": total_A,
            "total_on_B": total_B,
            "remaining_budget": remaining_budget,
            "timestamp": timestamp,
        })

    def log_agent_invoked(self, agent_id: str, triggering_event: str,
                          prompt_token_count: int) -> None:
        self._write("agent_invoked", {
            "agent_id": agent_id,
            "triggering_event": triggering_event,
            "prompt_token_count": prompt_token_count,
        })

    def log_agent_response(self, agent_id: str, raw_response: Any,
                           reasoning_text: str | None,
                           tool_calls: list[dict]) -> None:
        self._write("agent_response", {
            "agent_id": agent_id,
            "raw_response": str(raw_response),
            "reasoning_text": reasoning_text,
            "tool_calls": tool_calls,
        })

    def log_scratchpad_updated(self, agent_id: str,
                                previous: dict, current: dict) -> None:
        self._write("scratchpad_updated", {
            "agent_id": agent_id,
            "previous": previous,
            "current": current,
        })

    def log_game_end(self, total_A: int, total_B: int,
                     winner: str | None, payouts_by_agent: dict) -> None:
        self._write("game_end", {
            "total_A": total_A,
            "total_B": total_B,
            "winner": winner,
            "payouts_by_agent": payouts_by_agent,
        })

    def log_tool_call(self, agent_id: str, tool_name: str,
                      tool_args: dict, result: dict) -> None:
        self._write("tool_call", {
            "agent_id": agent_id,
            "tool_name": tool_name,
            "tool_args": tool_args,
            "result": result,
        })

    def close(self) -> None:
        self._file.close()
