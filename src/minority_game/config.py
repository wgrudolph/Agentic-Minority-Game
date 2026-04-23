from dataclasses import dataclass, field
from typing import Any
import yaml


@dataclass
class GameConfig:
    n_agents: int = 5
    starting_budget_cents: int = 100_000
    duration_seconds: int = 600
    minimum_bet_cents: int = 1_000
    idle_tick_seconds: float = 30.0
    message_debounce_seconds: float = 1.0
    message_rate_limit_seconds: float = 3.0


@dataclass
class AgentConfig:
    agent_id: str
    model: str
    reasoning_enabled: bool = True


@dataclass
class LoggingConfig:
    output_dir: str = "./logs"
    capture_reasoning: bool = True


@dataclass
class ExperimentConfig:
    experiment_name: str
    n_runs: int
    game: GameConfig
    agents: list[AgentConfig]
    logging: LoggingConfig


def load_config(path: str) -> ExperimentConfig:
    with open(path) as f:
        data = yaml.safe_load(f)

    game_data = data.get("game", {})
    game = GameConfig(
        n_agents=game_data.get("n_agents", 5),
        starting_budget_cents=int(game_data.get("starting_budget", 1000) * 100),
        duration_seconds=game_data.get("duration_seconds", 600),
        minimum_bet_cents=int(game_data.get("minimum_bet", 10) * 100),
        idle_tick_seconds=game_data.get("idle_tick_seconds", 30.0),
        message_debounce_seconds=game_data.get("message_debounce_seconds", 1.0),
        message_rate_limit_seconds=game_data.get("message_rate_limit_seconds", 3.0),
    )

    agents = [
        AgentConfig(
            agent_id=a["id"],
            model=a["model"],
            reasoning_enabled=a.get("reasoning", True),
        )
        for a in data.get("agents", [])
    ]

    log_data = data.get("logging", {})
    logging_cfg = LoggingConfig(
        output_dir=log_data.get("output_dir", "./logs"),
        capture_reasoning=log_data.get("capture_reasoning", True),
    )

    return ExperimentConfig(
        experiment_name=data["experiment_name"],
        n_runs=data.get("n_runs", 1),
        game=game,
        agents=agents,
        logging=logging_cfg,
    )
