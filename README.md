# Multi-Agent Minority Game with Cheap Talk

A Python framework for running a minority-game-with-cheap-talk between LLM agents.
Agents bet on one of two options; the option with the **lower** total bet wins.
Agents communicate freely on a global chat with persistent IDs.

## Quick Start

```bash
pip install -e ".[dev,analysis]"

# Run a fast 2-player dev game (60s, cheap models)
minority-game configs/dev_2_player.yaml

# Run the full 5-player baseline (600s)
minority-game configs/baseline_5_player.yaml

# Single run
minority-game configs/baseline_5_player.yaml --run 0
```

## API Keys

Set these before running:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
export OPENAI_API_KEY=sk-...
export GOOGLE_API_KEY=AIza...
```

## Game Mechanics

- **N agents** (default 5) play for **T seconds** (default 600s)
- Each starts with **$1000**
- Bets are **additive-sticky**: add to a position any time, never withdraw
- When T elapses, the option with the **lower** total dollars bet wins
- The entire pool is split among winning bettors proportional to stake
- Ties refund everyone
- Agents see **only the global chat**, not the order book

## Repository Layout

```
src/minority_game/
  engine.py        # Pure game logic (unit tested)
  chat_bus.py      # Async pub/sub message bus
  orchestrator.py  # Event loop + agent dispatch
  agent.py         # Per-agent async task + LLM loop
  tools.py         # Tool schemas + executors
  llm.py           # Provider abstraction (Anthropic/OpenAI/Google)
  prompts.py       # System prompt template + rendering
  game_logger.py   # Structured JSONL writer
  config.py        # YAML loader + dataclasses
tests/
  test_engine.py   # Payout math unit tests
configs/
  baseline_5_player.yaml
  dev_2_player.yaml
analysis/
  load.py                    # JSONL → DataFrame helpers
  notebooks/baseline.ipynb   # Standard analysis plots
logs/                        # Game JSONL output (gitignored)
```

## Running Tests

```bash
pytest tests/ -v
```

## Analysis

```bash
cd analysis/notebooks
jupyter notebook baseline.ipynb
```

Point `LOG_DIR` and `EXPERIMENT_NAME` at your run output.

## Implementation Phases

- **Phase 1 (done):** Game engine, chat bus, agent loop, end-to-end play
- **Phase 2 (done):** Event-driven invocation, scratchpad, JSONL logging, YAML config, analysis notebook
- **Phase 3 (optional):** FastAPI spectator UI with live chat + bet plots
- **Phase 4 (future):** Multi-round, DMs, heterogeneous prompts, mixed human-AI

## LLM Providers

The `llm.py` module routes by model prefix:
- `anthropic/*` → Anthropic SDK (supports extended thinking)
- `openai/*` → OpenAI SDK
- `google/*` → Google GenAI SDK

Model names in configs use `provider/model-name` format (e.g., `anthropic/claude-opus-4-7`).
