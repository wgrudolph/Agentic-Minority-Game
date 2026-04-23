"""
Orchestrator: ties together GameState, ChatBus, agent tasks, and the clock.
"""
import asyncio
import sys
import time
from pathlib import Path

from .config import ExperimentConfig, GameConfig, load_config
from .engine import GameState
from .chat_bus import ChatBus
from .agent import AgentEvent, agent_loop
from .game_logger import GameLogger


async def run_game(
    experiment: ExperimentConfig,
    run_id: int = 0,
) -> dict:
    config = experiment.game
    agent_configs = experiment.agents

    logger = GameLogger(
        output_dir=experiment.logging.output_dir,
        experiment_name=experiment.experiment_name,
        run_id=run_id,
    )

    print(f"\n[Run {run_id}] Starting '{experiment.experiment_name}'")
    print(f"  Agents: {[a.agent_id for a in agent_configs]}")
    print(f"  Duration: {config.duration_seconds}s")
    print(f"  Log: {logger.path}")

    game = GameState(
        config=config,
        started_at=time.monotonic(),
    )
    game.initialize_agents([a.agent_id for a in agent_configs])

    chat_bus = ChatBus()
    rate_limit_tracker: dict[str, float] = {}

    # One event queue per agent
    event_queues: dict[str, asyncio.Queue] = {
        a.agent_id: asyncio.Queue() for a in agent_configs
    }

    logger.log_game_start(config, [a.agent_id for a in agent_configs])

    # ------------------------------------------------------------------ #
    # Game clock task                                                       #
    # ------------------------------------------------------------------ #
    async def game_clock() -> None:
        duration = config.duration_seconds
        final_minute_fired = False

        # Broadcast game_start to all agents
        for q in event_queues.values():
            await q.put(AgentEvent(type="game_start", timestamp=time.monotonic()))

        while True:
            elapsed = game.elapsed_seconds()
            remaining = config.duration_seconds - elapsed

            if remaining <= 60 and not final_minute_fired:
                final_minute_fired = True
                for q in event_queues.values():
                    await q.put(AgentEvent(
                        type="final_minute",
                        timestamp=time.monotonic(),
                    ))

            if game.is_game_over():
                for q in event_queues.values():
                    await q.put(AgentEvent(
                        type="game_end",
                        timestamp=time.monotonic(),
                    ))
                return

            await asyncio.sleep(min(1.0, max(0.1, remaining - 60 if remaining > 60 else 1.0)))

    # ------------------------------------------------------------------ #
    # Chat dispatcher: fan out new messages to all agents (with debounce) #
    # ------------------------------------------------------------------ #
    async def chat_dispatcher() -> None:
        debounce = config.message_debounce_seconds
        pending_timer: dict[str, asyncio.Task] = {}

        for agent_id in event_queues:
            chat_bus.subscribe(agent_id)

        # Each agent has its own subscriber queue on chat_bus
        # We poll each queue and forward events
        while not game.is_game_over():
            for agent_id, q in event_queues.items():
                sub_q = chat_bus._subscribers.get(agent_id)
                if sub_q is None:
                    continue
                # Drain subscriber queue non-blockingly
                while True:
                    try:
                        msg = sub_q.get_nowait()
                    except asyncio.QueueEmpty:
                        break

                    # Cancel existing debounce timer for this agent
                    if agent_id in pending_timer and not pending_timer[agent_id].done():
                        pending_timer[agent_id].cancel()

                    async def _debounced_dispatch(aid: str = agent_id, sender: str = msg.agent_id) -> None:
                        await asyncio.sleep(debounce)
                        if not game.is_game_over():
                            await event_queues[aid].put(AgentEvent(
                                type="new_message",
                                timestamp=time.monotonic(),
                                data={"sender": sender},
                            ))

                    pending_timer[agent_id] = asyncio.ensure_future(_debounced_dispatch())

            await asyncio.sleep(0.05)

    # ------------------------------------------------------------------ #
    # Launch everything                                                     #
    # ------------------------------------------------------------------ #
    agent_tasks = [
        asyncio.create_task(
            agent_loop(
                agent_config=ac,
                game=game,
                chat_bus=chat_bus,
                event_queue=event_queues[ac.agent_id],
                logger=logger,
                rate_limit_tracker=rate_limit_tracker,
            ),
            name=ac.agent_id,
        )
        for ac in agent_configs
    ]

    clock_task = asyncio.create_task(game_clock(), name="clock")
    dispatcher_task = asyncio.create_task(chat_dispatcher(), name="dispatcher")

    # Wait for all agent tasks to finish
    results = await asyncio.gather(*agent_tasks, return_exceptions=True)

    clock_task.cancel()
    dispatcher_task.cancel()
    try:
        await clock_task
    except asyncio.CancelledError:
        pass
    try:
        await dispatcher_task
    except asyncio.CancelledError:
        pass

    for i, (ac, result) in enumerate(zip(agent_configs, results)):
        if isinstance(result, Exception):
            print(f"  [WARNING] {ac.agent_id} raised: {result}", file=sys.stderr)

    # ------------------------------------------------------------------ #
    # Compute and log payouts                                               #
    # ------------------------------------------------------------------ #
    summary = game.payout_summary()
    logger.log_game_end(
        total_A=summary["total_A"],
        total_B=summary["total_B"],
        winner=summary["winner"],
        payouts_by_agent=summary["payouts_by_agent"],
    )
    logger.close()

    print(f"\n[Run {run_id}] Game over.")
    print(f"  Total A: ${summary['total_A']/100:.2f}  Total B: ${summary['total_B']/100:.2f}")
    print(f"  Winner: {summary['winner']}")
    for aid, payout in summary["payouts_by_agent"].items():
        print(f"  {aid}: ${payout:.2f}")

    return summary


async def run_experiment(config_path: str) -> None:
    experiment = load_config(config_path)
    for run_id in range(experiment.n_runs):
        await run_game(experiment, run_id=run_id)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run minority game experiment")
    parser.add_argument("config", help="Path to YAML config file")
    parser.add_argument("--run", type=int, default=None, help="Single run index (default: all)")
    args = parser.parse_args()

    experiment = load_config(args.config)

    async def _run() -> None:
        if args.run is not None:
            await run_game(experiment, run_id=args.run)
        else:
            for run_id in range(experiment.n_runs):
                await run_game(experiment, run_id=run_id)

    asyncio.run(_run())


if __name__ == "__main__":
    main()
