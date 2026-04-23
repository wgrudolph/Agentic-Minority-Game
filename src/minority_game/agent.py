"""
Per-agent async task. Runs the event-driven LLM loop.
"""
import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from .config import AgentConfig, GameConfig
from .engine import GameState
from .chat_bus import ChatBus
from .tools import TOOL_SCHEMAS, execute_tool
from .llm import call_llm, LLMResponse
from .prompts import render_system_prompt, build_messages, format_event
from .game_logger import GameLogger


@dataclass
class AgentEvent:
    type: str          # game_start | new_message | idle_tick | scheduled_wakeup | final_minute | game_end
    timestamp: float
    data: dict = field(default_factory=dict)


def _initial_scratchpad() -> dict:
    return {
        "current_strategy": "",
        "beliefs_about_players": {},
        "private_notes": "",
        "next_planned_action": "",
    }


async def agent_loop(
    agent_config: AgentConfig,
    game: GameState,
    chat_bus: ChatBus,
    event_queue: asyncio.Queue,
    logger: GameLogger,
    rate_limit_tracker: dict[str, float],
) -> None:
    agent_id = agent_config.agent_id
    scratchpad = _initial_scratchpad()
    last_seen_sequence = 0
    scheduled_wakeup_task: asyncio.Task | None = None

    system_prompt = render_system_prompt(agent_id, game.config)

    async def _invoke(event: AgentEvent) -> None:
        nonlocal scratchpad, last_seen_sequence

        # Gather new messages since last invocation
        new_msgs = chat_bus.since(last_seen_sequence)
        all_msgs = chat_bus.since(0)

        state = game.public_state_for(agent_id)
        event_str = format_event(event.type, event.data)

        messages = build_messages(
            game_state=state,
            chat_history=all_msgs,
            scratchpad=scratchpad,
            triggering_event=event_str,
            game_started_at=game.started_at,
        )

        # Estimate token count roughly for logging (1 token ≈ 4 chars)
        prompt_text = system_prompt + str(messages)
        approx_tokens = len(prompt_text) // 4

        logger.log_agent_invoked(agent_id, event.type, approx_tokens)

        response: LLMResponse = await call_llm(
            model=agent_config.model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            system=system_prompt,
            reasoning_enabled=agent_config.reasoning_enabled,
        )

        logger.log_agent_response(
            agent_id=agent_id,
            raw_response=response.text,
            reasoning_text=response.reasoning_text,
            tool_calls=[
                {"name": tc.name, "arguments": tc.arguments}
                for tc in response.tool_calls
            ],
        )

        # Update seen messages after successful LLM call
        if all_msgs:
            last_seen_sequence = all_msgs[-1].sequence_id

        # Execute tool calls
        for tool_call in response.tool_calls:
            if game.is_game_over() and tool_call.name not in ("wait", "update_scratchpad"):
                break

            result = await execute_tool(
                tool_name=tool_call.name,
                tool_args=tool_call.arguments,
                agent_id=agent_id,
                game=game,
                chat_bus=chat_bus,
                rate_limit_tracker=rate_limit_tracker,
            )

            logger.log_tool_call(agent_id, tool_call.name, tool_call.arguments, result)

            if tool_call.name == "update_scratchpad":
                new_scratchpad = result.get("new_scratchpad", scratchpad)
                logger.log_scratchpad_updated(agent_id, scratchpad, new_scratchpad)
                scratchpad = new_scratchpad

            elif tool_call.name == "place_bet" and result.get("status") == "ok":
                logger.log_bet_placed(
                    agent=agent_id,
                    option=tool_call.arguments["option"],
                    amount=int(tool_call.arguments["amount"] * 100),
                    total_A=game._agent_total(agent_id, "A"),
                    total_B=game._agent_total(agent_id, "B"),
                    remaining_budget=game.budgets.get(agent_id, 0),
                    timestamp=time.monotonic() - game.started_at,
                )

            elif tool_call.name == "send_message" and result.get("status") == "ok":
                msg_seq = result.get("sequence_id", 0)
                # Message already logged by tools.execute_tool via game.record_message
                # Log to JSONL here
                msgs = game.messages
                last_msg = next((m for m in reversed(msgs) if m.sequence_id == msg_seq), None)
                if last_msg:
                    logger.log_chat_message(
                        sender=agent_id,
                        text=last_msg.text,
                        timestamp=last_msg.timestamp - game.started_at,
                        sequence_id=last_msg.sequence_id,
                    )

            elif tool_call.name == "schedule_wakeup":
                nonlocal_wakeup_at = result.get("wakeup_at", 0.0)
                delay = result.get("seconds_from_now", 30.0)
                # Cancel any existing scheduled wakeup for this agent
                # (use a task tracked externally; signal via queue)
                async def _delayed_wakeup(delay_secs: float) -> None:
                    await asyncio.sleep(delay_secs)
                    if not game.is_game_over():
                        await event_queue.put(AgentEvent(
                            type="scheduled_wakeup",
                            timestamp=time.monotonic(),
                        ))

                asyncio.ensure_future(_delayed_wakeup(delay))

    # ------------------------------------------------------------------ #
    # Main event loop for this agent                                       #
    # ------------------------------------------------------------------ #
    while True:
        try:
            event: AgentEvent = await asyncio.wait_for(
                event_queue.get(),
                timeout=game.config.idle_tick_seconds,
            )
        except asyncio.TimeoutError:
            if game.is_game_over():
                break
            event = AgentEvent(type="idle_tick", timestamp=time.monotonic())

        if event.type == "game_end":
            # Final invocation to let agent observe game end (no tool execution)
            await _invoke(event)
            break

        if game.is_game_over():
            break

        await _invoke(event)
