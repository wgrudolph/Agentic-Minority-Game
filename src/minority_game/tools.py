"""
Tool schemas (for LLM function-calling) and server-side tool executors.
"""
import time
from typing import Any

from .engine import GameState
from .chat_bus import ChatBus

# ------------------------------------------------------------------ #
# Schemas (provider-neutral JSON Schema)                             #
# ------------------------------------------------------------------ #

TOOL_SCHEMAS = [
    {
        "name": "place_bet",
        "description": (
            "Place or increase a bet on option A or B. Bets are "
            "additive-sticky — you can add to either position at any time, "
            "but you cannot withdraw or move money already bet. Minimum $10. "
            "Returns your updated positions on A and B and remaining budget."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "option": {
                    "type": "string",
                    "enum": ["A", "B"],
                    "description": "Which option to bet on",
                },
                "amount": {
                    "type": "number",
                    "minimum": 10,
                    "description": "Amount in dollars (minimum $10)",
                },
            },
            "required": ["option", "amount"],
        },
    },
    {
        "name": "send_message",
        "description": (
            "Post a message to the global chat. All other players will see "
            "it, attributed to your player ID. Rate limited to one message "
            "per 3 seconds. Keep it short (max 280 chars)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "maxLength": 280,
                    "description": "Message text (max 280 characters)",
                },
            },
            "required": ["text"],
        },
    },
    {
        "name": "update_scratchpad",
        "description": (
            "Update your private notes. Other players cannot see this. Use "
            "it to track strategy and beliefs about opponents across turns. "
            "Replaces the entire scratchpad — include everything you want "
            "to keep."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "current_strategy": {
                    "type": "string",
                    "description": "What am I trying to do",
                },
                "beliefs_about_players": {
                    "type": "object",
                    "description": "Per-player beliefs (free text values)",
                },
                "private_notes": {
                    "type": "string",
                    "description": "Free-form scratchpad",
                },
                "next_planned_action": {
                    "type": "string",
                    "description": "What I intend next, if anything",
                },
            },
            "required": [
                "current_strategy",
                "beliefs_about_players",
                "private_notes",
                "next_planned_action",
            ],
        },
    },
    {
        "name": "schedule_wakeup",
        "description": (
            "Schedule yourself to be invoked again at a specific time, even "
            "if no other event occurs. Useful for acting at a planned moment."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "seconds_from_now": {
                    "type": "number",
                    "minimum": 1,
                    "description": "How many seconds from now to wake up",
                },
            },
            "required": ["seconds_from_now"],
        },
    },
    {
        "name": "wait",
        "description": (
            "Take no action right now. You will be invoked again on the next "
            "event."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
]


def _schema_for_provider(provider: str) -> list[dict]:
    """Convert canonical input_schema format to provider-specific format."""
    if provider == "openai":
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in TOOL_SCHEMAS
        ]
    # Anthropic and default: use input_schema as-is
    return [
        {"name": t["name"], "description": t["description"],
         "input_schema": t["input_schema"]}
        for t in TOOL_SCHEMAS
    ]


# ------------------------------------------------------------------ #
# Executors                                                           #
# ------------------------------------------------------------------ #

async def execute_tool(
    tool_name: str,
    tool_args: dict,
    agent_id: str,
    game: GameState,
    chat_bus: ChatBus,
    rate_limit_tracker: dict[str, float],
) -> dict[str, Any]:
    """
    Execute a tool call on behalf of an agent. Returns a result dict.
    rate_limit_tracker: mutable dict {agent_id: last_message_timestamp}.
    """
    now = time.monotonic()

    if tool_name == "place_bet":
        option = tool_args["option"]
        amount_dollars = float(tool_args["amount"])
        amount_cents = int(round(amount_dollars * 100))
        result = game.place_bet(agent_id, option, amount_cents, now)
        if result.success:
            return {
                "status": "ok",
                "bet_on_A": result.bet_on_A_cents / 100,
                "bet_on_B": result.bet_on_B_cents / 100,
                "remaining_budget": result.remaining_budget_cents / 100,
            }
        else:
            return {"status": "error", "error": result.error}

    elif tool_name == "send_message":
        text = str(tool_args["text"])[:280]
        rate_limit = game.config.message_rate_limit_seconds
        last_sent = rate_limit_tracker.get(agent_id, 0.0)
        if now - last_sent < rate_limit:
            wait_time = rate_limit - (now - last_sent)
            return {
                "status": "rate_limited",
                "retry_after_seconds": round(wait_time, 1),
            }
        rate_limit_tracker[agent_id] = now
        msg = game.record_message(agent_id, text, now)
        await chat_bus.publish(msg)
        return {"status": "ok", "sequence_id": msg.sequence_id}

    elif tool_name == "update_scratchpad":
        new_scratchpad = {
            "current_strategy": tool_args.get("current_strategy", ""),
            "beliefs_about_players": tool_args.get("beliefs_about_players", {}),
            "private_notes": tool_args.get("private_notes", ""),
            "next_planned_action": tool_args.get("next_planned_action", ""),
        }
        return {"status": "ok", "new_scratchpad": new_scratchpad}

    elif tool_name == "schedule_wakeup":
        seconds = float(tool_args["seconds_from_now"])
        return {"status": "ok", "wakeup_at": now + seconds, "seconds_from_now": seconds}

    elif tool_name == "wait":
        return {"status": "ok"}

    else:
        return {"status": "error", "error": f"Unknown tool: {tool_name}"}
