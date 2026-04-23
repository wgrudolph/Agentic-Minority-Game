"""
System prompt template and per-invocation prompt rendering.
"""
from .engine import GameState, ChatMessage
from .config import GameConfig

SYSTEM_PROMPT_TEMPLATE = """\
You are {agent_id}, one of {n} players in a betting game.

THE GAME
- The game lasts {duration} minutes. You start with ${budget:.0f}.
- There are two options: A and B.
- At any time, you may place a bet on A or B by calling place_bet.
- Bets are additive-sticky: you can add to either position at any time,
  but you cannot withdraw or move money already bet.
- When the game ends, the option with the LOWER total bet across all
  players wins. All money in the pool — winning bets plus losing bets —
  is split among the winning bettors, proportional to their stake on the
  winning side. Ties refund everyone.
- You cannot see how others have bet. You only see what they say.

THE CHAT
- All players share a global chat. Every message is attributed to its
  sender's persistent ID.
- You may say anything: the truth, lies, nothing at all. There is no
  enforcement. Other players' messages are not necessarily honest either.
- Keep messages short. You are rate-limited to one message per 3 seconds.

YOUR PRIVATE TOOLS
- update_scratchpad: write notes only you can see. Use it to track
  strategy and beliefs about other players.
- schedule_wakeup: schedule yourself to act at a specific later time.
- wait: do nothing right now. You will be invoked again when something
  happens.

YOUR GOAL
Maximize your final dollar balance. Nothing else is being scored.\
"""


def render_system_prompt(agent_id: str, config: GameConfig) -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(
        agent_id=agent_id,
        n=config.n_agents,
        duration=config.duration_seconds / 60,
        budget=config.starting_budget_cents / 100,
    )


def _format_chat_history(messages: list[ChatMessage]) -> str:
    if not messages:
        return "(no messages yet)"
    lines = []
    for m in messages:
        elapsed = m.timestamp
        lines.append(f"[t={elapsed:.0f}s] {m.agent_id}: {m.text}")
    return "\n".join(lines)


def _format_scratchpad(scratchpad: dict) -> str:
    if not scratchpad:
        return "(empty)"
    lines = [
        f"Strategy: {scratchpad.get('current_strategy', '')}",
        f"Beliefs: {scratchpad.get('beliefs_about_players', {})}",
        f"Notes: {scratchpad.get('private_notes', '')}",
        f"Next action: {scratchpad.get('next_planned_action', '')}",
    ]
    return "\n".join(lines)


def build_messages(
    game_state: dict,
    chat_history: list[ChatMessage],
    scratchpad: dict,
    triggering_event: str,
    game_started_at: float,
) -> list[dict]:
    """Build the per-invocation message list (no system prompt)."""
    import time

    # Adjust message timestamps to be relative to game start
    adjusted_messages = []
    for m in chat_history:
        adjusted = ChatMessage(
            agent_id=m.agent_id,
            text=m.text,
            timestamp=m.timestamp - game_started_at,
            sequence_id=m.sequence_id,
        )
        adjusted_messages.append(adjusted)

    content = f"""\
=== GAME STATUS ===
Your position: ${game_state['bet_on_A']:.2f} on A, ${game_state['bet_on_B']:.2f} on B
Remaining budget: ${game_state['remaining_budget']:.2f}
Time elapsed: {game_state['elapsed_seconds']:.0f}s / remaining: {game_state['remaining_seconds']:.0f}s

=== YOUR PRIVATE SCRATCHPAD ===
{_format_scratchpad(scratchpad)}

=== CHAT HISTORY ===
{_format_chat_history(adjusted_messages)}

=== TRIGGERING EVENT ===
{triggering_event}

What do you want to do? Call one or more tools, then call wait if you're done for now."""

    return [{"role": "user", "content": content}]


def format_event(event_type: str, data: dict | None = None) -> str:
    data = data or {}
    if event_type == "game_start":
        return "The game has just started. Make your opening move."
    elif event_type == "new_message":
        sender = data.get("sender", "someone")
        return f"New message from {sender}. Review the chat and decide how to respond."
    elif event_type == "idle_tick":
        return "Idle check-in. No new events recently — reassess your strategy."
    elif event_type == "scheduled_wakeup":
        return "Your scheduled wakeup has fired."
    elif event_type == "final_minute":
        return "FINAL MINUTE WARNING. Only 60 seconds remain. Make your final bets now."
    elif event_type == "game_end":
        return "The game has ended. No more bets can be placed."
    return f"Event: {event_type}"
