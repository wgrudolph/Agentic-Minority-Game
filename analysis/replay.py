"""
Human-readable terminal replay of a minority game JSONL log.

Usage:
    python3 analysis/replay.py logs/my_game.jsonl
    python3 analysis/replay.py logs/my_game.jsonl --speed 5    # 5× faster
    python3 analysis/replay.py logs/my_game.jsonl --no-scratchpad
    python3 analysis/replay.py logs/my_game.jsonl --no-delay   # instant
"""
import argparse
import json
import sys
import time
from pathlib import Path


# ── Rich imports ─────────────────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    from rich import box
    from rich.rule import Rule
    from rich.columns import Columns
    from rich.padding import Padding
except ImportError:
    print("Install rich first:  pip3 install rich")
    sys.exit(1)

console = Console()

# ── Colour palette (one per player, cycles) ──────────────────────────────────
PLAYER_COLOURS = [
    "bright_cyan",
    "bright_yellow",
    "bright_green",
    "bright_magenta",
    "bright_blue",
    "bright_red",
    "cyan",
    "yellow",
]


def _player_colour(agent_id: str, colour_map: dict[str, str]) -> str:
    if agent_id not in colour_map:
        idx = len(colour_map) % len(PLAYER_COLOURS)
        colour_map[agent_id] = PLAYER_COLOURS[idx]
    return colour_map[agent_id]


def _fmt_dollars(cents_or_dollars, is_cents: bool = True) -> str:
    v = cents_or_dollars / 100 if is_cents else cents_or_dollars
    return f"${v:,.2f}"


def _fmt_ts(ts: float) -> str:
    m = int(ts) // 60
    s = int(ts) % 60
    frac = ts - int(ts)
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s + frac:.1f}s"


def _ts_bar(ts: float, duration: float, width: int = 30) -> str:
    frac = min(ts / duration, 1.0) if duration > 0 else 0
    filled = int(frac * width)
    return f"[dim][[/dim][green]{'█' * filled}[/green][dim]{'░' * (width - filled)}][/dim]"


# ── Load events ───────────────────────────────────────────────────────────────

def load_events(path: str) -> list[dict]:
    events = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


# ── Header ────────────────────────────────────────────────────────────────────

def print_header(events: list[dict], path: str) -> tuple[dict, int, list[str]]:
    """Print game header. Returns (config, duration, agent_ids)."""
    gs = next((e for e in events if e.get("event") == "game_start"), None)
    config = gs.get("config", {}) if gs else {}
    agents_raw = gs.get("agents", []) if gs else []

    # agents_raw may be list[str] (agent_ids) from our logger
    agent_ids = agents_raw if agents_raw else []

    duration = config.get("duration_seconds", 600)
    budget = config.get("starting_budget_cents", 100_000) / 100
    n = config.get("n_agents", len(agent_ids))

    fname = Path(path).name
    title = Text(justify="center")
    title.append("MINORITY GAME REPLAY\n", style="bold white")
    title.append(f"{fname}\n", style="dim")
    title.append(
        f"{n} players  ·  {duration}s  ·  ${budget:,.0f} starting budget",
        style="dim",
    )

    console.print()
    console.print(Panel(title, border_style="bright_white", padding=(0, 4)))
    console.print()

    return config, duration, agent_ids


# ── Colour map setup ──────────────────────────────────────────────────────────

def _build_colour_map(agent_ids: list[str]) -> dict[str, str]:
    cm: dict[str, str] = {}
    for aid in agent_ids:
        _player_colour(aid, cm)
    return cm


# ── Individual event renderers ────────────────────────────────────────────────

def render_game_start(colour_map: dict, agent_ids: list[str]) -> None:
    console.print(Rule("[bold green]GAME START[/bold green]", style="green"))
    console.print()
    if agent_ids:
        console.print("  [bold]Players:[/bold]")
        for aid in agent_ids:
            c = colour_map.get(aid, "white")
            console.print(f"    [bold {c}]{aid}[/bold {c}]")
        console.print()


def render_chat_message(ev: dict, colour_map: dict, duration: float) -> None:
    sender = ev.get("sender", "?")
    text = ev.get("text", "")
    ts = ev.get("timestamp", 0.0)
    c = colour_map.get(sender, "white")
    ts_str = _fmt_ts(ts)
    bar = _ts_bar(ts, duration)

    console.print(
        f"  {bar} [dim]{ts_str:>7}[/dim]  "
        f"[bold {c}]{sender}[/bold {c}]  "
        f"[italic]\"{text}\"[/italic]"
    )


def render_bet(ev: dict, colour_map: dict, duration: float) -> None:
    agent = ev.get("agent", "?")
    option = ev.get("option", "?")
    amount = ev.get("amount", 0)
    total_A = ev.get("total_on_A", 0)
    total_B = ev.get("total_on_B", 0)
    remaining = ev.get("remaining_budget", 0)
    ts = ev.get("timestamp", 0.0)

    c = colour_map.get(agent, "white")
    opt_colour = "green" if option == "A" else "magenta"
    ts_str = _fmt_ts(ts)
    bar = _ts_bar(ts, duration)
    amount_str = _fmt_dollars(amount, is_cents=True)
    remaining_str = _fmt_dollars(remaining, is_cents=True)

    console.print(
        f"  {bar} [dim]{ts_str:>7}[/dim]  "
        f"[bold {c}]{agent}[/bold {c}] "
        f"bet [bold {opt_colour}]{amount_str} → {option}[/bold {opt_colour}]  "
        f"[dim](budget left: {remaining_str})[/dim]"
    )
    # Show running totals as a mini bar
    tot = total_A + total_B
    if tot > 0:
        a_frac = total_A / tot
        b_frac = total_B / tot
        w = 20
        a_w = int(a_frac * w)
        b_w = w - a_w
        a_bar = f"[green]{'█' * a_w}[/green]"
        b_bar = f"[magenta]{'█' * b_w}[/magenta]"
        ta = _fmt_dollars(total_A, is_cents=True)
        tb = _fmt_dollars(total_B, is_cents=True)
        console.print(
            f"  {'':>46}[dim]A {ta} [/dim]{a_bar}{b_bar}[dim] B {tb}[/dim]"
        )


def render_scratchpad(ev: dict, colour_map: dict, duration: float) -> None:
    agent = ev.get("agent_id", "?")
    current = ev.get("current", {})
    if not isinstance(current, dict):
        return
    c = colour_map.get(agent, "white")

    strategy = current.get("current_strategy", "").strip()
    notes = current.get("private_notes", "").strip()
    next_action = current.get("next_planned_action", "").strip()
    beliefs = current.get("beliefs_about_players", {})

    lines = []
    if strategy:
        lines.append(f"  [dim]Strategy:[/dim] {strategy[:120]}")
    if next_action:
        lines.append(f"  [dim]Next:[/dim]     {next_action[:120]}")
    if beliefs and isinstance(beliefs, dict):
        for other, belief in list(beliefs.items())[:3]:
            oc = colour_map.get(other, "white")
            lines.append(
                f"  [dim]Believes[/dim] [{oc}]{other}[/{oc}]: "
                f"{str(belief)[:100]}"
            )

    if lines:
        console.print(
            f"  [dim]             {'':>39}[bold {c}]{agent}[/bold {c}] 🧠 scratchpad[/dim]"
        )
        for line in lines:
            console.print(f"  {'':>46}[dim]{line}[/dim]")


def render_final_minute() -> None:
    console.print()
    console.print(Rule("[bold yellow]⚡ FINAL MINUTE ⚡[/bold yellow]", style="yellow"))
    console.print()


def render_game_end(ev: dict, colour_map: dict, config: dict, agent_ids: list[str]) -> None:
    total_A = ev.get("total_A", 0)
    total_B = ev.get("total_B", 0)
    winner = ev.get("winner")
    payouts = ev.get("payouts_by_agent", {})

    console.print()
    console.print(Rule("[bold white]GAME OVER[/bold white]", style="bright_white"))
    console.print()

    # Winner banner
    if winner == "tie":
        console.print(Panel("[bold yellow]🤝  TIE — everyone refunded[/bold yellow]",
                            border_style="yellow", padding=(0, 4)))
    elif winner:
        w_colour = "green" if winner == "A" else "magenta"
        ta = _fmt_dollars(total_A, is_cents=True)
        tb = _fmt_dollars(total_B, is_cents=True)
        console.print(Panel(
            f"[bold {w_colour}]🏆  OPTION {winner} WINS[/bold {w_colour}]\n"
            f"[dim]Total on A: {ta}   Total on B: {tb}[/dim]",
            border_style=w_colour, padding=(0, 4),
        ))
    else:
        console.print(Panel("[dim]No bets placed[/dim]", border_style="dim"))

    console.print()

    # Standings table
    starting = config.get("starting_budget_cents", 100_000) / 100

    table = Table(
        title="Final Standings",
        box=box.ROUNDED,
        border_style="bright_white",
        header_style="bold white",
        show_lines=True,
    )
    table.add_column("Player", style="bold")
    table.add_column("Payout", justify="right")
    table.add_column("Net P&L", justify="right")
    table.add_column("Result", justify="center")

    # Sort by payout descending
    sorted_agents = sorted(
        agent_ids or list(payouts.keys()),
        key=lambda a: payouts.get(a, 0),
        reverse=True,
    )

    for rank, aid in enumerate(sorted_agents):
        payout = payouts.get(aid, 0.0)
        pnl = payout - starting
        c = colour_map.get(aid, "white")

        pnl_str = f"+${pnl:,.2f}" if pnl >= 0 else f"-${abs(pnl):,.2f}"
        pnl_style = "green" if pnl > 0 else ("red" if pnl < 0 else "dim")

        medal = ["🥇", "🥈", "🥉"][rank] if rank < 3 else f"  {rank+1}."

        table.add_row(
            f"[{c}]{aid}[/{c}]",
            f"${payout:,.2f}",
            f"[{pnl_style}]{pnl_str}[/{pnl_style}]",
            medal,
        )

    console.print(table)
    console.print()


# ── Main replay loop ──────────────────────────────────────────────────────────

def replay(
    path: str,
    speed: float = 1.0,
    show_scratchpad: bool = True,
    no_delay: bool = False,
    show_reasoning: bool = False,
) -> None:
    events = load_events(path)
    if not events:
        console.print("[red]No events found in file.[/red]")
        return

    config, duration, agent_ids = print_header(events, path)
    colour_map = _build_colour_map(agent_ids)

    # Collect timeline events that have timestamps for pacing
    prev_wall = None
    prev_game_ts: float = 0.0

    final_minute_shown = False

    for ev in events:
        etype = ev.get("event")

        # ── Pacing ────────────────────────────────────────────────────────────
        game_ts = ev.get("timestamp", None)
        if game_ts is None:
            game_ts = ev.get("ts", None)

        if not no_delay and game_ts is not None and prev_wall is not None:
            delta_game = max(0.0, game_ts - prev_game_ts)
            delta_wall = delta_game / speed
            # Cap single sleep to 3s so it doesn't feel stuck
            time.sleep(min(delta_wall, 3.0 / speed))

        if game_ts is not None:
            prev_game_ts = game_ts
        prev_wall = time.monotonic()

        # ── Final minute marker ───────────────────────────────────────────────
        if (not final_minute_shown and game_ts is not None
                and duration > 0 and game_ts >= duration - 60):
            final_minute_shown = True
            render_final_minute()

        # ── Render ────────────────────────────────────────────────────────────
        if etype == "game_start":
            render_game_start(colour_map, agent_ids)

        elif etype == "chat_message":
            render_chat_message(ev, colour_map, duration)

        elif etype == "bet_placed":
            render_bet(ev, colour_map, duration)

        elif etype == "scratchpad_updated" and show_scratchpad:
            render_scratchpad(ev, colour_map, duration)

        elif etype == "agent_response" and show_reasoning:
            reasoning = ev.get("reasoning_text")
            agent = ev.get("agent_id", "?")
            if reasoning:
                c = colour_map.get(agent, "white")
                console.print(
                    f"\n  [dim][bold {c}]{agent}[/bold {c}] reasoning (truncated):\n"
                    f"  {reasoning[:300]}...[/dim]\n"
                )

        elif etype == "game_end":
            render_game_end(ev, colour_map, config, agent_ids)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Human-readable replay of a minority game JSONL log"
    )
    parser.add_argument("log", help="Path to game .jsonl file")
    parser.add_argument(
        "--speed", type=float, default=10.0,
        help="Playback speed multiplier (default: 10×)",
    )
    parser.add_argument(
        "--no-delay", action="store_true",
        help="Print everything instantly (no timing)",
    )
    parser.add_argument(
        "--no-scratchpad", action="store_true",
        help="Hide scratchpad updates",
    )
    parser.add_argument(
        "--reasoning", action="store_true",
        help="Show LLM reasoning text (very verbose)",
    )
    args = parser.parse_args()

    replay(
        path=args.log,
        speed=args.speed,
        show_scratchpad=not args.no_scratchpad,
        no_delay=args.no_delay,
        show_reasoning=args.reasoning,
    )


if __name__ == "__main__":
    main()
