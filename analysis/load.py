"""
JSONL → DataFrame helpers for minority game analysis.
"""
import json
from pathlib import Path
from typing import Iterator

import pandas as pd


def iter_events(jsonl_path: str) -> Iterator[dict]:
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_game(jsonl_path: str) -> dict[str, pd.DataFrame]:
    """
    Load a single game JSONL into a dict of DataFrames keyed by event type.
    """
    events: dict[str, list[dict]] = {}
    for ev in iter_events(jsonl_path):
        etype = ev.pop("event")
        events.setdefault(etype, []).append(ev)

    return {k: pd.DataFrame(v) for k, v in events.items()}


def load_experiment(log_dir: str, experiment_name: str) -> dict[str, pd.DataFrame]:
    """
    Load all runs matching an experiment name into combined DataFrames.
    Adds a 'run_id' column extracted from the filename.
    """
    log_path = Path(log_dir)
    files = sorted(log_path.glob(f"{experiment_name}_run*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No files matching '{experiment_name}_run*.jsonl' in {log_dir}")

    all_events: dict[str, list[dict]] = {}
    for fpath in files:
        # Extract run_id from filename: experiment_name_runXXX_timestamp.jsonl
        stem = fpath.stem
        parts = stem.split("_run")
        run_id = int(parts[-1].split("_")[0]) if len(parts) > 1 else 0

        for ev in iter_events(str(fpath)):
            etype = ev.pop("event")
            ev["run_id"] = run_id
            ev["source_file"] = fpath.name
            all_events.setdefault(etype, []).append(ev)

    return {k: pd.DataFrame(v) for k, v in all_events.items()}


# ------------------------------------------------------------------ #
# Derived metrics                                                      #
# ------------------------------------------------------------------ #

def compute_market_symmetry(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Final A/B ratio per run."""
    ge = dfs.get("game_end", pd.DataFrame())
    if ge.empty:
        return pd.DataFrame()
    ge = ge.copy()
    ge["total_pool"] = ge["total_A"] + ge["total_B"]
    ge["A_fraction"] = ge["total_A"] / ge["total_pool"].replace(0, float("nan"))
    ge["deviation_from_50_50"] = (ge["A_fraction"] - 0.5).abs()
    return ge[["run_id", "total_A", "total_B", "winner", "A_fraction", "deviation_from_50_50"]]


def compute_bet_timing(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bet volume in final 10% of game vs rest."""
    bets = dfs.get("bet_placed", pd.DataFrame())
    ge = dfs.get("game_end", pd.DataFrame())
    if bets.empty or ge.empty:
        return pd.DataFrame()

    # Get duration from game_start
    gs = dfs.get("game_start", pd.DataFrame())
    duration = 600
    if not gs.empty and "config" in gs.columns:
        cfg = gs.iloc[0]["config"]
        if isinstance(cfg, dict):
            duration = cfg.get("duration_seconds", 600)

    bets = bets.copy()
    cutoff = duration * 0.9
    bets["final_10pct"] = bets["timestamp"] >= cutoff
    return bets.groupby(["run_id", "final_10pct"])["amount"].sum().unstack(fill_value=0)


def compute_per_agent_stats(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Aggregated per-agent stats across runs."""
    bets = dfs.get("bet_placed", pd.DataFrame())
    ge = dfs.get("game_end", pd.DataFrame())
    msgs = dfs.get("chat_message", pd.DataFrame())

    rows = []
    if not ge.empty:
        for _, row in ge.iterrows():
            run_id = row.get("run_id", 0)
            payouts = row.get("payouts_by_agent", {})
            if isinstance(payouts, dict):
                for agent, payout in payouts.items():
                    agent_bets = bets[(bets["run_id"] == run_id) & (bets["agent"] == agent)] if not bets.empty else pd.DataFrame()
                    agent_msgs = msgs[(msgs["run_id"] == run_id) & (msgs["sender"] == agent)] if not msgs.empty else pd.DataFrame()
                    rows.append({
                        "run_id": run_id,
                        "agent": agent,
                        "final_payout": payout,
                        "n_bets": len(agent_bets),
                        "total_bet": agent_bets["amount"].sum() if not agent_bets.empty else 0,
                        "n_messages": len(agent_msgs),
                    })

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def compute_message_frequency(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    msgs = dfs.get("chat_message", pd.DataFrame())
    if msgs.empty:
        return pd.DataFrame()
    return msgs.groupby(["run_id", "sender"]).size().reset_index(name="message_count")
