"""Read the saved baselines and shortlist two learners for tuning.

The shortlist compares Q-learning, SARSA, REINFORCE, and PPO on the
requirement criteria: effectiveness, reliability, learning speed,
interpretability, and adaptability to the other warehouses. It reads
saved logs and does not train. Tuning uses the two keys it returns.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from environment.config import N_ACTIONS, SEEDS, TOTAL_ENV_STEPS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"

# Uniform categorical entropy. A learned policy near this value has not
# separated the actions, so greedy argmax is a thin preference.
UNIFORM_ENTROPY = math.log(N_ACTIONS)
SHORTLIST_SIZE = 2
EARLY_FROM = 20_000
EARLY_TO = 50_000

ALGORITHMS = (
    {
        "name": "Q-learning",
        "key": "qlearning",
        "baselines": ("six_action/qlearning", "qlearning", "official/qlearning"),
        "family": "Off-policy temporal difference",
        "stores": "One shared Q-table on a compact state",
        "exploration": "Epsilon-greedy, decaying from 1.0 to 0.05",
        "readable": True,
    },
    {
        "name": "SARSA",
        "key": "sarsa",
        "baselines": ("six_action/sarsa", "sarsa", "official/sarsa"),
        "family": "On-policy temporal difference",
        "stores": "One shared Q-table on a compact state",
        "exploration": "Epsilon-greedy, decaying from 1.0 to 0.05",
        "readable": True,
    },
    {
        "name": "REINFORCE",
        "key": "reinforce",
        "baselines": ("six_action/reinforce", "official/reinforce"),
        "family": "Episodic policy gradient",
        "stores": "One shared categorical policy, no critic",
        "exploration": "Sampled actions plus an entropy bonus",
        "readable": False,
    },
    {
        "name": "PPO",
        "key": "ppo",
        "baselines": ("six_action/ppo", "ppo", "official/ppo"),
        "family": "Actor-critic",
        "stores": "Shared actor and a value function",
        "exploration": "Sampled actions, clipped update, entropy bonus",
        "readable": False,
    },
)


def build_selection(results=RESULTS):
    """Tables and remarks for the saved official runs.

    Returns plain data and sentences computed from the files. The sentences
    change when a new log is saved, so the page does not keep a handwritten
    score that can drift from the CSVs.
    """
    per_seed = _per_seed(results)
    if per_seed.empty:
        return {
            "approaches": _approaches(),
            "per_seed": per_seed,
            "summary": pd.DataFrame(),
            "errors": pd.DataFrame(),
            "shortlist": [],
            "remarks": ["No official training log was found under results/."],
        }

    summary = _summarise(per_seed)
    errors = _errors(per_seed, summary)
    names, remarks = _shortlist(results)
    return {
        "approaches": _approaches(),
        "per_seed": per_seed,
        "summary": summary,
        "errors": errors,
        "shortlist": names,
        "remarks": remarks,
    }


def _approaches():
    return pd.DataFrame(
        [
            {
                "Algorithm": item["name"],
                "Learning approach": item["family"],
                "What is stored": item["stores"],
                "How it explores": item["exploration"],
            }
            for item in ALGORITHMS
        ]
    )


def shortlisted_keys(results=RESULTS):
    """Tune keys for the top two baselines. Raises when a baseline is missing."""
    table = _requirement_table(results)
    missing = [row["Algorithm"] for row in table.to_dict(orient="records") if not row["Complete"]]
    if missing or len(table) < len(ALGORITHMS):
        found = set(table.loc[table["Complete"], "Algorithm"])
        absent = [item["name"] for item in ALGORITHMS if item["name"] not in found]
        raise FileNotFoundError(
            "Tuning needs a finished baseline for every algorithm before it can shortlist two. "
            f"Missing: {_join(absent or missing)}."
        )
    return table.loc[table["Shortlisted"], "Key"].tolist()


def _baseline_root(results, folders):
    for folder in folders:
        root = results / folder
        if all((root / f"seed_{seed}" / "eval_log.csv").is_file() for seed in SEEDS):
            return root
    return None


def _per_seed(results):
    """One row per official 100,000-step run, from the saved training and eval logs."""
    rows = []
    for item in ALGORITHMS:
        root = _baseline_root(results, item["baselines"])
        if root is None:
            continue
        for seed in SEEDS:
            directory = root / f"seed_{seed}"
            log_path = directory / "training_log.csv"
            eval_path = directory / "eval_log.csv"
            if not log_path.is_file() or not eval_path.is_file():
                continue
            log = pd.read_csv(log_path)
            evaluated = pd.read_csv(eval_path)
            reward = log["team_reward_sum"].astype(float)
            steps = evaluated["env_steps"].astype(float)
            at_budget = evaluated.loc[steps == float(TOTAL_ENV_STEPS)]
            final = at_budget.iloc[-1] if not at_budget.empty else evaluated.iloc[-1]
            entropy = _tail_mean(log, "entropy")
            rows.append(
                {
                    "Algorithm": item["name"],
                    "Run seed": int(seed),
                    "Readable action values": item["readable"],
                    "Training deliveries": int((reward > 0).sum()),
                    "Training reward sum": float(reward.sum()),
                    "Greedy team return": float(final["team_return_mean"]),
                    "Blocked forward rate": float(final["blocked_forward_rate"]),
                    "Eval checkpoints": int(len(evaluated)),
                    "Checkpoints with a delivery": int(
                        (evaluated["team_return_mean"].astype(float) > 0).sum()
                    ),
                    "Final entropy": entropy,
                    "Final epsilon": _last(log, "epsilon"),
                }
            )
    return pd.DataFrame(rows)


def _tail_mean(log, column, count=5):
    if column not in log.columns or log.empty:
        return None
    values = log[column].astype(float).tail(count)
    return float(values.mean())


def _last(log, column):
    if column not in log.columns or log.empty:
        return None
    return float(log[column].iloc[-1])


def _summarise(per_seed):
    """Average each algorithm's official 100,000-step runs into one comparison row."""
    rows = []
    for name, group in per_seed.groupby("Algorithm", sort=False):
        entropy = group["Final entropy"].dropna()
        rows.append(
            {
                "Algorithm": name,
                "Greedy team return": float(group["Greedy team return"].mean()),
                "Training deliveries": int(group["Training deliveries"].sum()),
                "Seeds with a training delivery": int((group["Training deliveries"] > 0).sum()),
                "Run seeds": int(len(group)),
                "Mean blocked forward rate": float(group["Blocked forward rate"].mean()),
                "Blocked forward spread": float(group["Blocked forward rate"].max() - group["Blocked forward rate"].min()),
                "Final entropy": None if entropy.empty else float(entropy.mean()),
                "Readable action values": bool(group["Readable action values"].iloc[0]),
                "Checkpoints with a delivery": int(group["Checkpoints with a delivery"].sum()),
            }
        )
    return pd.DataFrame(rows)


def _errors(per_seed, summary):
    """Name the failure that the files actually show."""
    rows = []
    greedy = summary["Greedy team return"].astype(float)
    if len(greedy) and float(greedy.max()) == 0.0:
        rows.append(
            {
                "Error": "No held-out delivery",
                "Where it shows": "Final greedy evaluation of every run seed",
                "What the files show": (
                    "Mean team return is 0.00 and no evaluation checkpoint "
                    "recorded a delivery."
                ),
                "What to change next": (
                    "The behaviour policy, not the scorekeeper. A new metric "
                    "would not create a delivery the greedy policy missed."
                ),
            }
        )

    found = summary.loc[summary["Training deliveries"] > 0, "Algorithm"].tolist()
    if found and float(greedy.max()) == 0.0:
        rows.append(
            {
                "Error": "Training discoveries are not repeated",
                "Where it shows": ", ".join(found),
                "What the files show": (
                    "Exploration collected a team reward during training. "
                    "The greedy policy scored on the held-out seeds did not."
                ),
                "What to change next": (
                    "Keep more of the action that collected the reward when "
                    "exploration is turned off, or give that action a state "
                    "the table can match again."
                ),
            }
        )

    stuck = per_seed.loc[per_seed["Blocked forward rate"] >= 0.5]
    if not stuck.empty:
        detail = []
        for row in stuck.to_dict(orient="records"):
            detail.append(
                f"{row['Algorithm']} seed {int(row['Run seed'])} blocks "
                f"{row['Blocked forward rate']:.0%} of forward moves"
            )
        rows.append(
            {
                "Error": "Greedy forward into an obstacle",
                "Where it shows": "; ".join(detail),
                "What the files show": (
                    "A blocked forward stays in place and pays 0, so it looks "
                    "like any other step that does not deliver."
                ),
                "What to change next": (
                    "The sensor already shows the cell ahead. The other actions "
                    "still lose to forward, so the update has to raise those "
                    "actions after a blocked step instead of treating it as "
                    "just another zero reward."
                ),
            }
        )

    uniform = summary.dropna(subset=["Final entropy"])
    uniform = uniform.loc[uniform["Final entropy"] >= 0.95 * UNIFORM_ENTROPY]
    if not uniform.empty:
        shown = ", ".join(
            f"{row['Algorithm']} entropy {row['Final entropy']:.3f}"
            for row in uniform.to_dict(orient="records")
        )
        rows.append(
            {
                "Error": "Actions are not separated",
                "Where it shows": shown,
                "What the files show": (
                    f"A uniform choice over {N_ACTIONS} actions has entropy "
                    f"{UNIFORM_ENTROPY:.3f}. The saved policies are still near that."
                ),
                "What to change next": (
                    "The gradient rarely sees a delivery, so the entropy bonus "
                    "keeps the policy spread out. Greedy argmax then follows "
                    "a very small difference in the logits."
                ),
            }
        )
    return pd.DataFrame(rows)


def _shortlist(results):
    """Top two baselines under the requirement criteria."""
    table = _requirement_table(results)
    if table.empty or not bool(table["Complete"].all()):
        found = set(table.loc[table["Complete"], "Algorithm"]) if not table.empty else set()
        absent = [item["name"] for item in ALGORITHMS if item["name"] not in found]
        return [], [
            "The shortlist needs a finished baseline for every algorithm. "
            f"Missing: {_join(absent)}."
        ]
    names = table.loc[table["Shortlisted"], "Algorithm"].tolist()
    scored = [
        (
            f"{row['Algorithm']} return {row['Team return']:.2f}, "
            f"seed spread {row['Seed return spread']:.2f}, "
            f"success {row['Success rate']:.0%}, "
            f"deliveries {row['Deliveries']:.2f}, "
            f"early return {row['Early return']:.2f}, "
            f"other warehouses {row['Transfer deliveries']:.2f}"
        )
        for row in table.to_dict(orient="records")
    ]
    remarks = [
        (
            f"The shortlist is the top {SHORTLIST_SIZE}: {_join(names)}. "
            "Each algorithm is ranked on team return, success rate, and deliveries, "
            "on the spread of those returns across seeds, on the greedy return "
            f"from {EARLY_FROM:,} to {EARLY_TO:,} steps, on whether it stores a "
            "Q-table, and on mean deliveries when the saved policy is played on "
            "another warehouse layout. The lowest rank sum is first."
        ),
        f"Saved scores: {_join(scored)}.",
    ]
    return names, remarks


def _requirement_table(results):
    """Rank the official 100,000-step runs and mark the shortlisted algorithms."""
    transfer = _transfer_means(results)
    rows = []
    for item in ALGORITHMS:
        root = _baseline_root(results, item["baselines"])
        metrics = []
        if root is not None:
            metrics = [_seed_score(root / f"seed_{seed}") for seed in SEEDS]
        complete = len(metrics) == len(SEEDS)
        returns = [row["team_return"] for row in metrics]
        rows.append(
            {
                "Algorithm": item["name"],
                "Key": item["key"],
                "Complete": complete,
                "Team return": float(pd.Series(returns).mean()) if complete else math.nan,
                "Seed return spread": float(pd.Series(returns).std(ddof=1)) if complete and len(returns) > 1 else math.nan,
                "Success rate": float(pd.Series([row["success"] for row in metrics]).mean()) if complete else math.nan,
                "Deliveries": float(pd.Series([row["deliveries"] for row in metrics]).mean()) if complete else math.nan,
                "Early return": float(pd.Series([row["early_return"] for row in metrics]).mean()) if complete else math.nan,
                "Elapsed seconds": _mean_present(row["elapsed"] for row in metrics) if complete else math.nan,
                "Readable": 1.0 if item["readable"] else 0.0,
                "Transfer deliveries": float(transfer.get(item["name"], math.nan)),
            }
        )
    table = pd.DataFrame(rows)
    if table.empty or not bool(table["Complete"].all()):
        table["Rank sum"] = math.nan
        table["Shortlisted"] = False
        return table
    ranks = pd.DataFrame(index=table.index)
    for column, higher in (
        ("Team return", True),
        ("Success rate", True),
        ("Deliveries", True),
        ("Early return", True),
        ("Readable", True),
        ("Transfer deliveries", True),
        ("Seed return spread", False),
        ("Elapsed seconds", False),
    ):
        if not table[column].notna().all():
            continue
        ranks[column] = table[column].rank(ascending=not higher, method="min")
    table["Rank sum"] = ranks.sum(axis=1)
    ordered = table.sort_values(
        ["Rank sum", "Team return", "Transfer deliveries", "Readable"],
        ascending=[True, False, False, False],
    )
    chosen = set(ordered["Key"].head(SHORTLIST_SIZE))
    table["Shortlisted"] = table["Key"].isin(chosen)
    table["_order"] = table["Key"].map({key: index for index, key in enumerate(ordered["Key"])})
    return table.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def _seed_score(directory):
    """Greedy score at 100,000 steps for one official run, plus the early-window return."""
    evaluated = pd.read_csv(directory / "eval_log.csv")
    steps = evaluated["env_steps"].astype(float)
    at_budget = evaluated.loc[steps == float(TOTAL_ENV_STEPS)]
    final = at_budget.iloc[-1] if not at_budget.empty else evaluated.iloc[-1]
    window = evaluated.loc[(steps >= EARLY_FROM) & (steps <= EARLY_TO), "team_return_mean"].astype(float)
    protocol_path = directory / "protocol.json"
    elapsed = None
    if protocol_path.is_file():
        elapsed = json.loads(protocol_path.read_text(encoding="utf-8")).get("elapsed_seconds")
    return {
        "team_return": float(final["team_return_mean"]),
        "success": float(final["success_rate"]),
        "deliveries": float(final["deliveries_mean"]),
        "early_return": float(window.mean()) if not window.empty else math.nan,
        "elapsed": None if elapsed is None else float(elapsed),
    }


def _transfer_means(results):
    path = results / "reliability" / "conditions" / "summary.json"
    if not path.is_file():
        return {}
    report = json.loads(path.read_text(encoding="utf-8"))
    buckets = {}
    for row in report.get("transfer") or []:
        if not row.get("scored") or row.get("deliveries_mean") is None:
            continue
        buckets.setdefault(row["algorithm"], []).append(float(row["deliveries_mean"]))
    return {name: sum(values) / len(values) for name, values in buckets.items() if values}


def _mean_present(values):
    present = [float(value) for value in values if value is not None and not math.isnan(float(value))]
    if not present:
        return math.nan
    return sum(present) / len(present)


def _join(names):
    names = [str(name) for name in names]
    if not names:
        return "none"
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])}, and {names[-1]}"
