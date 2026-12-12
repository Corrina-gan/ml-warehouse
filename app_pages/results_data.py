"""Best tuned scores for Q-learning, SARSA, REINFORCE, and PPO.

The comparison reads saved scores. Each algorithm contributes the training
seed inside its selected trial with the highest validation return. That is
the same checkpoint the warehouse simulation plays. The seed table also
lists the other training seeds from that trial.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from environment.config import (
    ACTION_NAMES,
    ENV_ID,
    EVAL_SEEDS,
    GAMMA,
    HIDDEN,
    SEEDS,
    TOTAL_ENV_STEPS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"

# The reported run is the best tuned checkpoint, not the default in results/official.
ALGORITHMS = (
    {"name": "Q-learning", "key": "qlearning"},
    {"name": "SARSA", "key": "sarsa"},
    {"name": "REINFORCE", "key": "reinforce"},
    {"name": "PPO", "key": "ppo"},
)
TIME_KEYS = ("elapsed_seconds", "train_seconds", "duration_seconds")
MOVING_AVERAGE = 10
COMPARISON_METRICS = {
    "team_return_mean": "Mean team reward",
    "team_return_std": "Average episode reward SD",
    "success_rate": "Success rate",
    "blocked_forward_rate": "Blocked-forward rate",
    "deliveries_mean": "Mean deliveries",
}


def _saved_csv(path):
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def load_official_comparisons():
    """Held-out comparison tables from results/official, results/baseline, and results/ensemble."""
    comparisons = {
        item["name"]: _saved_csv(RESULTS / "official" / item["key"] / "comparison.csv")
        for item in ALGORITHMS
    }
    baseline = RESULTS / "baseline" / "random_policy_summary.csv"
    random = pd.DataFrame([_read_summary(baseline)]) if baseline.is_file() else pd.DataFrame()
    return comparisons, random, _saved_csv(RESULTS / "ensemble" / "comparison.csv")


def load_held_out_comparison(runs):
    """Load final scores for the selected trials on the shared test protocol."""
    trials = {run["name"]: run["trial"] for run in runs}
    rows = []
    for item in ALGORITHMS:
        name = item["name"]
        path = RESULTS / "tuning" / item["key"] / "final.json"
        try:
            score = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            name not in trials
            or score.get("trial") != trials[name]
            or score.get("steps") != TOTAL_ENV_STEPS
            or score.get("training_seeds") != list(SEEDS)
            or score.get("evaluation_seeds") != list(EVAL_SEEDS)
        ):
            continue
        mean_return = score.get("team_return_mean")
        if isinstance(mean_return, (int, float)) and np.isfinite(mean_return):
            rows.append({
                "Algorithm": name,
                "Trial": trials[name],
                "Mean team return": mean_return,
            })
    return sorted(rows, key=lambda row: -row["Mean team return"])


def load_default_test_returns():
    """Average default-policy returns on the shared held-out episodes."""
    returns = {}
    for item in ALGORITHMS:
        root = RESULTS / "official" / item["key"]
        seed_means = []
        for seed in SEEDS:
            episodes = _saved_csv(root / f"seed_{seed}" / "final_episodes.csv")
            if not {"seed", "team_return"}.issubset(episodes.columns):
                break
            if episodes["seed"].tolist() != list(EVAL_SEEDS):
                break
            rewards = pd.to_numeric(episodes["team_return"], errors="coerce")
            if not np.isfinite(rewards).all():
                break
            seed_means.append(rewards.mean())
        if len(seed_means) == len(SEEDS):
            returns[item["name"]] = float(np.mean(seed_means))
    return returns


def load_official_learning_curves():
    """Held-out reward during training of the default runs, from results/official eval logs."""
    logs = []
    for item in ALGORITHMS:
        for seed in SEEDS:
            path = RESULTS / "official" / item["key"] / f"seed_{seed}" / "eval_log.csv"
            log = _saved_csv(path)
            if {"env_steps", "team_return_mean"}.issubset(log.columns):
                scores = log[["env_steps", "team_return_mean"]].apply(pd.to_numeric, errors="coerce")
                scores = scores.dropna().loc[lambda rows: rows["env_steps"].between(0, TOTAL_ENV_STEPS)]
                logs.append(scores.drop_duplicates("env_steps", keep="last").assign(Algorithm=item["name"]))
    if not logs:
        return pd.DataFrame()
    return (
        pd.concat(logs, ignore_index=True)
        .groupby(["Algorithm", "env_steps"], as_index=False)
        .agg(**{
            "Mean team reward": ("team_return_mean", "mean"),
            "Training seeds": ("team_return_mean", "count"),
        })
    )


def build_report():
    """Scores, episode returns, and training curves for the results page.

    Each algorithm uses its selected tuning trial and the training seed with
    the highest validation return.
    """
    algorithms = [_load_algorithm(item["name"], item["key"]) for item in ALGORITHMS]
    return {
        "algorithms": algorithms,
        "random": _load_random(),
        "long_ppo": _load_long_ppo(),
    }


def measure_untrained_deliveries(algorithm, training_seed, seeds):
    """Measure delivery performance without loading any trained weights."""
    from app_pages.warehouse_view import _untrained_agent
    from shared.evaluation import evaluate, seed_action_rng

    seed_action_rng(training_seed)
    agent = _untrained_agent(algorithm, training_seed)
    return evaluate(agent.choose_actions, seeds=seeds)["deliveries_mean"]


def measure_action_counts(algorithm, weights_path, weights_mtime, seeds):
    """Count greedy choices from both robots before the movement guard runs."""
    from analysis.saved_policy import _load
    from shared.evaluation import evaluate

    # The checkpoint timestamp is part of the results page's cache key.
    del weights_mtime
    choose_actions = _load(algorithm, weights_path).act_greedy
    counts = [0] * len(ACTION_NAMES)

    def count_actions(observations):
        """Count each greedy action from both robots, then return those actions so the episode continues."""
        actions = choose_actions(observations)
        for action in actions:
            counts[int(action)] += 1
        return actions

    evaluate(count_actions, seeds=seeds)
    return counts


def judgments(report):
    """Names for the final evaluation, computed from the best tuned runs."""
    official = [item for item in report["algorithms"] if item["status"] == "official"]
    missing = [item["name"] for item in report["algorithms"] if item["status"] == "missing"]
    excluded = [item for item in report["algorithms"] if item["status"] == "excluded"]
    if not official:
        return {
            "best_name": "No completed run",
            "best_detail": "None of the algorithms has a saved 100,000-step result.",
            "consistent_name": "No completed run",
            "consistent_detail": "Consistency needs the evaluation episodes from a finished run.",
            "success_name": "No completed run",
            "success_detail": "Success rate needs a finished run.",
            "fastest_name": "Not recorded",
            "fastest_detail": "Training time is not compared until a finished run records it.",
            "conclusion": _conclusion(official, missing, excluded, None, None, False),
        }

    best_value = max(item["mean_return"] for item in official)
    best = [item["name"] for item in official if item["mean_return"] == best_value]
    consistent_value = min(item["return_std"] for item in official)
    consistent = [item["name"] for item in official if item["return_std"] == consistent_value]
    flat_zero = best_value == 0 and consistent_value == 0
    timed = [item for item in official if item["train_seconds"] is not None]
    fastest = None
    fastest_value = None
    if timed:
        fastest_value = min(item["train_seconds"] for item in timed)
        fastest = [item["name"] for item in timed if item["train_seconds"] == fastest_value]

    success_value = max(item["success_rate"] for item in official)
    success = [
        item["name"]
        for item in sorted(
            official,
            key=lambda item: (-float(item["mean_return"]), item["name"]),
        )
        if abs(item["success_rate"] - success_value) < 1e-9
    ]
    return {
        "best_name": _join(best),
        "best_detail": _best_detail(report, best_value),
        "success_name": f"{success_value:.0%}",
        "success_detail": _success_detail(success, success_value),
        "consistent_name": _join(consistent),
        "consistent_detail": _consistent_detail(
            official, consistent, consistent_value, best_value, flat_zero
        ),
        "fastest_name": "Not recorded" if fastest is None else _join(fastest),
        "fastest_detail": _fastest_detail(official, timed, fastest_value),
        "conclusion": _conclusion(
            official,
            missing,
            excluded,
            best,
            best_value,
            flat_zero,
        ),
    }


def _seed_rank(item):
    """Same order as the search: higher return, then success, then tighter spread."""
    return (
        float(item["team_return_mean"]),
        float(item.get("success_rate") or 0.0),
        -float(item.get("team_return_std") or 0.0),
        -float(item.get("blocked_forward_rate") or 0.0),
        -int(item["seed"]),
    )


def _best_checkpoint(key):
    """Selected trial and its best training seed, or None when the search is absent."""
    best_path = RESULTS / "tuning" / key / "best.json"
    if not best_path.is_file():
        return None
    selected = json.loads(best_path.read_text(encoding="utf-8"))
    trial = int(selected["trial"])
    winner = max(selected["per_seed"], key=_seed_rank)
    seed = int(winner["seed"])
    directory = RESULTS / "tuning" / key / f"trial_{trial:02d}" / f"seed_{seed}"
    return {
        "trial": trial,
        "seed": seed,
        "directory": directory,
        "eval_seeds": [int(value) for value in selected["validation_seeds"]],
        "gamma": (selected.get("tuned") or {}).get("gamma", GAMMA),
        "folder": f"tuning/{key}/trial_{trial:02d}/seed_{seed}",
        "per_seed": list(selected.get("per_seed") or []),
    }


def _load_algorithm(name, key):
    """Scores, episodes, and the training log for one algorithm's best tuned checkpoint.

    That checkpoint is the training seed with the highest validation return
    inside the selected trial in results/tuning, not the default run in
    results/official.
    """
    chosen = _best_checkpoint(key)
    if chosen is None:
        return {"name": name, "folder": f"tuning/{key}", "status": "missing", "reason": ""}
    folder = chosen["folder"]
    directory = chosen["directory"]
    seed = chosen["seed"]
    problems = []
    episodes = []
    training = []
    times = []
    protocol_path = directory / "protocol.json"
    summary_path = directory / "final_summary.csv"
    episode_path = directory / "final_episodes.csv"
    if not protocol_path.is_file() or not summary_path.is_file() or not episode_path.is_file():
        problems.append(f"trial {chosen['trial']} seed {seed} is missing its final score")
    else:
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        problems.extend(_protocol_problems(protocol, seed, chosen["gamma"]))
        summary = _read_summary(summary_path)
        if summary.get("env_id") != ENV_ID:
            problems.append(f"seed {seed} scored {summary.get('env_id', 'an unknown environment')}")
        played = pd.read_csv(episode_path)
        if list(played["seed"].astype(int)) != chosen["eval_seeds"]:
            problems.append(f"seed {seed} used different validation seeds")
        played = played.copy()
        played["algorithm"] = name
        played["run_seed"] = seed
        episodes.append(played)
        recorded = _recorded_seconds(protocol)
        if recorded is not None:
            times.append(recorded)
        log_path = directory / "training_log.csv"
        if log_path.is_file():
            log = pd.read_csv(log_path)
            log["algorithm"] = name
            log["run_seed"] = seed
            training.append(log)

    if problems or len(episodes) != 1:
        reason = "; ".join(problems) if problems else "the best tuned checkpoint is missing"
        return {"name": name, "folder": folder, "status": "excluded", "reason": reason}

    played = pd.concat(episodes, ignore_index=True)
    returns = played["team_return"].astype(float)
    deliveries = played["deliveries"].astype(float)
    successes = deliveries > 0
    seed_returns = played.groupby("run_seed")["team_return"].mean()
    curve = pd.concat(training, ignore_index=True) if training else None
    train_seconds = None if not times else float(np.mean(times))
    train_time_estimated = False
    if train_seconds is None:
        sampled = _sample_time(directory)
        if sampled is not None:
            train_seconds = sampled
            train_time_estimated = True
    return {
        "name": name,
        "folder": folder,
        "status": "official",
        "reason": "",
        "trial": chosen["trial"],
        "run_seed": seed,
        "eval_seeds": chosen["eval_seeds"],
        "steps": TOTAL_ENV_STEPS,
        "mean_return": float(returns.mean()),
        "mean_deliveries": float(deliveries.mean()),
        "success_rate": float(successes.mean()),
        "mean_episode_length": summary.get("length_mean"),
        "blocked_forward_rate": summary.get("blocked_forward_rate"),
        "return_std": float(returns.std(ddof=1)) if len(returns) > 1 else 0.0,
        "seed_return_std": float(seed_returns.std(ddof=1)) if len(seed_returns) > 1 else 0.0,
        "episode_count": int(len(played)),
        "train_seconds": train_seconds,
        "train_time_estimated": train_time_estimated,
        "timed_seeds": len(times),
        "episodes": played,
        "seed_rows": _all_seed_rows(name, key, chosen),
        "training": curve,
        "nonzero_rollouts": _nonzero_rollouts(curve),
        "rollout_count": 0 if curve is None else int(len(curve)),
    }


def _all_seed_rows(name, key, chosen):
    """Scores and training time for every seed in the selected trial."""
    trial = int(chosen["trial"])
    best_seed = int(chosen["seed"])
    recorded = list(chosen.get("per_seed") or [])
    if not recorded:
        recorded = [{"seed": best_seed}]
    rows = []
    for item in sorted(recorded, key=lambda row: int(row["seed"])):
        seed = int(item["seed"])
        directory = RESULTS / "tuning" / key / f"trial_{trial:02d}" / f"seed_{seed}"
        summary_path = directory / "final_summary.csv"
        if summary_path.is_file():
            summary = _read_summary(summary_path)
            mean_return = float(summary["team_return_mean"])
            success = float(summary["success_rate"])
            spread = float(summary.get("team_return_std") or 0.0)
            deliveries = float(summary.get("deliveries_mean") or mean_return)
        else:
            mean_return = float(item.get("team_return_mean") or 0.0)
            success = float(item.get("success_rate") or 0.0)
            spread = float(item.get("team_return_std") or 0.0)
            deliveries = float(item.get("deliveries_mean") or mean_return)
        seconds = None
        protocol_path = directory / "protocol.json"
        if protocol_path.is_file():
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
            seconds = _recorded_seconds(protocol)
        rows.append(
            {
                "Algorithm": name,
                "Training seed": seed,
                "Trial": trial,
                "Best checkpoint": seed == best_seed,
                "Mean team return": mean_return,
                "Mean deliveries": deliveries,
                "Success rate": success,
                "Reward std": spread,
                "Training seconds": seconds,
            }
        )
    return rows


def _protocol_problems(protocol, seed, expected_gamma):
    """Mismatches that exclude a tuned seed: step budget, discount, or hidden-layer size."""
    settings = protocol.get("settings") or {}
    steps = settings.get("total_env_steps", protocol.get("total_env_steps"))
    gamma = settings.get("gamma", protocol.get("gamma"))
    hidden = settings.get("hidden", protocol.get("hidden"))
    problems = []
    if steps != TOTAL_ENV_STEPS:
        shown = "an unrecorded step count" if steps is None else f"{int(steps):,} environment steps"
        problems.append(f"seed {seed} used {shown}")
    if gamma is not None and float(gamma) != float(expected_gamma):
        problems.append(f"seed {seed} used discount {gamma}, expected {expected_gamma}")
    if hidden is not None and tuple(hidden) != tuple(HIDDEN):
        problems.append(f"seed {seed} used hidden layers {tuple(hidden)}")
    return problems


def _sample_time(root):
    path = root / "training_time.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    seconds = payload.get("elapsed_seconds")
    if seconds is None:
        return None
    return float(seconds)


def _recorded_seconds(protocol):
    settings = protocol.get("settings") or {}
    for key in TIME_KEYS:
        if key in protocol:
            return float(protocol[key])
        if key in settings:
            return float(settings[key])
    return None


def _nonzero_rollouts(curve):
    if curve is None or "team_reward_sum" not in curve.columns:
        return None
    counts = {}
    for seed, group in curve.groupby("run_seed"):
        counts[int(seed)] = int((group["team_reward_sum"].astype(float) > 0).sum())
    return counts


def _load_random():
    """Random-policy returns on the shared held-out episodes, from results/baseline."""
    episode_path = RESULTS / "baseline" / "random_policy_episodes.csv"
    if not episode_path.is_file():
        return None
    played = pd.read_csv(episode_path)
    if list(played["seed"].astype(int)) != list(EVAL_SEEDS):
        return None
    returns = played["team_return"].astype(float)
    deliveries = played["deliveries"].astype(float)
    successes = deliveries > 0
    summary_path = episode_path.with_name("random_policy_summary.csv")
    summary = _read_summary(summary_path) if summary_path.is_file() else {}
    return {
        "name": "Random",
        "mean_return": float(returns.mean()),
        "mean_deliveries": float(deliveries.mean()),
        "success_rate": float(successes.mean()),
        "mean_episode_length": summary.get("length_mean"),
        "blocked_forward_rate": summary.get("blocked_forward_rate"),
        "return_std": float(returns.std(ddof=1)) if len(returns) > 1 else 0.0,
        "seed_return_std": None,
        "episode_count": int(len(played)),
        "episodes": played,
    }


def _load_long_ppo():
    """Mean return of the longer PPO run in results/ppo_long when it did not use the shared step budget."""
    root = RESULTS / "ppo_long"
    comparison = root / "comparison.csv"
    if not comparison.is_file():
        return None
    steps = set()
    for seed in SEEDS:
        protocol_path = root / f"seed_{seed}" / "protocol.json"
        if not protocol_path.is_file():
            return None
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        settings = protocol.get("settings") or {}
        steps.add(settings.get("total_env_steps"))
    if len(steps) != 1:
        return None
    step_count = steps.pop()
    if step_count in (None, TOTAL_ENV_STEPS):
        return None
    scores = pd.read_csv(comparison)
    return {
        "steps": int(step_count),
        "mean_return": float(scores["team_return_mean"].astype(float).mean()),
    }


def _read_summary(path):
    frame = pd.read_csv(path)
    values = {}
    for row in frame.itertuples(index=False):
        text = str(row.value)
        try:
            values[str(row.metric)] = float(text)
        except ValueError:
            values[str(row.metric)] = text
    values["env_id"] = _raw_metric(frame, "env_id")
    return values


def _raw_metric(frame, metric):
    match = frame.loc[frame["metric"] == metric, "value"]
    if match.empty:
        return None
    return str(match.iloc[0])


def _best_detail(report, best_value):
    detail = f"Highest average reward of {best_value:.2f}."
    random_floor = report["random"]
    if random_floor is not None and random_floor["mean_return"] == best_value:
        detail += " The random policy has the same mean."
    return detail


def _success_detail(names, success_value):
    if success_value == 0:
        return "No saved run completed a delivery."
    return f"Achieved by {_join(names)}."


def _consistent_detail(official, consistent, consistent_value, best_value, flat_zero):
    """Validation-card sentence for the lowest reward spread among the best tuned checkpoints."""
    if flat_zero:
        return "Every evaluation episode returned 0, so the standard deviation is 0."
    names = set(consistent)
    weak = []
    for item in official:
        if item["name"] not in names:
            continue
        low_success = item["success_rate"] < 0.5
        low_reward = best_value > 0 and item["mean_return"] < 0.25 * best_value
        if low_success or low_reward:
            weak.append(item["name"])
    detail = f"SD of {consistent_value:.2f}"
    if weak and len(weak) == len(names):
        return detail + ", but low delivery performance."
    return detail + "."


def _low_delivery(item, best_value):
    return best_value > 0 and float(item["mean_return"]) < 0.25 * best_value


def _conclusion(official, missing, excluded, best, best_value, flat_zero):
    """Validation findings for the best tuned checkpoints, including missing and excluded algorithms."""
    sentences = []
    if missing:
        noun = _join(missing)
        verb = "has" if len(missing) == 1 else "have"
        sentences.append(
            f"{noun} {verb} no saved run on the 100,000-step protocol, so the ranking leaves "
            f"{'it' if len(missing) == 1 else 'them'} out."
        )
    for item in excluded:
        sentences.append(f"{item['name']} is left out of the charts because {item['reason']}.")
    if not official:
        if flat_zero:
            sentences.append("Every saved evaluation episode returned 0.")
        return " ".join(sentences) or "None of the algorithms has a saved 100,000-step result yet."

    by_name = {item["name"]: item for item in official}
    leaders = [by_name[name] for name in best if name in by_name]
    lead = leaders[0]
    lead_names = _join(best)
    verb = "is" if len(best) == 1 else "are"
    opening = (
        f"{lead_names} {verb} the strongest choice for delivery performance. "
        f"The best checkpoint averages a team reward of {best_value:.2f} "
        f"and delivers on {lead['success_rate']:.0%} of validation runs."
    )
    if len(leaders) == 1 and lead.get("train_seconds") is not None:
        minutes = lead["train_seconds"] / 60
        if lead.get("train_time_estimated"):
            opening += f" Training that checkpoint is estimated at {minutes:.1f} minutes."
        else:
            opening += f" Training that checkpoint takes {minutes:.1f} minutes."
    sentences.append(opening)

    timed = [item for item in official if item["train_seconds"] is not None]
    fastest_names = []
    fastest_item = None
    if timed:
        fastest_item = min(timed, key=lambda item: item["train_seconds"])
        fastest_value = fastest_item["train_seconds"]
        fastest_names = [
            item["name"] for item in timed if item["train_seconds"] == fastest_value
        ]
        if lead["name"] not in fastest_names:
            if fastest_item["success_rate"] >= 0.999:
                delivery = "and also delivers on every validation run"
            else:
                delivery = f"with a success rate of {fastest_item['success_rate']:.0%}"
            estimated = "an estimated " if fastest_item.get("train_time_estimated") else ""
            if len(fastest_names) == 1:
                opener = f"{fastest_names[0]} is the faster alternative: it finishes in"
            else:
                opener = f"{_join(fastest_names)} are the faster alternatives: they finish in"
            sentences.append(
                f"{opener} {estimated}{fastest_item['train_seconds'] / 60:.1f} minutes {delivery}. "
                f"Its best average reward is {fastest_item['mean_return']:.2f}."
            )

    named = set(best) | set(fastest_names)
    weak = [item for item in official if _low_delivery(item, best_value)]
    weak_names = {item["name"] for item in weak}
    middle = [
        item
        for item in official
        if item["name"] not in named and item["name"] not in weak_names
    ]
    if middle:
        bits = [
            (
                f"{item['name']} averages {item['mean_return']:.2f} "
                f"with a success rate of {item['success_rate']:.0%}"
            )
            for item in middle
        ]
        sentences.append(_join(bits) + ".")
    if len(weak) == 1:
        item = weak[0]
        sentences.append(
            f"{item['name']} stays near zero deliveries: "
            f"its best average reward is {item['mean_return']:.2f}."
        )
    elif weak:
        shown = _join(f"{item['name']} ({item['mean_return']:.2f})" for item in weak)
        sentences.append(f"{shown} stay near zero deliveries on this warehouse.")

    seed_rows = lead.get("seed_rows") or []
    if len(seed_rows) > 1 and best_value is not None:
        others = sorted(
            float(row["Mean team return"])
            for row in seed_rows
            if not row["Best checkpoint"]
        )
        if others and max(abs(value - best_value) for value in others) >= 5:
            shown = _join(f"{value:.2f}" for value in others)
            noun = "seed averages" if len(others) == 1 else "seeds average"
            count = len(seed_rows)
            count_text = {2: "two", 3: "three"}.get(count, str(count))
            sentences.append(
                f"Those headline scores use the best of {count_text} training seeds. "
                f"The other {lead['name']} {noun} {shown}."
            )
    if flat_zero:
        sentences.append("Every saved evaluation episode returned 0.")

    if fastest_item is not None and lead["name"] not in fastest_names:
        sentences.append(
            f"Choose {lead_names} when the goal is the highest delivery reward. "
            f"Choose {_join(fastest_names)} when a shorter training time matters "
            f"and a success rate of {fastest_item['success_rate']:.0%} is enough."
        )
    elif fastest_item is not None:
        sentences.append(
            f"Choose {lead_names}: it has the highest delivery reward and the shortest training time."
        )

    if any(item["train_seconds"] is None for item in official):
        sentences.append(
            "Some result files do not record wall-clock training time, so those algorithms "
            "are left out of the training-time comparison."
        )
    elif any(item.get("train_time_estimated") for item in official):
        sentences.append(
            "Training time is estimated from a short sample of each training loop, "
            "scaled to 100,000 steps, because those saved runs did not store a clock."
        )
    return " ".join(sentences)


def _fastest_detail(official, timed, fastest_value):
    """Validation-card sentence for the shortest training time among the best tuned checkpoints."""
    if not timed:
        return "The tuned result files do not record wall-clock training time."
    minutes = fastest_value / 60
    if all(item.get("train_time_estimated") for item in timed):
        shown = f"Estimated training time of {minutes:.1f} minutes."
    else:
        shown = f"Training time of {minutes:.1f} minutes."
    missing_time = [item["name"] for item in official if item["train_seconds"] is None]
    if missing_time:
        verb = "has" if len(missing_time) == 1 else "have"
        return shown + f" {_join(missing_time)} {verb} no recorded time."
    return shown


def _join(names):
    names = list(names)
    if not names:
        return "None"
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])}, and {names[-1]}"


def best_saved_policy(report):
    """The saved algorithm with the highest evaluation mean team return.

    This reads the same best tuned checkpoints as the results page. A tie
    keeps the higher success rate, then the smaller spread of episode
    returns, then the listed algorithm order. Returns None when no completed
    run is saved.
    """
    official = [item for item in report["algorithms"] if item["status"] == "official"]
    if not official:
        return None
    order = {item["name"]: index for index, item in enumerate(ALGORITHMS)}
    ranked = sorted(
        official,
        key=lambda item: (
            -float(item["mean_return"]),
            -float(item["success_rate"]),
            float(item["return_std"]),
            order.get(item["name"], len(order)),
        ),
    )
    winner = ranked[0]
    best_return = float(winner["mean_return"])
    tied = [item["name"] for item in official if float(item["mean_return"]) == best_return]
    return {
        "name": winner["name"],
        "mean_return": best_return,
        "success_rate": float(winner["success_rate"]),
        "return_std": float(winner["return_std"]),
        "tied": tied,
    }
