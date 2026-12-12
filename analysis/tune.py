"""Search each algorithm on three training seeds, then score the winner.


The default 100,000-step runs in results/official stay where they are.
This module does not replace them. For each algorithm it:


1. Uses that algorithm's own 6 configurations. Trial 0 is the saved default.
2. Trains every configuration for 100,000 environment steps on run seeds 0, 1, and 2.
   Trial 0 is not trained again when the saved default matches these settings.
3. Records the mean and sample standard deviation of the validation scores.
   Every trial uses the same five episodes:
   VALIDATION_SEEDS = (2000000, 2000001, 2000002, 2000003, 2000004).
4. Selects the highest mean team return. A tie prefers the higher success
   rate, then the smaller spread, then the lower blocked-forward rate,
   then the earlier trial.
5. Scores the winning checkpoints again on the same held-out evaluation
   seeds as the default runs. That score does not train again, and it is
   not used to choose the configuration.


Pass ``all`` to tune Q-learning, SARSA, REINFORCE, and PPO. Each one gets
the same 6 trials. After every winner has a held-out score, the highest
mean team return is the tuned result. The default runs stay in
results/official.

Run from the project root:


    python -m analysis.tune --algorithm all --stage search
    python -m analysis.tune --algorithm all --stage final
"""


from __future__ import annotations


import argparse
import csv
import json
import math
import shutil
from dataclasses import replace
from itertools import product
from pathlib import Path


from algorithms.PPO.config import PPOSettings
from algorithms.PPO.ppo import load_agent as load_ppo
from algorithms.PPO.train import train_seed as train_ppo
from algorithms.QLEARNING.config import QLearningSettings
from algorithms.QLEARNING.qlearning import QLearningAgent
from algorithms.QLEARNING.train import train_seed as train_q_learning
from algorithms.REINFORCE.config import REINFORCESettings
from algorithms.REINFORCE.reinforce import load_agent as load_reinforce
from algorithms.REINFORCE.train import train_seed as train_reinforce
from algorithms.SARSA.config import SARSASettings
from algorithms.SARSA.sarsa import SARSAAgent
from algorithms.SARSA.train import train_seed as train_sarsa
from environment.config import (
    EVAL_EPISODES,
    EVAL_SEEDS,
    SEEDS,
    TOTAL_ENV_STEPS,
    TUNE_ENV_STEPS,
)
from analysis.selection import shortlisted_keys
from environment.environment import check_contract
from shared.evaluation import evaluate


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "tuning"


# Every search trial scores these five episodes, in this order. The list is
# not a prefix of a longer range, and a trial cannot substitute another count.
# These seeds stay away from the training episode seeds and from EVAL_SEEDS.
VALIDATION_SEEDS = (
    2_000_000,
    2_000_001,
    2_000_002,
    2_000_003,
    2_000_004,
)
# The same held-out episodes as the default runs. Selection uses
# VALIDATION_SEEDS, not these, and this score does not train again.
FINAL_EVAL_SEEDS = EVAL_SEEDS




def _load_qlearning(path):
    agent = QLearningAgent()
    agent.load(path)
    return agent




def _load_sarsa(path):
    agent = SARSAAgent()
    agent.load(path)
    return agent


# The four algorithms compared after tuning, in results-page order.
ALL_KEYS = ("qlearning", "sarsa", "reinforce", "ppo")


# Trial 0 is the saved default, so a tie can keep it. Each later trial changes
# one setting. Six trials, and the same keys on every row of that algorithm.
# GLIE is the harmonic schedule in scheduled_epsilon, epsilon_start / (episode + 1).
# A floor of 0 on the decaying schedule would not be that rule.
SEARCH = {
    "sarsa": {
        "name": "SARSA",
        "settings": SARSASettings,
        "train": train_sarsa,
        "checkpoint": "sarsa.npz",
        "load": _load_sarsa,
        "official": "sarsa",
        "trials": [
            {"alpha": 0.1, "gamma": 0.99, "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_schedule": "decaying"},
            {"alpha": 0.05, "gamma": 0.99, "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_schedule": "decaying"},
            {"alpha": 0.2, "gamma": 0.99, "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_schedule": "decaying"},
            {"alpha": 0.1, "gamma": 0.99, "epsilon_start": 1.0, "epsilon_min": 0.01, "epsilon_schedule": "decaying"},
            {"alpha": 0.1, "gamma": 0.99, "epsilon_start": 1.0, "epsilon_min": 0.0, "epsilon_schedule": "glie"},
            {"alpha": 0.1, "gamma": 0.95, "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_schedule": "decaying"},
        ],
    },
    "qlearning": {
        "name": "Q-learning",
        "settings": QLearningSettings,
        "train": train_q_learning,
        "checkpoint": "qlearning.npz",
        "load": _load_qlearning,
        "official": "qlearning",
        "trials": [
            {"alpha": 0.1, "gamma": 0.99, "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_schedule": "decaying"},
            {"alpha": 0.05, "gamma": 0.99, "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_schedule": "decaying"},
            {"alpha": 0.2, "gamma": 0.99, "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_schedule": "decaying"},
            {"alpha": 0.1, "gamma": 0.99, "epsilon_start": 1.0, "epsilon_min": 0.01, "epsilon_schedule": "decaying"},
            {"alpha": 0.1, "gamma": 0.99, "epsilon_start": 1.0, "epsilon_min": 0.0, "epsilon_schedule": "glie"},
            {"alpha": 0.1, "gamma": 0.95, "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_schedule": "decaying"},
        ],
    },
    "reinforce": {
        "name": "REINFORCE",
        "settings": REINFORCESettings,
        "train": train_reinforce,
        "checkpoint": "reinforce.pt",
        "load": load_reinforce,
        "official": "reinforce",
        "trials": [
            {"learning_rate": 2e-3, "gamma": 0.99, "entropy_coef_start": 0.03, "entropy_coef_end": 0.001, "hidden": [128, 128], "baseline_rate": 3e-3, "forward_bias": 2.0},
            {"learning_rate": 1e-3, "gamma": 0.99, "entropy_coef_start": 0.03, "entropy_coef_end": 0.001, "hidden": [128, 128], "baseline_rate": 3e-3, "forward_bias": 2.0},
            {"learning_rate": 4e-3, "gamma": 0.99, "entropy_coef_start": 0.03, "entropy_coef_end": 0.001, "hidden": [128, 128], "baseline_rate": 3e-3, "forward_bias": 2.0},
            {"learning_rate": 2e-3, "gamma": 0.95, "entropy_coef_start": 0.03, "entropy_coef_end": 0.001, "hidden": [128, 128], "baseline_rate": 3e-3, "forward_bias": 2.0},
            {"learning_rate": 2e-3, "gamma": 0.99, "entropy_coef_start": 0.03, "entropy_coef_end": 0.005, "hidden": [128, 128], "baseline_rate": 3e-3, "forward_bias": 2.0},
            {"learning_rate": 2e-3, "gamma": 0.99, "entropy_coef_start": 0.03, "entropy_coef_end": 0.001, "hidden": [64, 64], "baseline_rate": 3e-3, "forward_bias": 2.0},
        ],
    },
    "ppo": {
        "name": "PPO",
        "settings": PPOSettings,
        "train": train_ppo,
        "checkpoint": "ppo.pt",
        "load": load_ppo,
        "official": "ppo",
        "trials": [
            {"learning_rate": 3e-4, "gamma": 0.99, "rollout_steps": 500, "minibatch_size": 250, "epochs": 4, "clip_eps": 0.2, "entropy_coef_start": 0.02, "entropy_coef_end": 0.001, "forward_bias": 0.0},
            {"learning_rate": 3e-4, "gamma": 0.99, "rollout_steps": 500, "minibatch_size": 250, "epochs": 4, "clip_eps": 0.2, "entropy_coef_start": 0.02, "entropy_coef_end": 0.001, "forward_bias": 2.0},
            {"learning_rate": 1e-4, "gamma": 0.99, "rollout_steps": 500, "minibatch_size": 250, "epochs": 4, "clip_eps": 0.2, "entropy_coef_start": 0.02, "entropy_coef_end": 0.001, "forward_bias": 2.0},
            {"learning_rate": 1e-3, "gamma": 0.99, "rollout_steps": 500, "minibatch_size": 250, "epochs": 4, "clip_eps": 0.2, "entropy_coef_start": 0.02, "entropy_coef_end": 0.001, "forward_bias": 2.0},
            {"learning_rate": 3e-4, "gamma": 0.99, "rollout_steps": 500, "minibatch_size": 125, "epochs": 4, "clip_eps": 0.2, "entropy_coef_start": 0.02, "entropy_coef_end": 0.001, "forward_bias": 2.0},
            {"learning_rate": 3e-4, "gamma": 0.99, "rollout_steps": 500, "minibatch_size": 250, "epochs": 8, "clip_eps": 0.2, "entropy_coef_start": 0.02, "entropy_coef_end": 0.005, "forward_bias": 2.0},
        ],
    },
}




def trials_for(algorithm):
    """The algorithm's own trials. Trial 0 is its current default."""
    spec = SEARCH[algorithm]
    if "trials" in spec:
        return [dict(trial) for trial in spec["trials"]]
    grid = spec["grid"]
    keys = list(grid)
    trials = []
    for values in product(*(grid[key] for key in keys)):
        trials.append({key: value for key, value in zip(keys, values)})
    return trials




def run_search(algorithm, steps, run_seed, eval_episodes, output_dir, max_trials=None):
    """Train every configuration on seeds 0, 1, and 2, then choose the winner."""
    del run_seed
    _check_search(algorithm, steps, SEEDS[0], eval_episodes)
    spec = SEARCH[algorithm]
    root = Path(output_dir) / algorithm
    root.mkdir(parents=True, exist_ok=True)
    planned = trials_for(algorithm)
    if max_trials is not None:
        planned = planned[: max(0, int(max_trials))]
    validation = tuple(VALIDATION_SEEDS)
    finished = []
    for index, tuned in enumerate(planned):
        record = _one_trial(spec, index, tuned, steps, validation, root)
        finished.append(record)
        _write_trials(root / "trials.csv", finished)
        print(
            f"{spec['name']} trial {index}: mean {record['team_return_mean']:.2f} "
            f"std {record['team_return_std']:.2f} across seeds {list(SEEDS)}",
            flush=True,
        )
    best = _select(finished)
    payload = _selection_payload(spec["name"], best, steps, validation)
    (root / "best.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"{spec['name']} selected trial {payload['trial']} {payload['tuned']} "
        f"mean {best['team_return_mean']:.2f} std {best['team_return_std']:.2f}",
        flush=True,
    )
    return payload




def run_final(algorithm, steps, output_dir, eval_episodes=len(FINAL_EVAL_SEEDS)):
    """Score the selected checkpoints on the default evaluation seeds.

    This reads the policies saved by the search. It does not train, and it
    does not write into results/official.
    """
    del steps
    if algorithm not in SEARCH:
        raise ValueError(f"unknown algorithm {algorithm!r}")
    if eval_episodes != len(FINAL_EVAL_SEEDS):
        eval_episodes = len(FINAL_EVAL_SEEDS)
    root = Path(output_dir) / algorithm
    best_path = root / "best.json"
    if not best_path.is_file():
        raise FileNotFoundError(f"{best_path} is missing. Run the search before the final evaluation.")
    selected = json.loads(best_path.read_text(encoding="utf-8"))
    spec = SEARCH[algorithm]
    trial = int(selected["trial"])
    trial_dir = root / f"trial_{trial:02d}"
    held_out = FINAL_EVAL_SEEDS[:eval_episodes]
    overlap = set(held_out) & set(selected.get("validation_seeds") or [])
    if overlap:
        raise RuntimeError(f"final seeds overlap the validation seeds: {sorted(overlap)}")
    scores = []
    for run_seed in SEEDS:
        path = trial_dir / f"seed_{run_seed}" / spec["checkpoint"]
        if not path.is_file():
            raise FileNotFoundError(f"missing trained policy: {path}")
        print(
            f"{spec['name']} final evaluation, training seed {run_seed}, "
            f"episode seeds {held_out[0]} to {held_out[-1]}",
            flush=True,
        )
        agent = spec["load"](path)
        score = evaluate(agent.act_greedy, episodes=len(held_out), seeds=held_out)
        scores.append({"seed": int(run_seed), **_public_score(score)})
    mean_return, spread = _mean_std([item["team_return_mean"] for item in scores])
    report = {
        "algorithm": spec["name"],
        "stage": "final",
        "steps": int(selected["steps"]),
        "trial": trial,
        "tuned": selected["tuned"],
        "training_seeds": list(SEEDS),
        "evaluation_seeds": list(held_out),
        "per_seed": scores,
        "team_return_mean": mean_return,
        "team_return_std": spread,
    }
    final_dir = root / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    (root / "final.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_comparison(final_dir / "comparison.csv", scores)
    print(
        f"{spec['name']} final team return {mean_return:.2f} ± {spread:.2f} "
        f"across {len(scores)} training seeds",
        flush=True,
    )
    return report




def run_retrain(algorithm, search_dir, steps=TOTAL_ENV_STEPS, eval_episodes=EVAL_EPISODES):
    """Score the search checkpoints. A second 100,000-step training is not started.

    The tuned policies remain in the search folder. results/official is left
    unchanged.
    """
    del steps
    if algorithm not in SEARCH:
        raise ValueError(f"unknown algorithm {algorithm!r}")
    spec = SEARCH[algorithm]
    print(
        f"{spec['name']} keeps the checkpoints from the {TUNE_ENV_STEPS}-step search. "
        "They are scored on the default evaluation seeds, and results/official is left unchanged.",
        flush=True,
    )
    return run_final(algorithm, TUNE_ENV_STEPS, search_dir, eval_episodes)




def load_tuning(output_dir=DEFAULT_OUTPUT):
    """Read the search trials and the held-out score of the winning checkpoints."""
    root = Path(output_dir)
    algorithms = []
    for key, spec in SEARCH.items():
        directory = root / key
        algorithms.append(
            {
                "key": key,
                "name": spec["name"],
                "trials": _read_trials(directory / "trials.csv"),
                "best": _read_json(directory / "best.json"),
                "final": _read_json(directory / "final.json"),
            }
        )
    return algorithms




def _check_search(algorithm, steps, run_seed, eval_episodes):
    """Confirm the search is a known algorithm scored on the fixed validation seeds.

    A trial is one hyperparameter setting, trained on seeds 0, 1, and 2.
    """
    if algorithm not in SEARCH:
        raise ValueError(f"unknown algorithm {algorithm!r}")
    if steps < 1:
        raise ValueError("a trial needs at least one environment step")
    if int(run_seed) not in SEEDS:
        raise ValueError(f"search seed must be one of {SEEDS}, got {run_seed}")
    if int(eval_episodes) != len(VALIDATION_SEEDS):
        raise ValueError(
            f"validation uses exactly {len(VALIDATION_SEEDS)} episodes: {list(VALIDATION_SEEDS)}"
        )
    overlap = set(VALIDATION_SEEDS) & set(EVAL_SEEDS)
    if overlap:
        raise RuntimeError(f"validation seeds overlap the official evaluation seeds: {sorted(overlap)}")




def _reuse_baseline(spec, tuned, steps, validation, directory):
    """Score the saved default on the validation seeds when its training matches.

    The copied file is the 100,000-step policy. A run that continued to
    200,000 keeps that policy under the original checkpoint name and writes
    the longer run separately. A mismatch trains Trial 0 instead.
    """
    sources = _official_checkpoints(spec, tuned, steps)
    if sources is None:
        return None
    print(
        f"{spec['name']} trial 0 reuses the saved default and scores it on the validation seeds.",
        flush=True,
    )
    kept = []
    for run_seed, source in sources:
        destination = directory / f"seed_{run_seed}"
        destination.mkdir(parents=True, exist_ok=True)
        copied = destination / spec["checkpoint"]
        shutil.copy2(source, copied)
        agent = spec["load"](copied)
        start = getattr(agent, "reset_episode", None)
        score = evaluate(
            agent.act_greedy,
            episodes=len(validation),
            seeds=tuple(validation),
            on_episode_start=start if callable(start) else None,
        )
        reward, deliveries = _training_totals(source.parent / "training_log.csv", max_steps=steps)
        kept.append(
            {
                "seed": int(run_seed),
                "training_reward_sum": reward,
                "training_deliveries": deliveries,
                **_public_score(score),
            }
        )
    record = _trial_record(spec, 0, steps, tuned, validation, kept, complete=True)
    record["reused_baseline"] = True
    (directory / "trial.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def _official_checkpoints(spec, tuned, steps):
    """Paths of the saved default, or None when the procedure differs."""
    folder = PROJECT_ROOT / "results" / "official" / spec["official"]
    expected = replace(spec["settings"](), **_settings_ready(tuned)).as_dict()
    if int(expected["total_env_steps"]) != int(steps):
        return None
    found = []
    for run_seed in SEEDS:
        seed_dir = folder / f"seed_{run_seed}"
        protocol_path = seed_dir / "protocol.json"
        checkpoint = seed_dir / spec["checkpoint"]
        if not protocol_path.is_file() or not checkpoint.is_file():
            return None
        if not _checkpoint_is_budget(seed_dir, steps):
            return None
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        if not _settings_match(protocol.get("settings") or {}, expected):
            return None
        found.append((int(run_seed), checkpoint))
    return found


def _checkpoint_is_budget(seed_dir, steps):
    extension_path = seed_dir / "extension.json"
    if not extension_path.is_file():
        return False
    extension = json.loads(extension_path.read_text(encoding="utf-8"))
    if extension.get("extended"):
        return int(extension.get("comparison_steps", -1)) == int(steps)
    return int(extension.get("trained_steps", -1)) == int(steps)


def _settings_match(saved, expected):
    """True when every saved setting equals the trial, including untouched defaults."""
    saved = dict(saved)
    # Older PPO files omit this field. Those runs kept the forward logit at 0.
    if "forward_bias" not in saved and "forward_bias" in expected:
        saved["forward_bias"] = 0.0
    if set(saved) != set(expected):
        return False
    return all(_same_setting(saved[key], value) for key, value in expected.items())


def _same_setting(saved, expected):
    if isinstance(saved, bool) or isinstance(expected, bool):
        return bool(saved) is bool(expected)
    if isinstance(saved, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(float(saved), float(expected), rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(saved, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(saved) == len(expected) and all(
            _same_setting(left, right) for left, right in zip(saved, expected)
        )
    return saved == expected


def _one_trial(spec, index, tuned, steps, validation, root):
    """Train one configuration on seeds 0, 1, and 2. A finished seed is not repeated."""
    directory = root / f"trial_{index:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "trial.json"
    ready = _json_ready(tuned)
    saved = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    same = (
        saved is not None
        and saved.get("tuned") == ready
        and int(saved.get("steps", -1)) == int(steps)
        and list(saved.get("validation_seeds") or []) == list(validation)
    )
    if same and saved.get("complete") is True:
        print(f"{spec['name']} trial {index} already finished", flush=True)
        return saved
    if index == 0:
        reused = _reuse_baseline(spec, ready, steps, validation, directory)
        if reused is not None:
            return reused
    kept = []
    if same:
        for row in saved.get("per_seed") or []:
            seed = int(row["seed"])
            checkpoint = directory / f"seed_{seed}" / spec["checkpoint"]
            if seed in SEEDS and checkpoint.is_file():
                kept.append(row)
    done = {int(row["seed"]) for row in kept}
    settings = replace(spec["settings"](), total_env_steps=int(steps), eval_every_steps=0, **tuned)
    print(f"{spec['name']} trial {index}: {tuned}", flush=True)
    for run_seed in SEEDS:
        if run_seed in done:
            print(f"{spec['name']} trial {index} seed {run_seed} already finished", flush=True)
            continue
        print(f"{spec['name']} trial {index} seed {run_seed}, {steps} steps", flush=True)
        score = spec["train"](
            run_seed,
            settings,
            len(validation),
            directory,
            eval_seeds=validation,
            debug=False,
        )
        if score is None:
            raise RuntimeError(f"{spec['name']} trial {index} seed {run_seed} did not return a score")
        reward, deliveries = _training_totals(directory / f"seed_{run_seed}" / "training_log.csv")
        kept.append(
            {
                "seed": int(run_seed),
                "training_reward_sum": reward,
                "training_deliveries": deliveries,
                **_public_score(score),
            }
        )
        kept.sort(key=lambda row: int(row["seed"]))
        path.write_text(
            json.dumps(_trial_record(spec, index, steps, ready, validation, kept, complete=False), indent=2) + "\n",
            encoding="utf-8",
        )
    record = _trial_record(spec, index, steps, ready, validation, kept, complete=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record




def _trial_record(spec, index, steps, tuned, validation, per_seed, complete):
    """Summarise one hyperparameter setting trained on seeds 0, 1, and 2."""
    returns = [float(row["team_return_mean"]) for row in per_seed]
    mean_return, spread = _mean_std(returns)
    return {
        "trial": index,
        "algorithm": spec["name"],
        "steps": int(steps),
        "run_seeds": [int(row["seed"]) for row in per_seed],
        "validation_seeds": list(validation),
        "tuned": tuned,
        "per_seed": per_seed,
        "team_return_mean": mean_return,
        "team_return_std": spread,
        "success_rate": _mean_or_none(row.get("success_rate") for row in per_seed),
        "deliveries_mean": _mean_or_none(row.get("deliveries_mean") for row in per_seed),
        "blocked_forward_rate": _mean_or_none(row.get("blocked_forward_rate") for row in per_seed),
        "training_reward_sum": float(sum(row["training_reward_sum"] for row in per_seed)),
        "training_deliveries": int(sum(row["training_deliveries"] for row in per_seed)),
        "complete": bool(complete) and [int(row["seed"]) for row in per_seed] == list(SEEDS),
    }




def _mean_std(values):
    """Mean and sample standard deviation. One value has spread 0."""
    values = [float(value) for value in values]
    if not values:
        raise ValueError("a mean needs at least one score")
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, variance ** 0.5




def _mean_or_none(values):
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)




def _public_score(score):
    return {
        "team_return_mean": float(score["team_return_mean"]),
        "team_return_std": float(score["team_return_std"]),
        "success_rate": None if score["success_rate"] is None else float(score["success_rate"]),
        "deliveries_mean": None if score["deliveries_mean"] is None else float(score["deliveries_mean"]),
        "blocked_forward_rate": float(score["blocked_forward_rate"]),
        "seeds": [int(seed) for seed in score["seeds"]],
    }




def _training_totals(path, max_steps=None):
    reward = 0.0
    deliveries = 0
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if max_steps is not None and float(row["env_steps"]) > float(max_steps):
                continue
            value = float(row["team_reward_sum"])
            reward += value
            if value > 0.0:
                deliveries += 1
    return reward, deliveries




def _select(finished):
    """Highest mean return, then success rate, then the smaller spread, then fewer blocked forwards.

    A tie keeps the earlier trial.
    """
    if not finished:
        raise ValueError("the search finished no trials")
    return min(
        finished,
        key=lambda record: (
            -float(record["team_return_mean"]),
            -float(record.get("success_rate") or 0.0),
            float(record["team_return_std"]),
            float(record.get("blocked_forward_rate") or 0.0),
            int(record["trial"]),
        ),
    )




def _selection_payload(name, best, steps, validation):
    """Store the winning trial and each seed's validation score.

    The checkpoint taken from that trial is the seed with the highest
    validation return.
    """
    return {
        "algorithm": name,
        "stage": "selected",
        "steps": int(steps),
        "run_seeds": list(SEEDS),
        "validation_seeds": list(validation),
        "final_evaluation_seeds": list(FINAL_EVAL_SEEDS),
        "tuned": best["tuned"],
        "trial": int(best["trial"]),
        "per_seed": best["per_seed"],
        "team_return_mean": float(best["team_return_mean"]),
        "team_return_std": float(best["team_return_std"]),
        "success_rate": best["success_rate"],
        "deliveries_mean": best["deliveries_mean"],
        "blocked_forward_rate": float(best["blocked_forward_rate"]),
        "training_reward_sum": float(best["training_reward_sum"]),
        "training_deliveries": int(best["training_deliveries"]),
        "selection": (
            "Highest mean greedy team return across training seeds 0, 1, and 2 "
            "on the validation episode seeds. A tie prefers the higher success "
            "rate, then the smaller sample standard deviation, then the lower "
            "blocked-forward rate, then the earlier trial. The default "
            "evaluation seeds are not used here."
        ),
    }




def _write_trials(path, records):
    """Write one row per trial: the setting and the validation scores of seeds 0, 1, and 2."""
    keys = []
    fixed = (
        "trial",
        "team_return_mean",
        "team_return_std",
        "seed_0",
        "seed_1",
        "seed_2",
        "success_rate",
        "deliveries_mean",
        "blocked_forward_rate",
        "training_reward_sum",
        "training_deliveries",
    )
    for record in records:
        flat = _flat_trial(record)
        for key in fixed:
            if key in flat and key not in keys:
                keys.append(key)
        for key in record["tuned"]:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for record in records:
            flat = _flat_trial(record)
            row = {key: flat.get(key, "") for key in keys}
            row.update(record["tuned"])
            writer.writerow(row)




def _flat_trial(record):
    flat = dict(record)
    for row in record.get("per_seed") or []:
        flat[f"seed_{int(row['seed'])}"] = row["team_return_mean"]
    return flat




def _write_comparison(path, scores):
    """Write the held-out score of each training seed for the selected trial."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["seed", "team_return_mean", "team_return_std", "success_rate", "deliveries_mean", "blocked_forward_rate"]
        )
        for score in scores:
            writer.writerow(
                [
                    score["seed"],
                    score["team_return_mean"],
                    score["team_return_std"],
                    score["success_rate"],
                    score["deliveries_mean"],
                    score["blocked_forward_rate"],
                ]
            )




def _settings_ready(tuned):
    ready = _json_ready(tuned)
    if "hidden" in ready:
        ready["hidden"] = tuple(int(width) for width in ready["hidden"])
    return ready



def _json_ready(tuned):
    ready = {}
    for key, value in tuned.items():
        if isinstance(value, float):
            ready[key] = float(value)
        elif isinstance(value, int):
            ready[key] = int(value)
        elif isinstance(value, (list, tuple)):
            ready[key] = [int(item) if isinstance(item, int) else item for item in value]
        else:
            ready[key] = value
    return ready




def _read_json(path):
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))




def _read_trials(path):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))




def tuned_winner(records):
    """The finished algorithm with the highest held-out team return.

    Returns None until Q-learning, SARSA, REINFORCE, and PPO each have a
    final score. A tie prefers the smaller spread, then the earlier name
    in ALL_KEYS.
    """
    by_key = {item["key"]: item for item in records}
    if any(not (by_key.get(key) or {}).get("final") for key in ALL_KEYS):
        return None
    order = {key: index for index, key in enumerate(ALL_KEYS)}
    return min(
        (by_key[key] for key in ALL_KEYS),
        key=lambda item: (
            -float(item["final"]["team_return_mean"]),
            float(item["final"]["team_return_std"]),
            order[item["key"]],
        ),
    )



def main(argv=None):
    """Search each algorithm, then score the winning trial on the evaluation seeds.

    A trial is one hyperparameter setting trained on seeds 0, 1, and 2.
    The checkpoint kept from that trial is the seed with the highest
    validation return.
    """
    parser = argparse.ArgumentParser(description="Tune the warehouse algorithms.")
    parser.add_argument(
        "--algorithm",
        choices=("all", "shortlist", "qlearning", "sarsa", "reinforce", "ppo"),
        default="all",
        help="all tunes Q-learning, SARSA, REINFORCE, and PPO. shortlist tunes the top two saved baselines.",
    )
    parser.add_argument("--stage", choices=("search", "final", "retrain", "all"), default="all")
    parser.add_argument(
        "--steps",
        type=int,
        default=TUNE_ENV_STEPS,
        help="Environment steps for each search trial. Defaults to 100,000.",
    )
    parser.add_argument(
        "--final-steps",
        type=int,
        default=None,
        help="Kept for older commands. The final stage scores the saved search checkpoints and does not train.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Kept for older commands. The search always trains seeds 0, 1, and 2.")
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=len(VALIDATION_SEEDS),
        help=(
            "Must stay at 5. Every trial is scored on validation seeds "
            "2000000, 2000001, 2000002, 2000003, and 2000004. "
            "The final score uses the same 10 evaluation seeds as the default runs."
        ),
    )
    parser.add_argument("--max-trials", type=int, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)


    if args.algorithm == "all":
        names = list(ALL_KEYS)
    elif args.algorithm == "shortlist":
        names = shortlisted_keys()
    else:
        names = [args.algorithm]
    if args.algorithm in ("all", "shortlist"):
        print(f"tuning: {', '.join(names)}", flush=True)
    final_steps = args.steps if args.final_steps is None else args.final_steps
    if args.stage in ("search", "all"):
        check_contract()
    for name in names:
        if args.stage in ("search", "all"):
            run_search(name, args.steps, args.seed, args.eval_episodes, args.output, args.max_trials)
        if args.stage in ("final", "all"):
            check_contract()
            run_final(name, final_steps, args.output)
        if args.stage == "retrain":
            check_contract()
            run_retrain(name, args.output, steps=TOTAL_ENV_STEPS if args.final_steps is None else args.final_steps)
    saved = load_tuning(args.output)
    if args.stage in ("final", "all", "retrain"):
        winner = tuned_winner(saved)
        if winner is not None:
            final = winner["final"]
            print(
                f"best tuned algorithm: {winner['name']} "
                f"trial {int(final['trial'])} "
                f"team return {float(final['team_return_mean']):.2f} "
                f"± {float(final['team_return_std']):.2f}",
                flush=True,
            )
    return saved




if __name__ == "__main__":
    main()



