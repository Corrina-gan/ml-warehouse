"""Train, score, adjust one setting, and stop.

The loop is capped at three training runs. A run that does not raise the
validation mean does not start another run, even if rounds remain. That is
the limit against retraining without a gain. The official 100,000-step
comparison is left where it is. Each round here defaults to 5,000 steps on
seed 0, and the step count cannot be raised above the official budget.

The first round uses the selected tuned settings and that trial's best
training seed. The score is read on the validation seeds, which the
comparison test does not use. A mean of no deliveries points the next
round at a step-size change. A blocked-forward rate of 40% or more points
it at an exploration change. The saved best policy is the round with the
highest validation mean.

Run from the project root:

    python -m analysis.auto_refine --algorithm qlearning
    python -m analysis.auto_refine --algorithm sarsa --steps 5000 --rounds 3
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path

from analysis.saved_policy import tuned_checkpoint
from analysis.tune import SEARCH, VALIDATION_SEEDS, _settings_ready, trials_for
from environment.config import TOTAL_ENV_STEPS
from shared.evaluation import evaluate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "results" / "reliability" / "auto_refine"

# Three runs is the whole loop: the default, one adjustment, and a second
# adjustment only when the first one actually raised the score.
MAX_ROUNDS = 3
DEFAULT_STEPS = 5_000
DEFAULT_EVAL_EPISODES = 3
# The selection page treats 50% blocked forwards as a stuck seed. The loop
# reacts earlier, at 40%, so the next round can change exploration before
# blocked moves are the majority.
BLOCKED_RATE = 0.40
EXPLORATION_KEYS = {"epsilon_min", "epsilon_schedule", "epsilon_start", "entropy_coef_end"}
STEP_SIZE_KEYS = {"alpha", "learning_rate"}
RUN_SEED = 0


def run_loop(algorithm="qlearning", steps=DEFAULT_STEPS, rounds=MAX_ROUNDS, eval_episodes=DEFAULT_EVAL_EPISODES, output=OUTPUT):
    """One algorithm. Returns the record of every round that was trained."""
    if algorithm not in SEARCH:
        known = ", ".join(SEARCH)
        raise ValueError(f"unknown algorithm {algorithm!r}. Known keys: {known}")
    steps = int(steps)
    rounds = int(rounds)
    eval_episodes = int(eval_episodes)
    if steps < 1 or steps > TOTAL_ENV_STEPS:
        raise ValueError(f"steps must be from 1 to {TOTAL_ENV_STEPS}")
    if rounds < 1 or rounds > MAX_ROUNDS:
        raise ValueError(f"rounds must be from 1 to {MAX_ROUNDS}")
    if eval_episodes < 1 or eval_episodes > len(VALIDATION_SEEDS):
        raise ValueError(f"validation has {len(VALIDATION_SEEDS)} seeds")

    spec = SEARCH[algorithm]
    trials = trials_for(algorithm)
    chosen = tuned_checkpoint(algorithm)
    if chosen is None:
        trial = 0
        run_seed = RUN_SEED
    else:
        trial = int(chosen["trial"])
        run_seed = int(chosen["seed"])
        if trial < 0 or trial >= len(trials):
            raise ValueError(f"{spec['name']} selected trial {trial}, which is outside the search")
    seeds = VALIDATION_SEEDS[:eval_episodes]
    root = Path(output) / algorithm
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    used = set()
    history = []
    best = None
    stop = "round cap"

    for index in range(rounds):
        record = _train_round(
            spec, trials, trial, steps, seeds, root / f"round_{index:02d}", run_seed
        )
        record["round"] = index
        record["problems"] = _problems(record)
        history.append(record)
        used.add(trial)
        print(
            f"round {index} trial {trial}: validation mean {record['team_return_mean']:.2f}, "
            f"deliveries {record['deliveries_mean']:.2f}, "
            f"blocked {record['blocked_forward_rate']:.0%}",
            flush=True,
        )
        if best is None or record["team_return_mean"] > best["team_return_mean"]:
            best = record
            _keep_best(root, record)
        elif index > 0:
            stop = "no improvement over the best validation mean"
            break
        if index + 1 == rounds:
            stop = "round cap"
            break
        trial = _next_trial(trials, used, record["problems"])
        if trial is None:
            stop = "no unused setting matches the observed problem"
            break

    report = {
        "algorithm": spec["name"],
        "key": algorithm,
        "max_rounds": MAX_ROUNDS,
        "rounds_trained": len(history),
        "steps_per_round": steps,
        "source": "tuned settings" if chosen is not None else "default settings",
        "run_seed": run_seed,
        "validation_seeds": list(seeds),
        "stop": stop,
        "best_round": None if best is None else best["round"],
        "best_checkpoint": None if best is None else str(root / "best" / spec["checkpoint"]),
        "rounds": history,
        "remark": _remark(spec["name"], history, best, stop, steps),
    }
    (root / "loop.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["remark"], flush=True)
    return report


def load_reports(output=OUTPUT):
    """Every algorithm that has a finished loop file."""
    root = Path(output)
    if not root.is_dir():
        return []
    reports = []
    for path in sorted(root.glob("*/loop.json")):
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    return reports


def _train_round(spec, trials, trial, steps, seeds, directory, run_seed):
    """Train one setting for this round and score it on the validation seeds."""
    tuned = _settings_ready(trials[trial])
    stored = {key: list(value) if isinstance(value, tuple) else value for key, value in tuned.items()}
    settings = replace(spec["settings"](), total_env_steps=int(steps), eval_every_steps=0, **tuned)
    directory.mkdir(parents=True, exist_ok=True)
    spec["train"](run_seed, settings, len(seeds), directory, eval_seeds=seeds, debug=False)
    path = directory / f"seed_{run_seed}" / spec["checkpoint"]
    agent = spec["load"](path)
    score = evaluate(agent.act_greedy, episodes=len(seeds), seeds=seeds)
    return {
        "trial": int(trial),
        "tuned": stored,
        "checkpoint": str(path),
        "team_return_mean": float(score["team_return_mean"]),
        "deliveries_mean": float(score["deliveries_mean"] or 0.0),
        "success_rate": float(score["success_rate"] or 0.0),
        "blocked_forward_rate": float(score["blocked_forward_rate"]),
    }


def _problems(record):
    found = []
    if record["deliveries_mean"] <= 0.0:
        found.append("no_delivery")
    if record["blocked_forward_rate"] >= BLOCKED_RATE:
        found.append("blocked_forward")
    return found


def _next_trial(trials, used, problems):
    """The first unused trial that changes the setting the problem points at.

    No delivery asks for a different step size. Blocked forwards ask for a
    different exploration setting. Any other unused trial is the fallback,
    so a round still has a defined next setting when the score is already
    clear of both problems.
    """
    base = trials[0]
    unused = [index for index in range(len(trials)) if index not in used]
    if "blocked_forward" in problems:
        match = _matching(trials, base, unused, EXPLORATION_KEYS)
        if match is not None:
            return match
    if "no_delivery" in problems:
        match = _matching(trials, base, unused, STEP_SIZE_KEYS)
        if match is not None:
            return match
    return unused[0] if unused else None


def _matching(trials, base, unused, keys):
    for index in unused:
        changed = {key for key, value in trials[index].items() if base.get(key) != value}
        if changed & keys:
            return index
    return None


def _keep_best(root, record):
    destination = root / "best"
    if destination.exists():
        shutil.rmtree(destination)
    source = Path(record["checkpoint"]).parent
    shutil.copytree(source, destination)


def _remark(name, history, best, stop, steps):
    if not history or best is None:
        return f"{name} did not finish a round."
    return (
        f"{name} trained {len(history)} round{'s' if len(history) != 1 else ''} "
        f"of {steps} steps, with a cap of {MAX_ROUNDS}. "
        f"The best validation mean is {best['team_return_mean']:.2f} "
        f"from round {best['round']} (trial {best['trial']}). "
        f"The loop stopped because: {stop}."
    )


def main():
    """Run the capped train, score, and adjust loop for one algorithm."""
    parser = argparse.ArgumentParser(description="Bounded train, evaluate, and adjust loop.")
    parser.add_argument("--algorithm", default="qlearning", choices=tuple(SEARCH))
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS)
    parser.add_argument("--eval-episodes", type=int, default=DEFAULT_EVAL_EPISODES)
    args = parser.parse_args()
    run_loop(args.algorithm, args.steps, args.rounds, args.eval_episodes)


if __name__ == "__main__":
    main()
