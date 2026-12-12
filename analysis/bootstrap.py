"""Percentile bootstrap for the mean number of deliveries.

The held-out seeds already ask whether a policy works on unseen episode
draws. They do not say how stable that average is. This module plays 100
fresh episodes, resamples those 100 delivery counts with replacement, and
repeats that 1,000 times. The 2.5 and 97.5 percentiles of the resampled
means are a 95% interval for the average.

The interval is uncertainty about the mean of these episodes. It does not
invent new warehouse layouts, and it is not k-fold cross-validation. Each
algorithm plays its best tuned checkpoint. The episode seeds start at
3,000,000, away from training, from the validation seeds at 2,000,000,
and from the evaluation seeds at 10,000,000.

Run from the project root:

    python -m analysis.bootstrap
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.saved_policy import POLICIES, load_tuned_policy
from shared.evaluation import evaluate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "results" / "reliability" / "bootstrap"

EPISODES = 100
REPLICATES = 1_000
LEVEL = 0.95
SEED_START = 3_000_000
# Same draw for every algorithm, so the intervals differ by the policy
# rather than by a different random index into the episodes.
RESAMPLE_SEED = 0


def bootstrap_means(values, replicates=REPLICATES, level=LEVEL, seed=RESAMPLE_SEED):
    """Percentile interval for the mean of one sample.

    values is one number per episode. Each replicate draws that many
    episodes with replacement and takes their mean. The interval is the
    middle `level` share of those means.
    """
    sample = np.asarray(values, dtype=np.float64)
    if sample.ndim != 1 or sample.size < 2:
        raise ValueError("bootstrap needs at least two episode results")
    if not 0.0 < float(level) < 1.0:
        raise ValueError("the confidence level must be between 0 and 1")
    replicates = int(replicates)
    if replicates < 1:
        raise ValueError("bootstrap needs at least one resample")
    rng = np.random.default_rng(int(seed))
    drawn = rng.integers(0, sample.size, size=(replicates, sample.size))
    means = sample[drawn].mean(axis=1)
    tail = (1.0 - float(level)) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return {
        "episodes": int(sample.size),
        "replicates": replicates,
        "level": float(level),
        "mean": float(sample.mean()),
        "low": float(low),
        "high": float(high),
    }


def run_bootstrap(episodes=EPISODES, output=OUTPUT):
    """Score each best tuned checkpoint and write the intervals."""
    episodes = int(episodes)
    if episodes < 2:
        raise ValueError("the delivery sample needs at least two episodes")
    seeds = tuple(range(SEED_START, SEED_START + episodes))
    rows = []
    for spec in POLICIES:
        agent, chosen = load_tuned_policy(spec["key"])
        path = chosen["path"]
        print(
            f"{spec['name']}: trial {chosen['trial']} seed {chosen['seed']}, "
            f"{episodes} episodes from {path}",
            flush=True,
        )
        score = evaluate(agent.act_greedy, episodes=episodes, seeds=seeds)
        counts = score["episode_deliveries"]
        if counts is None:
            raise RuntimeError(f"{spec['name']} did not record a delivery count")
        interval = bootstrap_means(counts)
        rows.append(
            {
                "algorithm": spec["name"],
                "checkpoint": str(path),
                "trial": chosen["trial"],
                "run_seed": chosen["seed"],
                "tuned": chosen["tuned"],
                "seeds": list(seeds),
                "deliveries": [int(value) for value in counts],
                **interval,
                "remark": _remark(spec["name"], interval),
            }
        )
        print(
            f"{spec['name']}: mean deliveries {interval['mean']:.2f} "
            f"[{interval['low']:.2f}, {interval['high']:.2f}]",
            flush=True,
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "episodes": episodes,
        "replicates": REPLICATES,
        "level": LEVEL,
        "seed_start": SEED_START,
        "source": "tuned checkpoint",
        "method": (
            f"Percentile bootstrap. {episodes} episode delivery counts are "
            f"resampled with replacement {REPLICATES} times. The interval is "
            f"the 2.5 and 97.5 percentiles of those means."
        ),
        "algorithms": rows,
    }
    (output / "bootstrap.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def load_report(output=OUTPUT):
    """Read bootstrap.json, or return None when that report has not been written."""
    path = Path(output) / "bootstrap.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _remark(name, interval):
    width = interval["high"] - interval["low"]
    return (
        f"{name} averaged {interval['mean']:.2f} deliveries over "
        f"{interval['episodes']} episodes. A 95% bootstrap interval for that "
        f"average is {interval['low']:.2f} to {interval['high']:.2f} "
        f"(width {width:.2f}). A narrow interval means the 100 episodes agree. "
        f"A wide one means the average still moves when episodes are redrawn."
    )


if __name__ == "__main__":
    run_bootstrap()
