"""Find one saved greedy policy.

A reliability check scores a policy that was already trained. It does not
mix the three run seeds into one agent. The tuned checkpoint is the
training seed with the highest validation return inside the selected
trial, the same file the results page and the warehouse simulation play.
``load_policy`` and ``load_baseline_policy`` read the original default
run in results/official. ``load_baseline_policy`` returns that run in
the same shape as ``load_tuned_policy``.
"""

import json
from pathlib import Path

from algorithms.PPO.ppo import load_agent as load_ppo
from algorithms.QLEARNING.qlearning import QLearningAgent
from algorithms.REINFORCE.reinforce import load_agent as load_reinforce
from algorithms.SARSA.sarsa import SARSAAgent

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"

POLICIES = (
    {"name": "Q-learning", "key": "qlearning", "file": "qlearning.npz"},
    {"name": "SARSA", "key": "sarsa", "file": "sarsa.npz"},
    {"name": "REINFORCE", "key": "reinforce", "file": "reinforce.pt"},
    {"name": "PPO", "key": "ppo", "file": "ppo.pt"},
)


def policy_path(key, run_seed=0, results=RESULTS):
    """Path to the saved weights, or None when that seed was not trained."""
    spec = _spec(key)
    candidates = (
        results / "official" / spec["key"] / f"seed_{int(run_seed)}" / spec["file"],
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_policy(key, run_seed=0, results=RESULTS):
    """The greedy agent from the default run, and the file it was read from."""
    path = policy_path(key, run_seed, results)
    if path is None:
        spec = _spec(key)
        raise FileNotFoundError(
            f"no saved {spec['name']} policy for seed {run_seed} "
            f"under results/official"
        )
    return _load(key, path), path


def tuned_checkpoint(key, results=RESULTS):
    """Selected trial and its best training seed, or None when that file is absent."""
    spec = _spec(key)
    best_path = results / "tuning" / spec["key"] / "best.json"
    if not best_path.is_file():
        return None
    try:
        selected = json.loads(best_path.read_text(encoding="utf-8"))
        trial = int(selected["trial"])
        winner = max(selected["per_seed"], key=_seed_rank)
        seed = int(winner["seed"])
    except (OSError, json.JSONDecodeError, TypeError, KeyError, ValueError):
        return None
    path = (
        results / "tuning" / spec["key"] / f"trial_{trial:02d}" / f"seed_{seed}" / spec["file"]
    )
    if not path.is_file():
        return None
    return {
        "name": spec["name"],
        "key": spec["key"],
        "trial": trial,
        "seed": seed,
        "path": path,
        "tuned": dict(selected.get("tuned") or {}),
    }


def load_tuned_policy(key, results=RESULTS):
    """The greedy agent from the best tuned checkpoint, and that selection."""
    chosen = tuned_checkpoint(key, results)
    if chosen is None:
        spec = _spec(key)
        raise FileNotFoundError(f"no tuned {spec['name']} checkpoint under results/tuning")
    return _load(key, chosen["path"]), chosen


def load_baseline_policy(key, run_seed=0, results=RESULTS):
    """The greedy agent from the default official checkpoint, and that selection."""
    agent, path = load_policy(key, run_seed, results)
    spec = _spec(key)
    return agent, {
        "name": spec["name"],
        "key": spec["key"],
        "trial": None,
        "seed": int(run_seed),
        "path": path,
        "tuned": {},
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


def _spec(key):
    for spec in POLICIES:
        if spec["key"] == key or spec["name"] == key:
            return spec
    known = ", ".join(spec["key"] for spec in POLICIES)
    raise KeyError(f"unknown policy {key!r}. Known keys: {known}")


def _load(key, path):
    """Rebuild the agent class that matches the file type and load the weights."""
    spec = _spec(key)
    if spec["key"] == "qlearning":
        agent = QLearningAgent()
        agent.load(path)
        return agent
    if spec["key"] == "sarsa":
        agent = SARSAAgent()
        agent.load(path)
        return agent
    if spec["key"] == "reinforce":
        return load_reinforce(path)
    return load_ppo(path)
