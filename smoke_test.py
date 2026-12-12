"""Short training check for the shared warehouse and the four learners.

Run from the project root:

    python smoke_test.py

Seed 0 trains for 1,000 environment steps. That is two episodes of the
500-step warehouse. Each algorithm then plays one greedy evaluation episode
on the first official evaluation seed and writes its files under
results/smoke. These files are not the comparison runs.

    python smoke_test.py --steps 1000 --eval-episodes 1
"""

import argparse
import csv
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

from algorithms.PPO.config import PPOSettings
from algorithms.PPO.ppo import PPOAgent
from algorithms.PPO.train import train_seed as train_ppo
from algorithms.QLEARNING.config import QLearningSettings
from algorithms.QLEARNING.qlearning import QLearningAgent
from algorithms.QLEARNING.train import train_seed as train_q_learning
from algorithms.REINFORCE.config import REINFORCESettings
from algorithms.REINFORCE.reinforce import REINFORCEAgent
from algorithms.REINFORCE.train import train_seed as train_reinforce
from algorithms.SARSA.config import SARSASettings
from algorithms.SARSA.sarsa import SARSAAgent
from algorithms.SARSA.train import train_seed as train_sarsa
from environment.config import ENV_ID, EVAL_SEEDS, N_ACTIONS, N_AGENTS, OBS_SIZE
from environment.environment import check_contract, make_warehouse
from shared.evaluation import format_score
from shared.observation import INPUT_DIM, network_input
from shared.task_features import TASK_OBS_SIZE, attach_task

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / "results" / "smoke"

# Saved by train_seed after a run that is not extended to 200,000 steps.
CHECKPOINTS = {
    "Q-learning": "qlearning.npz",
    "SARSA": "sarsa.npz",
    "REINFORCE": "reinforce.pt",
    "PPO": "ppo.pt",
}
RUNNERS = {
    "Q-learning": (QLearningSettings, train_q_learning),
    "SARSA": (SARSASettings, train_sarsa),
    "REINFORCE": (REINFORCESettings, train_reinforce),
    "PPO": (PPOSettings, train_ppo),
}


def main(argv=None):
    """Run the 1,000-step check. Files under results/smoke are not the comparison runs."""
    parser = argparse.ArgumentParser(description="Smoke-test training and evaluation.")
    parser.add_argument("--steps", type=int, default=1000, help="Environment steps for seed 0.")
    parser.add_argument("--eval-episodes", type=int, default=1, help="Greedy episodes after training.")
    parser.add_argument("--seed", type=int, default=0, help="One run id. The default comparison uses 0, 1, and 2.")
    args = parser.parse_args(argv)
    if args.steps < 1:
        raise SystemExit("steps must be at least 1")
    if args.eval_episodes < 1:
        raise SystemExit("eval episodes must be at least 1 so the saved score can be checked")
    if args.eval_episodes > len(EVAL_SEEDS):
        raise SystemExit(f"eval episodes cannot exceed the {len(EVAL_SEEDS)} official evaluation seeds")

    failures = []
    _report("environment", _check_environment, failures)
    _report("action interface", _check_action_interface, failures)
    for name in ("Q-learning", "SARSA", "REINFORCE", "PPO"):
        _report(
            name,
            lambda name=name: _train_one(name, args.seed, args.steps, args.eval_episodes),
            failures,
        )

    print()
    if failures:
        print(f"SMOKE TEST FAILED ({len(failures)} check(s))")
        for name, message in failures:
            print(f"  {name}: {message}")
        return 1
    print("SMOKE TEST PASSED")
    print(f"Saved under {OUTPUT_ROOT}")
    return 0


def _report(name, check, failures):
    print(f"\n--- {name} ---", flush=True)
    started = time.perf_counter()
    try:
        check()
    except Exception as error:
        traceback.print_exc()
        failures.append((name, str(error)))
        print(f"FAIL {name}: {error}", flush=True)
        return
    elapsed = time.perf_counter() - started
    print(f"PASS {name} ({elapsed:.1f}s)", flush=True)


def _check_environment():
    """The installed warehouse opens, and one step has the shared shapes."""
    if not check_contract():
        raise RuntimeError("check_contract() did not return True")
    env = make_warehouse()
    try:
        if env.spec is None or env.spec.id != ENV_ID:
            raise RuntimeError(f"environment id is {getattr(env.spec, 'id', None)}, expected {ENV_ID}")
        observations, info = env.reset(seed=0)
        _expect_raw_observations(observations)
        if info != {}:
            raise RuntimeError(f"reset info is {info}, expected an empty dict")
        attached = attach_task(env.unwrapped, observations)
        _expect_attached_observations(attached)
        prepared = network_input(attached)
        if prepared.shape != (N_AGENTS, INPUT_DIM):
            raise RuntimeError(f"network input shape is {prepared.shape}, expected {(N_AGENTS, INPUT_DIM)}")
        actions = (1, 2)
        next_observations, rewards, terminated, truncated, _step_info = env.step(actions)
        _expect_raw_observations(next_observations)
        if len(rewards) != N_AGENTS:
            raise RuntimeError(f"reward length is {len(rewards)}, expected {N_AGENTS}")
        if terminated or truncated:
            raise RuntimeError("the first step ended the episode")
        print(
            f"reset observations {N_AGENTS} x {OBS_SIZE}, "
            f"task observations {N_AGENTS} x {TASK_OBS_SIZE}, "
            f"network input {prepared.shape}, actions {actions}"
        )
    finally:
        env.close()


def _check_action_interface():
    """Each learner returns one legal action per robot, greedy and during training."""
    env = make_warehouse()
    try:
        observations, _info = env.reset(seed=1)
        attached = attach_task(env.unwrapped, observations)
        _expect_attached_observations(attached)
        agents = (
            ("Q-learning", QLearningAgent(seed=1)),
            ("SARSA", SARSAAgent(seed=1)),
            ("REINFORCE", REINFORCEAgent()),
            ("PPO", PPOAgent()),
        )
        for name, agent in agents:
            for label, method in (("train", agent.choose_actions), ("greedy", agent.act_greedy)):
                actions = method(attached)
                _expect_actions(actions, f"{name} {label}")
                print(f"{name} {label} actions {actions}")
    finally:
        env.close()


def _train_one(name, seed, steps, eval_episodes):
    """Train one seed, then require the evaluation files train_seed writes."""
    settings_type, trainer = RUNNERS[name]
    settings = replace(
        settings_type(),
        total_env_steps=int(steps),
        eval_every_steps=int(steps),
    )
    output_dir = OUTPUT_ROOT / name.lower().replace("-", "")
    score = trainer(
        seed,
        settings,
        eval_episodes,
        output_dir,
        eval_seeds=EVAL_SEEDS[:eval_episodes],
        debug=False,
    )
    if not isinstance(score, dict) or "team_return_mean" not in score:
        raise RuntimeError(f"{name} did not return an evaluation score")
    directory = output_dir / f"seed_{seed}"
    checkpoint = directory / CHECKPOINTS[name]
    training_log = directory / "training_log.csv"
    eval_log = directory / "eval_log.csv"
    summary = directory / "final_summary.csv"
    for path in (checkpoint, training_log, eval_log, summary, directory / "protocol.json"):
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"missing saved result {path}")
    training_rows = _csv_rows(training_log)
    eval_rows = _csv_rows(eval_log)
    if not training_rows:
        raise RuntimeError(f"{name} training log has no updates")
    if not eval_rows or "team_return_mean" not in eval_rows[-1]:
        raise RuntimeError(f"{name} evaluation log has no score")
    logged_steps = int(float(training_rows[-1]["env_steps"]))
    if logged_steps < steps:
        raise RuntimeError(f"{name} logged {logged_steps} steps, expected at least {steps}")
    print(format_score(score))
    print(f"checkpoint {checkpoint.name}, training rows {len(training_rows)}, eval rows {len(eval_rows)}")


def _expect_raw_observations(observations):
    if len(observations) != N_AGENTS:
        raise RuntimeError(f"expected {N_AGENTS} observations, got {len(observations)}")
    for index, observation in enumerate(observations):
        array = np.asarray(observation)
        if array.shape != (OBS_SIZE,):
            raise RuntimeError(f"robot {index} observation shape is {array.shape}, expected {(OBS_SIZE,)}")
        if not np.isfinite(array).all():
            raise RuntimeError(f"robot {index} observation contains NaN or infinity")


def _expect_attached_observations(observations):
    if len(observations) != N_AGENTS:
        raise RuntimeError(f"expected {N_AGENTS} attached observations, got {len(observations)}")
    for index, observation in enumerate(observations):
        array = np.asarray(observation)
        if array.shape != (TASK_OBS_SIZE,):
            raise RuntimeError(
                f"robot {index} task observation shape is {array.shape}, expected {(TASK_OBS_SIZE,)}"
            )


def _expect_actions(actions, label):
    actions = tuple(actions)
    if len(actions) != N_AGENTS:
        raise RuntimeError(f"{label} returned {len(actions)} actions, expected {N_AGENTS}")
    for action in actions:
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise RuntimeError(f"{label} action {action!r} is not an int")
        if not 0 <= int(action) < N_ACTIONS:
            raise RuntimeError(f"{label} action {action} is outside 0..{N_ACTIONS - 1}")


def _csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    sys.exit(main())
