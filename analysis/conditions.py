"""Transfer and retrain on the other registered warehouses.

The comparison trains on rware-tiny-2ag-v2. This module checks one larger
layout that the installed package actually registers:

- rware-medium-6ag-hard-v2: six robots, hard request queue

Transfer and retrain are separate experiments. Transfer keeps the weights
saved from the tiny warehouse and asks them for actions on the new layout.
Retrain starts a new table on that layout and never reads the tiny weights.

The neural policies are not retrained here. Their input ends with a
two-robot identity, and the training loop stores rewards for two robots.
A four-robot or six-robot run would be a different network. They are still
included in the transfer test: each extra robot is given an all-zero
identity, which the tiny run never trained, and the wall mask uses the
grid being stepped on rather than the 11 by 10 tiny grid.

The registered environment is used as Gymnasium created it. The tiny shelf
guard is not wrapped around these layouts.

Run from the project root:

    python -m analysis.conditions
    python -m analysis.conditions --stage transfer
    python -m analysis.conditions --stage retrain --steps 5000
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import rware
import torch
from torch.distributions import Categorical

# Importing rware registers the layout ids used below.
del rware

from algorithms.QLEARNING.config import QLearningSettings
from algorithms.QLEARNING.qlearning import QLearningAgent, q_learning_target
from algorithms.SARSA.config import SARSASettings
from algorithms.SARSA.sarsa import SARSAAgent, sarsa_target
from algorithms.SARSA.state import state_key
from analysis.saved_policy import POLICIES, load_tuned_policy, tuned_checkpoint
from analysis.tune import _settings_ready
from environment.config import ENV_ID, GRID_COLS, GRID_ROWS, N_ACTIONS, N_AGENTS, OBS_SIZE
from shared.action_mask import (
    blocked_backward,
    blocked_forward,
    legal_action_ids,
    mask_backward_logits,
    mask_forward_logits,
    mask_toggle_logits,
    useless_toggle,
)
from shared.task_features import attach_task

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "results" / "reliability" / "conditions"

# Confirmed against rware/__init__.py. difficulty "" uses queue size
# n_agents * 1. difficulty "-hard" uses n_agents * 0.5, truncated to an int.
TARGET_IDS = ("rware-medium-6ag-hard-v2",)
TRANSFER_EPISODES = 5
TRANSFER_SEED_START = 6_000_000
RETRAIN_STEPS = 5_000
RETRAIN_EPISODES = 5
RETRAIN_TRAIN_SEED = 4_000_000
RETRAIN_EVAL_SEED = 5_000_000
TABULAR = ("qlearning", "sarsa")


def run_conditions(stage="all", steps=RETRAIN_STEPS, output=OUTPUT):
    """Inspect the layouts, then transfer, retrain, or both."""
    if stage not in {"all", "inspect", "transfer", "retrain"}:
        raise ValueError("stage must be all, inspect, transfer, or retrain")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    layouts = [describe(ENV_ID), *(describe(env_id) for env_id in TARGET_IDS)]
    report = {
        "source_env": ENV_ID,
        "layouts": layouts,
        "transfer": [],
        "retrain": [],
        "remarks": _layout_remarks(layouts),
    }
    if stage in {"all", "transfer"}:
        report["transfer"] = _transfer_all(layouts)
    elif (output / "summary.json").is_file():
        previous = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        report["transfer"] = previous.get("transfer") or []
    if stage in {"all", "retrain"}:
        report["retrain"] = _retrain_all(layouts, int(steps), output)
    elif (output / "summary.json").is_file():
        previous = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        report["retrain"] = previous.get("retrain") or []
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def load_report(output=OUTPUT):
    """Read summary.json, or return None when the layout report has not been written."""
    path = Path(output) / "summary.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def describe(env_id):
    """Facts needed to decide whether a tiny policy can be asked to act."""
    try:
        env = gym.make(env_id)
    except Exception as error:
        return {"env_id": env_id, "registered": False, "error": str(error)}
    try:
        warehouse = env.unwrapped
        observations, _info = env.reset(seed=0)
        length = int(np.asarray(observations[0]).reshape(-1).shape[0])
        return {
            "env_id": env_id,
            "registered": True,
            "n_agents": int(warehouse.n_agents),
            "grid_rows": int(warehouse.grid_size[0]),
            "grid_cols": int(warehouse.grid_size[1]),
            "shelves": int(len(warehouse.shelfs)),
            "request_queue_size": int(warehouse.request_queue_size),
            "max_steps": int(warehouse.max_steps),
            "observation_length": length,
            "actions": int(env.action_space[0].n),
            "same_observation": length == OBS_SIZE,
            "same_actions": int(env.action_space[0].n) == N_ACTIONS,
            "same_robot_count": int(warehouse.n_agents) == N_AGENTS,
        }
    finally:
        env.close()


def _layout_remarks(layouts):
    """One sentence per layout: robots, grid, shelves, queue, and observation length."""
    notes = []
    for layout in layouts:
        if not layout.get("registered"):
            notes.append(f"{layout['env_id']} is not registered: {layout.get('error', '')}")
            continue
        notes.append(
            f"{layout['env_id']} has {layout['n_agents']} robots on a grid of "
            f"{layout['grid_rows']} rows by {layout['grid_cols']} columns, "
            f"{layout['shelves']} shelves, and a request queue of "
            f"{layout['request_queue_size']}. Each observation has "
            f"{layout['observation_length']} values."
        )
    return notes


def _transfer_all(layouts):
    rows = []
    targets = [layout for layout in layouts if layout["env_id"] != ENV_ID and layout.get("registered")]
    for layout in targets:
        for spec in POLICIES:
            print(f"transfer {spec['name']} -> {layout['env_id']}", flush=True)
            rows.append(_transfer_one(spec, layout))
    return rows


def _transfer_one(spec, layout):
    """Play the tiny weights on one new layout. Do not update them."""
    base = {
        "experiment": "transfer",
        "algorithm": spec["name"],
        "env_id": layout["env_id"],
        "source": "tuned checkpoint",
    }
    if not layout["same_observation"] or not layout["same_actions"]:
        base.update(
            scored=False,
            reason=(
                f"The saved {spec['name']} policy reads observations of length "
                f"{OBS_SIZE} and {N_ACTIONS} actions. {layout['env_id']} has "
                f"length {layout['observation_length']} and {layout['actions']} actions, "
                "so the weights were not applied."
            ),
        )
        return base
    agent, chosen = load_tuned_policy(spec["key"])
    path = chosen["path"]
    player = TransferPlayer(spec["key"], agent, layout["grid_rows"], layout["grid_cols"])
    seeds = tuple(range(TRANSFER_SEED_START, TRANSFER_SEED_START + TRANSFER_EPISODES))
    score = _play(layout["env_id"], player, seeds)
    identity = (
        "Every robot keeps the identity it had in the tiny run."
        if layout["same_robot_count"]
        else (
            f"Robots 1 and 2 keep their trained identity. Robots 3 to "
            f"{layout['n_agents']} are given an all-zero identity, which the "
            "tiny run never used. The tables ignore identity and still share "
            "one action-value row per state."
        )
    )
    base.update(
        scored=True,
        checkpoint=str(path),
        trial=chosen["trial"],
        run_seed=chosen["seed"],
        tuned=chosen["tuned"],
        seeds=list(seeds),
        **score,
        reason=(
            "Weights from the selected tuned trial chose the actions. They were "
            "not updated. The wall mask uses this layout's grid. The toggle mask "
            "is left off, because it encodes the tiny highways. The tiny shelf "
            f"guard is not applied. {identity}"
        ),
    )
    print(
        f"  mean deliveries {score['deliveries_mean']:.2f} "
        f"over {score['episodes']} episodes",
        flush=True,
    )
    return base


def _retrain_all(layouts, steps, output):
    """Retrain on each larger layout. This pass does not reuse the tiny weights.

    Retrain starts a new table with the tuned settings. Transfer, run
    separately, keeps the tiny-warehouse weights and asks them for actions
    on the new layout.
    """
    rows = []
    targets = [layout for layout in layouts if layout["env_id"] != ENV_ID and layout.get("registered")]
    for layout in targets:
        for spec in POLICIES:
            print(f"retrain {spec['name']} on {layout['env_id']}", flush=True)
            if spec["key"] not in TABULAR:
                rows.append(
                    {
                        "experiment": "retrain",
                        "algorithm": spec["name"],
                        "env_id": layout["env_id"],
                        "scored": False,
                        "reason": (
                            f"{spec['name']} is not retrained on this layout. "
                            "Its network input ends with a two-robot identity and "
                            "its training loop stores two reward columns. Training "
                            "a wider network would be a new model, not a retrain "
                            "of the saved one. The transfer row tests the saved weights."
                        ),
                    }
                )
                continue
            if not layout["same_observation"] or not layout["same_actions"]:
                rows.append(
                    {
                        "experiment": "retrain",
                        "algorithm": spec["name"],
                        "env_id": layout["env_id"],
                        "scored": False,
                        "reason": (
                            "The state key reads the tiny observation layout. "
                            f"{layout['env_id']} does not match it, so no table was trained."
                        ),
                    }
                )
                continue
            rows.append(_retrain_one(spec, layout, steps, output))
    return rows


def _retrain_one(spec, layout, steps, output):
    """New table, warehouse reward only, then a greedy score on fresh seeds."""
    slug = layout["env_id"].replace("rware-", "").replace("-v2", "")
    directory = output / "retrain" / slug / spec["key"]
    directory.mkdir(parents=True, exist_ok=True)
    settings_cls = QLearningSettings if spec["key"] == "qlearning" else SARSASettings
    filename = "qlearning.npz" if spec["key"] == "qlearning" else "sarsa.npz"
    chosen = tuned_checkpoint(spec["key"])
    tuned = {} if chosen is None else _settings_ready(chosen["tuned"])
    settings = replace(settings_cls(), total_env_steps=int(steps), **tuned)
    seed = 0 if chosen is None else int(chosen["seed"])
    agent_cls = QLearningAgent if spec["key"] == "qlearning" else SARSAAgent
    agent = agent_cls(settings, seed=seed)
    trained, training_deliveries = _train_table(layout["env_id"], spec["key"], agent, steps)
    path = agent.save(directory / filename)
    seeds = tuple(range(RETRAIN_EVAL_SEED, RETRAIN_EVAL_SEED + RETRAIN_EPISODES))
    player = TransferPlayer(spec["key"], agent, layout["grid_rows"], layout["grid_cols"])
    score = _play(layout["env_id"], player, seeds)
    print(
        f"  trained {trained} steps, training deliveries {training_deliveries}, "
        f"greedy mean {score['deliveries_mean']:.2f}",
        flush=True,
    )
    return {
        "experiment": "retrain",
        "algorithm": spec["name"],
        "env_id": layout["env_id"],
        "scored": True,
        "steps": int(trained),
        "training_deliveries": int(training_deliveries),
        "checkpoint": str(path),
        "trial": None if chosen is None else chosen["trial"],
        "run_seed": seed,
        "tuned": tuned,
        "seeds": list(seeds),
        **score,
        "reason": (
            f"A new {spec['name']} table was trained for {trained} steps on "
            f"{layout['env_id']}. It did not load the tiny weights. "
            + (
                f"The step size and exploration are the selected trial {chosen['trial']}."
                if chosen is not None
                else "The table uses the default settings."
            )
            + " The update uses each robot's own warehouse reward and no stage bonus, so the "
            "score is the registered environment. The tiny shelf guard is not used. "
            f"Greedy evaluation uses seeds {seeds[0]} to {seeds[-1]}, which were "
            "not the training episodes."
        ),
    }


def _train_table(env_id, key, agent, steps):
    """Train the new table on this layout. It does not load the tiny-warehouse weights."""
    env = gym.make(env_id)
    trained = 0
    training_deliveries = 0
    episode_seed = RETRAIN_TRAIN_SEED
    try:
        warehouse = env.unwrapped
        rows, cols = (int(warehouse.grid_size[0]), int(warehouse.grid_size[1]))
        mask_toggle = rows == GRID_ROWS and cols == GRID_COLS
        while trained < steps:
            observations, _info = env.reset(seed=episode_seed)
            episode_seed += 1
            attached = attach_task(warehouse, observations)
            actions = (
                agent.choose_actions(attached, rows=rows, cols=cols, mask_toggle=mask_toggle)
                if key == "sarsa"
                else None
            )
            length = 0
            while trained < steps and length < int(warehouse.max_steps):
                if key == "qlearning":
                    actions = agent.choose_actions(attached, rows=rows, cols=cols, mask_toggle=mask_toggle)
                next_observations, rewards, terminated, truncated, _info = env.step(tuple(actions))
                trained += 1
                length += 1
                training_deliveries += sum(1 for reward in rewards if float(reward) > 0)
                next_attached = attach_task(warehouse, next_observations)
                if key == "qlearning":
                    _q_update(agent, attached, actions, rewards, next_attached, rows, cols, mask_toggle)
                    actions = None
                else:
                    next_actions = agent.choose_actions(
                        next_attached, rows=rows, cols=cols, mask_toggle=mask_toggle
                    )
                    _sarsa_update(agent, attached, actions, rewards, next_attached, next_actions)
                    actions = next_actions
                attached = next_attached
                if terminated or truncated:
                    break
            agent.finish_episode()
    finally:
        env.close()
    return trained, training_deliveries


def _q_update(agent, observations, actions, rewards, next_observations, rows, cols, mask_toggle):
    """Off-policy backup for however many robots this layout has.

    The shared QLearningAgent.backup insists on two robots because that is
    the comparison warehouse. This copy of the same target updates one row
    per robot and does not change that class.
    """
    gamma = agent.settings.gamma
    alpha = agent.settings.alpha
    for robot, observation in enumerate(observations):
        state = state_key(observation)
        nxt = state_key(next_observations[robot])
        legal = legal_action_ids(next_observations[robot], rows=rows, cols=cols, mask_toggle=mask_toggle)
        target = q_learning_target(
            float(rewards[robot]), agent.q.max_value(nxt, legal), gamma, terminal=False
        )
        agent.q.update(state, int(actions[robot]), target, alpha)


def _sarsa_update(agent, observations, actions, rewards, next_observations, next_actions):
    """On-policy backup. The next action is the one just chosen, not the max."""
    gamma = agent.settings.gamma
    alpha = agent.settings.alpha
    for robot, observation in enumerate(observations):
        state = state_key(observation)
        nxt = state_key(next_observations[robot])
        next_q = agent.q.get(nxt, int(next_actions[robot]))
        target = sarsa_target(float(rewards[robot]), next_q, gamma, terminal=False)
        agent.q.update(state, int(actions[robot]), target, alpha)


class TransferPlayer:
    """Greedy actions from a tiny policy, one per robot on the live layout.

    Tables read the state key directly, so a new robot count needs no
    identity slot. Networks were built for two identity bits. A robot past
    the second gets zeros there. REINFORCE keeps a memory the size of the
    current robot count and clears it at every episode start.
    """

    def __init__(self, key, agent, rows, cols):
        self.key = key
        self.agent = agent
        self.rows = int(rows)
        self.cols = int(cols)
        self.memory = None

    def reset(self):
        """Drop the network memory so the next episode starts fresh."""
        self.memory = None

    def __call__(self, warehouse, observations, greedy=True):
        """Return one action per robot from the tiny-warehouse policy."""
        attached = attach_task(warehouse, observations)
        if self.key in TABULAR:
            same_grid = self.rows == GRID_ROWS and self.cols == GRID_COLS
            if greedy:
                return self.agent.act_greedy(
                    attached, rows=self.rows, cols=self.cols, mask_toggle=same_grid
                )
            return self.agent.choose_actions(
                attached, rows=self.rows, cols=self.cols, mask_toggle=same_grid
            )
        array = _with_identity(attached)
        blocked = blocked_forward(array, rows=self.rows, cols=self.cols)
        blocked_back = blocked_backward(array, rows=self.rows, cols=self.cols)
        if self.key == "ppo":
            # The toggle mask encodes the tiny highways. On another grid it
            # would close a legal drop, so only the wall mask is transferred.
            same_grid = self.rows == GRID_ROWS and self.cols == GRID_COLS
            return _ppo_actions(
                self.agent, array, blocked, blocked_back, mask_toggle=same_grid, greedy=greedy
            )
        return self._reinforce_actions(array, blocked, blocked_back, greedy=greedy)

    def _reinforce_actions(self, array, blocked, blocked_back, greedy=True):
        """REINFORCE actions for the robots on this layout. Memory lasts for one episode."""
        if self.memory is not None and self.memory.shape[1] != array.shape[0]:
            self.memory = None
        scaled = self.agent._scaled(array)
        step = torch.as_tensor(scaled, device=self.agent.device).unsqueeze(1)
        self.agent.policy.eval()
        with torch.no_grad():
            logits, self.memory = self.agent.policy(step, self.memory)
        closed = torch.as_tensor(np.asarray(blocked).reshape(-1), dtype=torch.bool, device=self.agent.device)
        closed_back = torch.as_tensor(
            np.asarray(blocked_back).reshape(-1), dtype=torch.bool, device=self.agent.device
        )
        logits = mask_backward_logits(mask_forward_logits(logits.squeeze(1), closed), closed_back)
        actions = torch.argmax(logits, dim=-1) if greedy else Categorical(logits=logits).sample()
        return tuple(int(action) for action in actions.tolist())


def _with_identity(attached):
    rows = []
    for index, observation in enumerate(attached):
        identity = np.zeros(N_AGENTS, dtype=np.float32)
        if index < N_AGENTS:
            identity[index] = 1.0
        vector = np.asarray(observation, dtype=np.float32).reshape(-1)
        rows.append(np.concatenate([vector, identity]))
    return np.stack(rows)


def _ppo_actions(agent, array, blocked, blocked_back, mask_toggle=True, greedy=True):
    """PPO actions on this layout. The wall mask follows the grid being stepped on."""
    tensor = torch.as_tensor(np.ascontiguousarray(array), dtype=torch.float32, device=agent.device)
    features = agent._scale_destination(tensor)
    with torch.no_grad():
        logits = agent.actor(features)
        closed = torch.as_tensor(np.asarray(blocked).reshape(-1), dtype=torch.bool, device=agent.device)
        closed_back = torch.as_tensor(np.asarray(blocked_back).reshape(-1), dtype=torch.bool, device=agent.device)
        logits = mask_backward_logits(mask_forward_logits(logits, closed), closed_back)
        if mask_toggle and agent.settings.mask_useless_toggle:
            toggle = useless_toggle(array)
            toggle_tensor = torch.as_tensor(np.asarray(toggle).reshape(-1), dtype=torch.bool, device=agent.device)
            logits = mask_toggle_logits(logits, toggle_tensor)
        actions = torch.argmax(logits, dim=-1) if greedy else Categorical(logits=logits).sample()
    return tuple(int(action) for action in actions.tolist())


def _play(env_id, player, seeds):
    """Play the given seeds and return mean deliveries, return, and success."""
    env = gym.make(env_id)
    deliveries = []
    returns = []
    try:
        for seed in seeds:
            observations, _info = env.reset(seed=int(seed))
            if hasattr(player, "reset"):
                player.reset()
            total = 0.0
            count = 0
            warehouse = env.unwrapped
            for _step in range(int(warehouse.max_steps)):
                actions = player(warehouse, observations)
                if len(actions) != warehouse.n_agents:
                    raise RuntimeError(
                        f"{env_id} needs {warehouse.n_agents} actions, got {len(actions)}"
                    )
                observations, rewards, terminated, truncated, _info = env.step(tuple(int(action) for action in actions))
                total += float(sum(rewards))
                count += sum(1 for reward in rewards if float(reward) > 0)
                if terminated or truncated:
                    break
            deliveries.append(count)
            returns.append(total)
    finally:
        env.close()
    mean = float(np.mean(deliveries))
    spread = float(np.std(deliveries, ddof=1)) if len(deliveries) > 1 else 0.0
    return {
        "episodes": len(deliveries),
        "deliveries_mean": mean,
        "deliveries_std": spread,
        "team_return_mean": float(np.mean(returns)),
        "success_rate": float(np.mean([count > 0 for count in deliveries])),
        "episode_deliveries": [int(count) for count in deliveries],
    }


def main():
    """Inspect the other layouts, then transfer the tiny weights, retrain the tables, or both."""
    parser = argparse.ArgumentParser(description="Transfer and retrain on the other warehouses.")
    parser.add_argument("--stage", choices=("all", "inspect", "transfer", "retrain"), default="all")
    parser.add_argument("--steps", type=int, default=RETRAIN_STEPS)
    args = parser.parse_args()
    if args.steps < 1:
        raise SystemExit("retrain needs at least one environment step")
    run_conditions(args.stage, args.steps)


if __name__ == "__main__":
    main()
