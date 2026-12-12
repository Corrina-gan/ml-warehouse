"""Per-episode trace of what each robot actually did.

Every episode appends one summary row. A full step trace is written for the
first episode and the last episode. A trace of every delivery filled the disk
once the policy started delivering, and that stopped training.
The warehouse environment is not modified.

The step trace records the action the policy chose and the action that
took effect, the cell and direction, and the Manhattan distance to the
shelf assigned to that robot. The summary counts blocked forwards,
revisits of the same cell and direction, forward-and-back moves, spins,
and how many steps each robot took to pick a shelf up.
"""

import csv
import json
from pathlib import Path

import numpy as np

from environment.config import ACTION_NAMES, FORWARD, LEFT, N_AGENTS, NOOP, OBS_SIZE, RIGHT, TOGGLE_LOAD
from shared.observation import REQUESTED_HERE_INDEX
from shared.task_features import DIAMETER

_DIRECTIONS = ("up", "down", "left", "right")
# Clockwise order used by the warehouse turn actions.
_CLOCKWISE = ("up", "right", "down", "left")
_TURNS = (LEFT, RIGHT)
_SUMMARY_FIELDS = (
    "episode",
    "steps",
    "team_reward",
    "shaped_reward",
    "deliveries",
    "pickups",
    "pickup_attempts",
    "blocked_forwards",
    "forward",
    "backward",
    "left",
    "right",
    "toggle_load",
    "noop",
    "on_requested_shelf",
    "toggle_on_requested",
    "mean_toggle_probability",
    "repeated_states",
    "forward_backs",
    "spin_steps",
    "rewritten_actions",
)
for _robot in range(1, N_AGENTS + 1):
    _SUMMARY_FIELDS += (
        f"robot_{_robot}_steps_to_pickup",
        f"robot_{_robot}_blocked",
        f"robot_{_robot}_repeated_states",
        f"robot_{_robot}_forward_backs",
        f"robot_{_robot}_spin_steps",
        f"robot_{_robot}_start_shelf_distance",
        f"robot_{_robot}_min_shelf_distance",
    )


def write_episode_debug(directory, episode_index, transitions, probabilities=None, keep_trace=False):
    """Append the episode summary and, when requested, the step trace."""
    directory = Path(directory)
    debug_dir = directory / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    steps = _step_rows(transitions, probabilities)
    summary = _summary(episode_index, steps)
    _append_summary(debug_dir / "episode_summaries.csv", summary)
    if keep_trace or episode_index == 1:
        path = debug_dir / "traces" / f"episode_{int(episode_index):04d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"summary": summary, "steps": steps}, indent=2) + "\n", encoding="utf-8")
    return summary


def _step_rows(transitions, probabilities):
    """One row per robot per step, including the action that actually took effect.

    Observation index 2 is the carrying bit. The task value at OBS_SIZE + 4
    is 1 while that carried shelf is still requested. A repeated state is a
    cell and facing seen earlier in the episode. A forward-back lands on the
    cell just left, and spinning starts on the second turn that does not move.
    """
    rows = []
    seen = [set() for _robot in range(N_AGENTS)]
    left_from = [None] * N_AGENTS
    spin_run = [0] * N_AGENTS
    for index, transition in enumerate(transitions):
        probs = None
        if probabilities is not None and index < len(probabilities) and probabilities[index] is not None:
            probs = np.asarray(probabilities[index], dtype=np.float64)
        for robot in range(len(transition.actions)):
            before = np.asarray(transition.observations[robot], dtype=np.float64).reshape(-1)
            after = np.asarray(transition.next_observations[robot], dtype=np.float64).reshape(-1)
            action = int(transition.actions[robot])
            applied = _applied_action(before, after, action)
            carrying_before = bool(before[2] > 0.5)
            carrying_after = bool(after[2] > 0.5)
            carrying_requested = before.shape[0] > OBS_SIZE + 4 and bool(before[OBS_SIZE + 4] > 0.5)
            requested_here = before.shape[0] > REQUESTED_HERE_INDEX and bool(before[REQUESTED_HERE_INDEX] > 0.5)
            blocked = action == FORWARD and float(before[0]) == float(after[0]) and float(before[1]) == float(after[1])
            warehouse = float(transition.rewards[robot])
            shaped = float(transition.learning_rewards[robot])
            position = (int(before[0]), int(before[1]))
            arrived = (int(after[0]), int(after[1]))
            direction = _orientation(before)
            moved = arrived != position
            state = (position[0], position[1], direction)
            repeated = state in seen[robot]
            seen[robot].add(state)
            forward_back = moved and left_from[robot] == arrived
            if moved:
                left_from[robot] = position
            if (not moved) and action in _TURNS:
                spin_run[robot] += 1
            else:
                spin_run[robot] = 0
            row = {
                "t": index,
                "robot": robot,
                "x": position[0],
                "y": position[1],
                "direction": direction,
                "orientation": direction,
                "action": ACTION_NAMES[action],
                "applied_action": ACTION_NAMES[applied],
                "shelf_distance": _shelf_distance(before),
                "carrying": carrying_before,
                "carrying_requested": carrying_requested,
                "requested_here": requested_here and not carrying_before,
                "pickup_attempted": action == TOGGLE_LOAD and not carrying_before,
                "pickup_successful": (not carrying_before) and carrying_after,
                "delivery_attempted": carrying_requested and action == FORWARD,
                "delivery_successful": warehouse > 0.0,
                "warehouse_reward": warehouse,
                "shaped_reward": shaped,
                "blocked": blocked,
                "repeated_state": repeated,
                "forward_back": forward_back,
                "spinning": spin_run[robot] >= 2,
            }
            if probs is not None and robot < probs.shape[0]:
                for name, value in zip(ACTION_NAMES, probs[robot]):
                    row[f"p_{name.lower().replace(' ', '_').replace('-', '_').replace('/', '_')}"] = float(value)
            rows.append(row)
    return rows


def _summary(episode_index, steps):
    """Collapse the step rows into one CSV record of action counts, deliveries, and pace faults.

    Per-robot columns match _SUMMARY_FIELDS. The mean toggle probability is
    filled only when the trace stored an action distribution.
    """
    counts = {name: 0 for name in ("noop", "forward", "backward", "left", "right", "toggle_load")}
    key = {
        "No Operation": "noop",
        "Forward": "forward",
        "Backward": "backward",
        "Turn Left": "left",
        "Turn Right": "right",
        "Toggle Load": "toggle_load",
    }
    toggle_probability = []
    per_robot = [_robot_tally() for _robot in range(N_AGENTS)]
    for row in steps:
        counts[key[row["action"]]] += 1
        if "p_toggle_load" in row:
            toggle_probability.append(row["p_toggle_load"])
        robot = int(row["robot"])
        if robot >= N_AGENTS:
            continue
        tally = per_robot[robot]
        if row["blocked"]:
            tally["blocked"] += 1
        if row["repeated_state"]:
            tally["repeated_states"] += 1
        if row["forward_back"]:
            tally["forward_backs"] += 1
        if row["spinning"]:
            tally["spin_steps"] += 1
        # The pickup step still has a before-distance. Later steps are the carry.
        distance = row["shelf_distance"]
        if tally["steps_to_pickup"] == "" and distance is not None:
            if tally["start_shelf_distance"] == "":
                tally["start_shelf_distance"] = distance
            if tally["min_shelf_distance"] == "":
                tally["min_shelf_distance"] = distance
            elif distance < tally["min_shelf_distance"]:
                tally["min_shelf_distance"] = distance
        if tally["steps_to_pickup"] == "" and row["pickup_successful"]:
            tally["steps_to_pickup"] = int(row["t"]) + 1
    summary = {
        "episode": int(episode_index),
        "steps": len({row["t"] for row in steps}) if steps else 0,
        "team_reward": float(sum(row["warehouse_reward"] for row in steps)),
        "shaped_reward": float(sum(row["shaped_reward"] for row in steps)),
        "deliveries": int(sum(1 for row in steps if row["delivery_successful"])),
        "pickups": int(sum(1 for row in steps if row["pickup_successful"])),
        "pickup_attempts": int(sum(1 for row in steps if row["pickup_attempted"])),
        "blocked_forwards": int(sum(1 for row in steps if row["blocked"])),
        "on_requested_shelf": int(sum(1 for row in steps if row["requested_here"])),
        "toggle_on_requested": int(
            sum(1 for row in steps if row["requested_here"] and row["action"] == "Toggle Load")
        ),
        **counts,
        "mean_toggle_probability": ""
        if not toggle_probability
        else float(sum(toggle_probability) / len(toggle_probability)),
        "repeated_states": int(sum(tally["repeated_states"] for tally in per_robot)),
        "forward_backs": int(sum(tally["forward_backs"] for tally in per_robot)),
        "spin_steps": int(sum(tally["spin_steps"] for tally in per_robot)),
        "rewritten_actions": int(sum(1 for row in steps if row["action"] != row["applied_action"])),
    }
    for index, tally in enumerate(per_robot, start=1):
        summary[f"robot_{index}_steps_to_pickup"] = tally["steps_to_pickup"]
        summary[f"robot_{index}_blocked"] = tally["blocked"]
        summary[f"robot_{index}_repeated_states"] = tally["repeated_states"]
        summary[f"robot_{index}_forward_backs"] = tally["forward_backs"]
        summary[f"robot_{index}_spin_steps"] = tally["spin_steps"]
        summary[f"robot_{index}_start_shelf_distance"] = tally["start_shelf_distance"]
        summary[f"robot_{index}_min_shelf_distance"] = tally["min_shelf_distance"]
    return summary


def _robot_tally():
    return {
        "blocked": 0,
        "repeated_states": 0,
        "forward_backs": 0,
        "spin_steps": 0,
        "steps_to_pickup": "",
        "start_shelf_distance": "",
        "min_shelf_distance": "",
    }


def _append_summary(path, summary):
    new_file = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_SUMMARY_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({field: summary[field] for field in _SUMMARY_FIELDS})


def _applied_action(before, after, chosen):
    """Action that changed the robot. A rejected forward or toggle becomes a no-op."""
    if int(before[0]) != int(after[0]) or int(before[1]) != int(after[1]):
        return FORWARD
    before_direction = _orientation(before)
    after_direction = _orientation(after)
    if before_direction != after_direction:
        return _turn_between(before_direction, after_direction)
    if bool(before[2] > 0.5) != bool(after[2] > 0.5):
        return TOGGLE_LOAD
    return NOOP


def _turn_between(before_direction, after_direction):
    """RIGHT for one clockwise step. Any other change, including an unknown facing, is LEFT."""
    if before_direction not in _CLOCKWISE or after_direction not in _CLOCKWISE:
        return LEFT
    start = _CLOCKWISE.index(before_direction)
    arrived = _CLOCKWISE.index(after_direction)
    if (start + 1) % 4 == arrived:
        return RIGHT
    return LEFT


def _shelf_distance(observation):
    """Manhattan cells to the shelf assigned to this robot, or None when it has none.

    A robot that is carrying the requested shelf is on that shelf, so the
    distance is 0. A robot carrying any other shelf is walking back to
    storage, and this distance does not describe that walk.
    """
    if observation.shape[0] <= OBS_SIZE + 1:
        return None
    carrying = bool(observation[2] > 0.5)
    carrying_requested = observation.shape[0] > OBS_SIZE + 4 and bool(observation[OBS_SIZE + 4] > 0.5)
    if carrying_requested:
        return 0
    if carrying:
        return None
    dx = float(observation[OBS_SIZE]) * DIAMETER
    dy = float(observation[OBS_SIZE + 1]) * DIAMETER
    distance = int(round(abs(dx) + abs(dy)))
    if distance == 0:
        requested_here = (
            observation.shape[0] > REQUESTED_HERE_INDEX and bool(observation[REQUESTED_HERE_INDEX] > 0.5)
        )
        if not requested_here:
            return None
    return distance


def _orientation(observation):
    """Facing name from the four direction bits, or unknown when they are not a one-hot."""
    bits = observation[3:7] > 0.5
    if int(bits.sum()) != 1:
        return "unknown"
    return _DIRECTIONS[int(np.argmax(bits))]
