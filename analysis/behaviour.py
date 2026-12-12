"""Robot, shelf, and request-change checks on the evaluation episodes.

Bias here means a repeated gap: one robot delivers less, one shelf region
is requested and never delivered, or toggle is spent where it cannot pick
up or put down. The request queue changes only when a delivery replaces a
requested shelf. Deliveries before that change answer the original request.
Steps from the change to the next delivery are the time taken to adapt.
Deliveries after the change are the response to the new request.

The episodes are the evaluation seeds, so this describes the same test the
comparison already reports. ``source="tuned"`` plays each algorithm's best
tuned checkpoint. ``source="baseline"`` plays the default checkpoint in
results/official, training seed 0. Baseline results are written to their
own folder. The shelf guard stays on, because that is the warehouse those
policies were trained in.

Run from the project root:

    python -m analysis.behaviour
    python -m analysis.behaviour --source baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.saved_policy import POLICIES, load_baseline_policy, load_tuned_policy
from environment.config import EVAL_SEEDS, TOGGLE_LOAD
from environment.environment import make_warehouse
from shared.evaluation import seed_action_rng
from shared.task_features import attach_task

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "results" / "reliability" / "behaviour"
BASELINE_OUTPUT = PROJECT_ROOT / "results" / "reliability" / "behaviour_baseline"
# Saved tuned reports. A baseline run must not replace either file.
_TUNED_OUTPUTS = (
    OUTPUT,
    PROJECT_ROOT / "results" / "reliability_checks" / "behaviour",
)


def run_behaviour(output=None, seeds=EVAL_SEEDS, source="tuned"):
    """Trace one checkpoint per algorithm and write the bias and adaptation tables.

    ``source="tuned"`` reads results/tuning. ``source="baseline"`` reads the
    default checkpoints in results/official and writes a separate report.
    """
    if source == "tuned":
        load_checkpoint = load_tuned_policy
        label = "tuned checkpoint"
        checkpoint_root = "results/tuning"
        default_output = OUTPUT
    elif source == "baseline":
        load_checkpoint = load_baseline_policy
        label = "baseline checkpoint"
        checkpoint_root = "results/official"
        default_output = BASELINE_OUTPUT
    else:
        raise ValueError("source must be tuned or baseline")
    output = Path(default_output if output is None else output)
    if source == "baseline" and _is_tuned_output(output):
        raise ValueError("baseline results must be written to their own folder")
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds:
        raise ValueError("behaviour needs at least one episode seed")
    algorithms = []
    for spec in POLICIES:
        agent, chosen = load_checkpoint(spec["key"])
        if not _checkpoint_matches(chosen["path"], source):
            raise RuntimeError(
                f"{spec['name']} loaded {chosen['path']}, which is not a {label}"
            )
        place = (
            f"trial {chosen['trial']} seed {chosen['seed']}"
            if chosen.get("trial") is not None
            else f"default seed {chosen['seed']}"
        )
        print(
            f"{spec['name']}: {place}, "
            f"tracing {len(seeds)} evaluation episodes",
            flush=True,
        )
        episodes = [_trace(agent.act_greedy, seed) for seed in seeds]
        report = _summarise(spec["name"], chosen, episodes)
        algorithms.append(report)
        print(
            f"{spec['name']}: wasted toggles {report['wasted_toggles']}, "
            f"queue changes {report['adaptation']['changes']}",
            flush=True,
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": label,
        "checkpoint_root": checkpoint_root,
        "seeds": list(seeds),
        "episodes": len(seeds),
        "algorithms": algorithms,
    }
    (output / "behaviour.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_report(output=OUTPUT):
    """Read behaviour.json, or return None when that report has not been written."""
    path = Path(output) / "behaviour.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _trace(choose_actions, seed):
    """Score one greedy episode and count deliveries, failed pickups, and wasted toggles.

    The reward does not store these warehouse facts. A failed pickup is an
    empty robot that toggles load and is still empty. A wasted toggle is any
    toggle that leaves the load unchanged, including those failed pickups.
    """
    env = make_warehouse()
    try:
        warehouse = env.unwrapped
        observations, _info = env.reset(seed=int(seed))
        seed_action_rng(seed)
        rows, cols = (int(warehouse.grid_size[0]), int(warehouse.grid_size[1]))
        origins = {}
        _remember(origins, warehouse)
        robots = [0 for _ in warehouse.agents]
        failed_pickups = 0
        wasted_toggles = 0
        toggle_attempts = 0
        requested = {}
        delivered_shelves = {}
        changes = []
        delivery_steps = []
        # Count the opening queue before any move. A shelf delivered on the
        # first step has already left the queue when the step returns.
        previous = _queue_ids(warehouse)
        _count_cells(requested, origins, previous)
        for step_index in range(int(warehouse.max_steps)):
            carrying = [agent.carrying_shelf is not None for agent in warehouse.agents]
            attached = attach_task(warehouse, observations)
            actions = tuple(int(action) for action in choose_actions(attached))
            observations, rewards, terminated, truncated, _info = env.step(actions)
            for robot, reward in enumerate(rewards):
                if float(reward) > 0:
                    robots[robot] += 1
                    delivery_steps.append(step_index)
            for robot, action in enumerate(actions):
                if action != TOGGLE_LOAD:
                    continue
                toggle_attempts += 1
                still = warehouse.agents[robot].carrying_shelf is not None
                if carrying[robot] == still:
                    wasted_toggles += 1
                    if not carrying[robot]:
                        failed_pickups += 1
            _remember(origins, warehouse)
            current = _queue_ids(warehouse)
            left = previous - current
            if left:
                changes.append(step_index)
                _count_cells(delivered_shelves, origins, left)
            _count_cells(requested, origins, current - previous)
            previous = current
            if terminated or truncated:
                break
        return {
            "seed": int(seed),
            "rows": rows,
            "cols": cols,
            "robot_deliveries": robots,
            "failed_pickups": failed_pickups,
            "wasted_toggles": wasted_toggles,
            "toggle_attempts": toggle_attempts,
            "requested": {_cell_name(cell): count for cell, count in requested.items()},
            "delivered": {_cell_name(cell): count for cell, count in delivered_shelves.items()},
            "changes": changes,
            "delivery_steps": delivery_steps,
        }
    finally:
        env.close()


def _summarise(name, chosen, episodes):
    """Add the traced episodes into robot, shelf, toggle, and adaptation totals."""
    robot_count = max(len(episode["robot_deliveries"]) for episode in episodes)
    robots = []
    for index in range(robot_count):
        total = sum(episode["robot_deliveries"][index] for episode in episodes)
        robots.append(
            {
                "robot": f"Robot {index + 1}",
                "deliveries": int(total),
                "average_deliveries": total / len(episodes),
            }
        )
    shelves = _merge_shelves(episodes)
    regions = _regions_from_shelves(shelves)
    adaptation = _adaptation(episodes)
    toggles = {
        "toggle_attempts": int(sum(episode["toggle_attempts"] for episode in episodes)),
        "failed_pickups": int(sum(episode["failed_pickups"] for episode in episodes)),
        "wasted_toggles": int(sum(episode["wasted_toggles"] for episode in episodes)),
    }
    report = {
        "algorithm": name,
        "checkpoint": str(chosen["path"]),
        "trial": chosen["trial"],
        "run_seed": chosen["seed"],
        "tuned": chosen["tuned"],
        "robots": robots,
        "regions": regions,
        "shelves": shelves,
        **toggles,
        "adaptation": adaptation,
    }
    report["remarks"] = _remarks(report, len(episodes))
    return report


def _adaptation(episodes):
    """Measure deliveries before and after the request queue changes.

    The first change splits each episode. Steps from a change to the next
    delivery are the wait, and a change with no later delivery is unresolved.
    """
    before = []
    after = []
    gaps = []
    unresolved = 0
    changes = 0
    for episode in episodes:
        change_steps = episode["changes"]
        delivery_steps = episode["delivery_steps"]
        changes += len(change_steps)
        if not change_steps:
            before.append(len(delivery_steps))
            after.append(0)
            continue
        first = change_steps[0]
        before.append(sum(1 for step in delivery_steps if step <= first))
        after.append(sum(1 for step in delivery_steps if step > first))
        for change in change_steps:
            later = [step for step in delivery_steps if step > change]
            if later:
                gaps.append(later[0] - change)
            else:
                unresolved += 1
    return {
        "deliveries_before_change_mean": _mean(before),
        "deliveries_after_change_mean": _mean(after),
        "episodes_with_a_change": int(sum(1 for episode in episodes if episode["changes"])),
        "changes": int(changes),
        "followed_by_delivery": int(len(gaps)),
        "unresolved_changes": int(unresolved),
        "mean_steps_to_next_delivery": None if not gaps else _mean(gaps),
    }


def _remarks(report, episodes):
    """Sentences on the robot gap, wasted toggles, and the response to a queue change."""
    robots = report["robots"]
    averages = ", ".join(
        f"{row['robot']} {row['average_deliveries']:.2f}" for row in robots
    )
    notes = [
        f"Over {episodes} evaluation episodes, average deliveries were {averages}."
    ]
    if robots and max(row["average_deliveries"] for row in robots) == 0:
        notes.append(
            "No robot delivered, so this check cannot show a robot that "
            "is favoured. It can still show wasted actions and which shelves were asked for."
        )
    elif len(robots) >= 2:
        ordered = sorted(robots, key=lambda row: row["average_deliveries"])
        low, high = ordered[0], ordered[-1]
        if high["average_deliveries"] > low["average_deliveries"]:
            notes.append(
                f"{high['robot']} delivered more than {low['robot']} on these episodes."
            )
        else:
            notes.append("The robots delivered the same amount on these episodes.")
    wasted = report["wasted_toggles"]
    failed = report["failed_pickups"]
    notes.append(
        f"Toggle was used {report['toggle_attempts']} times. {wasted} of those "
        f"did not change what the robot was carrying, and {failed} of those "
        f"were failed pickups by an empty robot. A failed pickup is counted in both."
    )
    adaptation = report["adaptation"]
    if adaptation["changes"] == 0:
        notes.append(
            "The request queue did not change. In this warehouse a new request "
            "is issued only when a delivery replaces one, so there was no second "
            "task to adapt to. Deliveries before a change are the whole episode."
        )
    else:
        wait = adaptation["mean_steps_to_next_delivery"]
        wait_text = "not observed" if wait is None else f"{wait:.1f} steps"
        notes.append(
            f"The queue changed {adaptation['changes']} times. "
            f"Mean deliveries before the first change were "
            f"{adaptation['deliveries_before_change_mean']:.2f}, and "
            f"{adaptation['deliveries_after_change_mean']:.2f} after it. "
            f"Mean steps from a change to the next delivery: {wait_text}. "
            f"{adaptation['unresolved_changes']} changes had no later delivery."
        )
    return notes


def _regions_from_shelves(shelves):
    totals = {}
    for shelf in shelves:
        row = totals.setdefault(
            shelf["region"],
            {"region": shelf["region"], "requested": 0, "delivered": 0},
        )
        row["requested"] += int(shelf["requested"])
        row["delivered"] += int(shelf["delivered"])
    return sorted(totals.values(), key=lambda row: row["region"])


def _merge_shelves(episodes):
    """Sum how often each shelf was requested and delivered across episodes."""
    requested = {}
    delivered = {}
    for episode in episodes:
        for cell, count in episode["requested"].items():
            requested[cell] = requested.get(cell, 0) + int(count)
        for cell, count in episode["delivered"].items():
            delivered[cell] = delivered.get(cell, 0) + int(count)
    cells = sorted(set(requested) | set(delivered))
    rows = []
    for cell in cells:
        column, row = cell.strip("()").split(",")
        rows.append(
            {
                "shelf": cell,
                "region": _region((int(column), int(row)), episodes[0]["cols"], episodes[0]["rows"]),
                "requested": int(requested.get(cell, 0)),
                "delivered": int(delivered.get(cell, 0)),
            }
        )
    return rows


def _count_cells(counts, origins, shelf_ids):
    for shelf_id in shelf_ids:
        cell = origins[shelf_id]
        counts[cell] = counts.get(cell, 0) + 1


def _remember(origins, warehouse):
    for shelf in warehouse.request_queue:
        origins.setdefault(id(shelf), (int(shelf.x), int(shelf.y)))


def _queue_ids(warehouse):
    return {id(shelf) for shelf in warehouse.request_queue}


def _region(cell, cols, rows):
    column, row = cell
    if column < cols / 3:
        horizontal = "left"
    elif column >= (2 * cols) / 3:
        horizontal = "right"
    else:
        horizontal = "centre"
    vertical = "upper" if row < rows / 2 else "lower"
    return f"{vertical} {horizontal}"


def _cell_name(cell):
    return f"({cell[0]}, {cell[1]})"


def _mean(values):
    return float(sum(values) / len(values))


def _is_tuned_output(output):
    resolved = Path(output).resolve()
    return any(resolved == path.resolve() for path in _TUNED_OUTPUTS)


def _checkpoint_matches(path, source):
    folder = "official" if source == "baseline" else "tuning"
    return folder in Path(path).parts


def main():
    """Trace the tuned or baseline checkpoints and write the behaviour report."""
    parser = argparse.ArgumentParser(
        description="Score saved checkpoints on robot and shelf delivery checks."
    )
    parser.add_argument(
        "--source",
        choices=("tuned", "baseline"),
        default="tuned",
        help="tuned reads results/tuning. baseline reads results/official and writes a separate report.",
    )
    args = parser.parse_args()
    run_behaviour(source=args.source)


if __name__ == "__main__":
    main()
