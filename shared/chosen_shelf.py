"""Play the shelves a user assigned to each robot.

reset() still draws the usual random request queue. This module replaces
that queue with the requested shelves, then stops when those shelves have
been carried to a goal and put back on a storage cell. The environment's
own step replaces a delivered shelf with a new random request; that
replacement is cleared so the playback stays on the shelves the user asked
for. A robot with an empty assignment waits in place. Each assigned robot
walks to its shelf, delivers it, and puts it back in storage before the
request is finished. The warehouse source and the random-request path are
unchanged.
"""

import time
import warnings

from environment.config import MAX_STEPS, N_AGENTS, NOOP, TOGGLE_LOAD
from environment.environment import make_warehouse
from shared.evaluation import seed_action_rng
from shared.observation import REQUESTED_HERE_INDEX
from shared.shelf_catalog import find_shelf, shelf_code
from shared.steer import StuckRecovery
from shared.task_features import attach_task


def play_shelf_plan(choose, plan, seed):
    """Greedy episode for the shelves assigned to each robot.

    plan has one tuple of shelf codes per robot. An empty tuple means that
    robot stays in place for the whole episode. A robot with several codes
    carries them one after another.     The episode ends when every requested shelf has been carried to a goal
    and put back down on a storage cell, or at 500 steps. Reaching the goal
    is the delivery. The pickup is finished only after the shelf is back
    in storage.
    """
    plan = tuple(tuple(str(code) for code in group) for group in plan)
    if len(plan) != N_AGENTS:
        raise ValueError(f"expected {N_AGENTS} robot assignments, got {len(plan)}")
    flat = [code for group in plan for code in group]
    if not flat:
        raise ValueError("request at least one shelf")
    if len(flat) != len(set(flat)):
        raise ValueError("each shelf ID can be requested once")

    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module=r"gymnasium\.utils\.passive_env_checker",
    )
    started = time.perf_counter()
    env = make_warehouse()
    try:
        env.reset(seed=int(seed))
        seed_action_rng(int(seed))
        warehouse = env.unwrapped
        groups = []
        origins = []
        for robot, codes in enumerate(plan):
            shelves = []
            for code in codes:
                shelf = find_shelf(warehouse, code)
                if shelf is None:
                    known = shelf_code(warehouse.shelfs[-1].id) if warehouse.shelfs else "S000"
                    raise ValueError(f"{code} is not a shelf on this grid. The last id is {known}.")
                shelves.append(shelf)
                origins.append(_origin(shelf, robot))
            groups.append(tuple(shelves))
        requested = [shelf for group in groups for shelf in group]
        codes_by_id = {int(shelf.id): shelf_code(shelf.id) for shelf in requested}
        delivered = set()
        returned = set()
        _restore_queue(warehouse, requested, delivered)
        observations = tuple(warehouse._make_obs(agent) for agent in warehouse.agents)
        layout = {
            "rows": int(warehouse.grid_size[0]),
            "cols": int(warehouse.grid_size[1]),
            "highways": warehouse.highways.astype(bool).tolist(),
            "goals": [(int(x), int(y)) for x, y in warehouse.goals],
        }
        frames = [_snapshot(warehouse, None, codes_by_id)]
        team_reward = 0.0
        steps = 0
        idle = tuple(index for index, group in enumerate(plan) if not group)
        recovery = StuckRecovery()
        for step_index in range(1, MAX_STEPS + 1):
            queued = list(warehouse.request_queue)
            owned = _owned_cells(warehouse, groups, delivered)
            attached = attach_task(warehouse, observations, owned)
            for agent, observation, cells in zip(warehouse.agents, attached, owned):
                observation[REQUESTED_HERE_INDEX] = (agent.x, agent.y) in cells
            actions = recovery.correct(attached, choose(attached), warehouse)
            actions = tuple(
                _assigned_action(agent, observation, action, cells)
                for agent, observation, action, cells in zip(warehouse.agents, attached, actions, owned)
            )
            observations, rewards, terminated, truncated, _info = env.step(actions, owned_shelves=owned)
            for shelf in queued:
                if shelf not in warehouse.request_queue:
                    delivered.add(int(shelf.id))
            returned = _back_in_storage(warehouse, delivered)
            for shelf_id in returned:
                codes_by_id.pop(shelf_id, None)
            _restore_queue(warehouse, requested, delivered)
            if len(warehouse.request_queue) != len(queued):
                observations = tuple(warehouse._make_obs(agent) for agent in warehouse.agents)
            team = float(sum(rewards))
            team_reward += team
            steps = step_index
            frames.append(_snapshot(warehouse, actions, codes_by_id, rewards))
            if len(returned) == len(requested) or terminated or truncated:
                break
        return {
            "layout": layout,
            "frames": frames,
            "delivered": len(returned) == len(requested),
            "delivered_count": len(delivered),
            "delivered_by_robot": tuple(
                sum(int(shelf.id) in delivered for shelf in group) for group in groups
            ),
            "requested_count": len(requested),
            "steps": steps,
            "reward": team_reward,
            "seconds": time.perf_counter() - started,
            "shelves": origins,
            "assignments": plan,
            "idle": idle,
            "shelf": origins[0],
        }
    finally:
        env.close()


def _assigned_action(agent, observation, action, cells):
    """No-op when an empty robot has no shelf left, or toggles while off its shelf."""
    if agent.carrying_shelf is None:
        if not cells or (action == TOGGLE_LOAD and not observation[REQUESTED_HERE_INDEX]):
            return NOOP
    return action


def _origin(shelf, robot):
    target_id = int(shelf.id)
    return {
        "id": target_id,
        "code": shelf_code(target_id),
        "column": int(shelf.x),
        "row": int(shelf.y),
        "robot": int(robot),
    }


def _back_in_storage(warehouse, delivered):
    """Shelves that reached a goal and now stand on a storage cell.

    A goal is a highway, so a shelf still on the goal, or still in a robot's
    hands, is not finished. Storage is any cell that is not a highway.
    """
    if not delivered:
        return set()
    carried = {
        int(agent.carrying_shelf.id)
        for agent in warehouse.agents
        if agent.carrying_shelf is not None
    }
    stored = set()
    for shelf in warehouse.shelfs:
        shelf_id = int(shelf.id)
        if shelf_id not in delivered or shelf_id in carried:
            continue
        if warehouse._is_highway(int(shelf.x), int(shelf.y)):
            continue
        stored.add(shelf_id)
    return stored


def _restore_queue(warehouse, requested, delivered):
    """Put the unfinished assigned shelves back, dropping the env's random replacement."""
    warehouse.request_queue = [shelf for shelf in requested if int(shelf.id) not in delivered]


def _owned_cells(warehouse, groups, delivered):
    """Cells still waiting for each robot, excluding a shelf already being carried."""
    carried = {
        id(agent.carrying_shelf)
        for agent in warehouse.agents
        if agent.carrying_shelf is not None
    }
    owned = []
    for group in groups:
        cells = []
        for shelf in group:
            if int(shelf.id) in delivered or id(shelf) in carried:
                continue
            cells.append((int(shelf.x), int(shelf.y)))
        owned.append(tuple(cells))
    return tuple(owned)


def play_chosen_shelf(choose, shelf_text, seed):
    """Greedy episode whose only request is the shelf named by shelf_text.

    ``choose`` takes the task-augmented observations and returns one action
    per robot. The episode ends when that shelf is delivered or at 500 steps.
    """
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module=r"gymnasium\.utils\.passive_env_checker",
    )
    started = time.perf_counter()
    env = make_warehouse()
    try:
        env.reset(seed=int(seed))
        seed_action_rng(int(seed))
        warehouse = env.unwrapped
        target = find_shelf(warehouse, shelf_text)
        if target is None:
            known = shelf_code(warehouse.shelfs[-1].id) if warehouse.shelfs else "S000"
            raise ValueError(f"{shelf_text} is not a shelf on this grid. The last id is {known}.")
        warehouse.request_queue = [target]
        target_id = int(target.id)
        origin = {
            "id": target_id,
            "code": shelf_code(target_id),
            "column": int(target.x),
            "row": int(target.y),
        }
        # reset() already observed the random queue. Rebuild so the first
        # action sees only the selected shelf.
        observations = tuple(warehouse._make_obs(agent) for agent in warehouse.agents)
        layout = {
            "rows": int(warehouse.grid_size[0]),
            "cols": int(warehouse.grid_size[1]),
            "highways": warehouse.highways.astype(bool).tolist(),
            "goals": [(int(x), int(y)) for x, y in warehouse.goals],
        }
        frames = [_snapshot(warehouse, None, target_id)]
        team_reward = 0.0
        delivered = False
        steps = 0
        for step_index in range(1, MAX_STEPS + 1):
            attached = attach_task(warehouse, observations)
            actions = choose(attached)
            observations, rewards, terminated, truncated, _info = env.step(actions)
            team = float(sum(rewards))
            team_reward += team
            steps = step_index
            # The warehouse pays 1 only when a requested shelf reaches a goal.
            if team > 0.0:
                delivered = True
                warehouse.request_queue.clear()
            frames.append(_snapshot(warehouse, actions, target_id, rewards))
            if delivered or terminated or truncated:
                break
        return {
            "layout": layout,
            "frames": frames,
            "delivered": delivered,
            "steps": steps,
            "reward": team_reward,
            "seconds": time.perf_counter() - started,
            "shelf": origin,
        }
    finally:
        env.close()


def _snapshot(warehouse, actions, target_id, rewards=None):
    """One playback frame: robot poses, shelf highlights, and this step's actions.

    target_id is one shelf id, or a dict of id to code for a multi-shelf plan.
    The opening frame passes no actions and no rewards.
    """
    requested = set(warehouse.request_queue)
    codes = target_id if isinstance(target_id, dict) else {}
    one_id = None if isinstance(target_id, dict) else int(target_id)
    return {
        "agents": [
            {
                "x": int(agent.x),
                "y": int(agent.y),
                "dir": int(agent.dir.value),
                "carrying": agent.carrying_shelf is not None,
            }
            for agent in warehouse.agents
        ],
        "shelves": [
            {
                "x": int(shelf.x),
                "y": int(shelf.y),
                "requested": shelf in requested,
                "highlight": int(shelf.id) in codes or int(shelf.id) == one_id,
                "code": codes.get(int(shelf.id), ""),
            }
            for shelf in warehouse.shelfs
        ],
        "actions": None if actions is None else tuple(int(action) for action in actions),
        "rewards": None if rewards is None else tuple(float(reward) for reward in rewards),
    }
