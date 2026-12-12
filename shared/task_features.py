"""Directions the warehouse observation does not contain.

A robot sees its own column, row, facing, and a 3x3 window. A requested
shelf outside that window is invisible, and the delivery goals are not in
the observation at all. The policy cannot learn "walk to that shelf, then
to a goal" from the raw vector.

These seven numbers are attached before an action is chosen, and the same
numbers are stored with the transition the update trains on. They are read
from the live warehouse. The environment observation stays 71 values.

While the robot is empty, the first two numbers are the offset to the
shelf assigned to that robot and the goal offset is 0. A shelf another
robot is already carrying is not available. The empty robot closest to
its nearest free shelf keeps that shelf, and each other empty robot is
sent to a different remaining shelf. After the assigned pickup, the
shelf offset is 0 and the next two numbers point at the nearest delivery
goal. The last number is 1 only while the carried shelf is still requested.
The goal direction is withheld until the pickup, so the features do not
skip that step.

The last two numbers are the first step of a shortest open path to that
same target. They go around standing shelves and the other robot, so the
policy can turn or step backward instead of walking into the rack. They
are zero when the robot is already on the target or no path is open.

A robot holds one shelf at a time. After a delivery it still carries the
delivered shelf, which nobody is asking for any more, and it cannot pick up
the next request until that shelf is back in storage. While a robot carries
such a shelf, the first two numbers are the offset to the nearest free
storage cell, where a load toggle puts the shelf down. Pointing it at a
requested shelf it cannot lift would lead nowhere.
"""

import numpy as np

from environment.config import OBS_SIZE

# Longest manhattan distance on this grid is 10 + 9.
DIAMETER = 19.0
# Shelf offset, goal offset, carrying-requested flag, then the open path step.
TASK_EXTRA = 7
TASK_OBS_SIZE = OBS_SIZE + TASK_EXTRA
PATH_DX_INDEX = OBS_SIZE + 5
PATH_DY_INDEX = OBS_SIZE + 6


def attach_task(warehouse, observations, owned_shelves=None):
    """Raw or already attached observations -> one vector per robot.

    Recomputes the five numbers from the warehouse, so calling this twice
    does not append them twice. owned_shelves, when passed, is one tuple of
    (column, row) cells per robot. That robot is sent only to those cells.
    Training leaves it empty and uses the shared assignment.
    """
    raw = []
    for observation in observations:
        vector = np.asarray(observation, dtype=np.float32).reshape(-1)
        if vector.shape != (OBS_SIZE,) and vector.shape != (TASK_OBS_SIZE,):
            raise ValueError(
                f"expected an observation of length {OBS_SIZE} or {TASK_OBS_SIZE}, got {vector.shape[0]}"
            )
        raw.append(vector[:OBS_SIZE].copy())
    # One vector per robot on this warehouse. The tiny training run has two.
    # A transfer or retrain on another registered layout has as many as that
    # layout spawned, and the five numbers are still computed per robot.
    if len(raw) != len(warehouse.agents):
        raise ValueError(
            f"expected {len(warehouse.agents)} observations, got {len(raw)}"
        )
    extra = _features(warehouse, owned_shelves)
    return tuple(np.concatenate([observation, feature]) for observation, feature in zip(raw, extra))


def assign_requests(positions, carrying, shelves):
    """Give each empty robot a different shelf nobody is already carrying.

    positions is one (column, row) per robot. carrying is true when that
    robot holds any shelf. shelves are the requested cells still standing
    in storage. The empty robot with the shortest distance to its nearest
    shelf keeps that shelf. Each later robot takes its nearest shelf from
    what is left. An equal robot distance keeps the lower robot index, and
    an equal shelf distance keeps the lower column, then the lower row.
    A robot that is carrying, or that has no shelf left, gets None.
    """
    positions = tuple((int(column), int(row)) for column, row in positions)
    carrying = tuple(bool(held) for held in carrying)
    if len(positions) != len(carrying):
        raise ValueError("positions and carrying must name the same robots")
    remaining = [(int(column), int(row)) for column, row in shelves]
    assigned = [None] * len(positions)
    pending = [index for index, held in enumerate(carrying) if not held]
    while pending and remaining:
        robot = min(
            pending,
            key=lambda index: (_nearest_shelf(positions[index], remaining)[0], index),
        )
        _distance, shelf = _nearest_shelf(positions[robot], remaining)
        assigned[robot] = shelf
        remaining.remove(shelf)
        pending.remove(robot)
    return tuple(assigned)


def _features(warehouse, owned_shelves=None):
    """Seven task numbers per robot for the current carrying state.

    Carrying a requested shelf points at the nearest goal. An empty robot
    points at its assigned shelf, or at owned_shelves when that list is passed.
    Carrying any other shelf points at a free storage cell. The last two
    numbers are the first open step toward that same target.
    """
    from shared.learning_reward import first_open_step

    queue = list(warehouse.request_queue)
    queue_ids = {id(shelf) for shelf in queue}
    carried_ids = {
        id(agent.carrying_shelf)
        for agent in warehouse.agents
        if agent.carrying_shelf is not None
    }
    available = tuple(
        (int(shelf.x), int(shelf.y))
        for shelf in queue
        if id(shelf) not in carried_ids
    )
    positions = tuple((int(agent.x), int(agent.y)) for agent in warehouse.agents)
    carrying = tuple(agent.carrying_shelf is not None for agent in warehouse.agents)
    if owned_shelves is None:
        assigned = assign_requests(positions, carrying, available)
    else:
        assigned = _owned_targets(warehouse, owned_shelves)
    goals = tuple((int(x), int(y)) for x, y in warehouse.goals)
    standing = set(available)
    # A delivered shelf is no longer in the queue, but it still stands until
    # it is put down. The path has to walk around those cells too.
    for shelf in warehouse.shelfs:
        if id(shelf) not in carried_ids:
            standing.add((int(shelf.x), int(shelf.y)))
    features = []
    for index, agent in enumerate(warehouse.agents):
        carried = agent.carrying_shelf
        carrying_requested = carried is not None and id(carried) in queue_ids
        others = {cell for other, cell in enumerate(positions) if other != index}
        origin = (int(agent.x), int(agent.y))
        on_shelf = origin in standing and carried is None
        if carrying_requested and goals:
            dx, dy = _offset(agent.x, agent.y, goals)
            step = first_open_step(origin, goals, standing, others, None)
            features.append(_task_vector(0.0, 0.0, dx / DIAMETER, dy / DIAMETER, 1.0, step))
        elif carried is None:
            target = assigned[index]
            if target is None:
                features.append(np.zeros(TASK_EXTRA, dtype=np.float32))
            else:
                dx, dy = _offset(agent.x, agent.y, (target,))
                allow = None if on_shelf else target
                step = first_open_step(origin, (target,), standing, others, allow)
                features.append(_task_vector(dx / DIAMETER, dy / DIAMETER, 0.0, 0.0, 0.0, step))
        else:
            # A loaded robot first has to put its shelf back in storage.
            targets = free_storage_cells(warehouse, agent)
            if targets:
                dx, dy = _offset(agent.x, agent.y, targets)
                step = first_open_step(origin, targets, standing, others, None)
                features.append(_task_vector(dx / DIAMETER, dy / DIAMETER, 0.0, 0.0, 0.0, step))
            else:
                features.append(np.zeros(TASK_EXTRA, dtype=np.float32))
    return features


def _task_vector(shelf_dx, shelf_dy, goal_dx, goal_dy, requested, step):
    """Five task numbers, then the open path step in the same diameter units."""
    step_x, step_y = step
    return np.asarray(
        (
            shelf_dx,
            shelf_dy,
            goal_dx,
            goal_dy,
            requested,
            float(step_x) / DIAMETER,
            float(step_y) / DIAMETER,
        ),
        dtype=np.float32,
    )


def _owned_targets(warehouse, owned_shelves):
    """Nearest cell in each robot's own list. An empty list leaves it with no shelf."""
    if len(owned_shelves) != len(warehouse.agents):
        raise ValueError(
            f"expected one shelf list per robot, got {len(owned_shelves)} for {len(warehouse.agents)} robots"
        )
    targets = []
    for agent, points in zip(warehouse.agents, owned_shelves):
        points = tuple((int(column), int(row)) for column, row in points)
        if agent.carrying_shelf is not None or not points:
            targets.append(None)
            continue
        _distance, target = _nearest_shelf((int(agent.x), int(agent.y)), points)
        targets.append(target)
    return tuple(targets)


def free_storage_cells(warehouse, agent):
    """Storage cells where this robot could put its shelf down, as (column, row).

    A storage cell is any cell that is not a highway. It is free when no
    shelf stands on it. The shelf the robot is carrying does not count, so
    the cell under a robot that has just lifted a shelf is free.
    """
    carried = agent.carrying_shelf
    taken = {(int(shelf.x), int(shelf.y)) for shelf in warehouse.shelfs if shelf is not carried}
    storage = np.argwhere(~np.asarray(warehouse.highways, dtype=bool))
    return tuple((int(x), int(y)) for y, x in storage if (int(x), int(y)) not in taken)


def _offset(column, row, points):
    _distance, target = _nearest_shelf((column, row), points)
    return float(target[0] - column), float(target[1] - row)


def _nearest_shelf(position, points):
    """Distance and cell of the closest shelf. Ties keep the lower column, then row."""
    column, row = position
    return min(
        (abs(column - point[0]) + abs(row - point[1]), (int(point[0]), int(point[1])))
        for point in points
    )
