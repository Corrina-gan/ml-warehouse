"""Moves the warehouse will reject.

A forward or a backward into the map edge stays in place. A move into a
standing shelf is cancelled, whether or not this robot is carrying one. The
one exception is an empty robot stepping from an open cell onto the shelf
assigned to it: that is the pickup cell, and the next shelf cell after it
is still closed. A move into the cell the other robot currently occupies
is also cancelled unless that robot leaves on the same step. The mask
removes those moves, and a toggle that cannot pick up or put down, from
the categorical distribution. It does not point the robot at a shelf or a
goal. The path step in the observation is what points around obstacles.
"""

import numpy as np
import torch

from environment.config import (
    BACKWARD,
    FORWARD,
    GRID_COLS,
    GRID_ROWS,
    N_ACTIONS,
    NOOP,
    OBS_SIZE,
    TOGGLE_LOAD,
)
from shared.observation import REQUESTED_HERE_INDEX
from shared.task_features import DIAMETER, _owned_targets, assign_requests

# Same 3x3 layout as the SARSA state key. Ahead of up, down, left, right.
_AHEAD_CELL = (1, 7, 3, 5)
# The cell behind those same four facings.
_BEHIND_CELL = (7, 1, 5, 3)
_CELL_WIDTH = 7
_SENSOR_START = 8
_HAS_AGENT = 0
_HAS_SHELF = 5
_CENTER_CELL = 4
# Direction order matches rware: up, down, left, right. Up decreases the row.
_FACING_STEP = ((0, -1), (0, 1), (-1, 0), (1, 0))
_SHELF_LAYER = 1


def blocked_forward(observations, rows=GRID_ROWS, cols=GRID_COLS):
    """Boolean mask, True where forward cannot leave the cell."""
    return _blocked_translation(observations, rows, cols, reverse=False)


def blocked_backward(observations, rows=GRID_ROWS, cols=GRID_COLS):
    """Boolean mask, True where backward cannot leave the cell.

    Backward follows the same walls, shelves, and other robots as forward.
    The step is the opposite of the facing direction. Facing does not change.
    """
    return _blocked_translation(observations, rows, cols, reverse=True)


def _blocked_translation(observations, rows, cols, reverse):
    """Boolean mask for one translation. reverse=True is backward.

    observations are the unscaled network inputs, shape (..., input dim).
    Column and row are still in grid units. rows and cols default to the
    tiny warehouse. A test on another layout passes that layout's grid,
    because the tiny boundary would close a move that is still on the map.
    """
    obs = np.asarray(observations, dtype=np.float32)
    if obs.shape[-1] < _SENSOR_START + 9 * _CELL_WIDTH:
        raise ValueError(f"observation is too short to read the sensor, got {obs.shape[-1]}")
    flat = obs.reshape(-1, obs.shape[-1])
    column = np.rint(flat[:, 0]).astype(np.int32)
    row = np.rint(flat[:, 1]).astype(np.int32)
    direction = np.argmax(flat[:, 3:7], axis=-1)
    if reverse:
        wall = (
            ((direction == 0) & (row >= rows - 1))
            | ((direction == 1) & (row <= 0))
            | ((direction == 2) & (column >= cols - 1))
            | ((direction == 3) & (column <= 0))
        )
        sensor = np.asarray(_BEHIND_CELL, dtype=np.int32)[direction]
    else:
        wall = (
            ((direction == 0) & (row <= 0))
            | ((direction == 1) & (row >= rows - 1))
            | ((direction == 2) & (column <= 0))
            | ((direction == 3) & (column >= cols - 1))
        )
        sensor = np.asarray(_AHEAD_CELL, dtype=np.int32)[direction]
    cell = _SENSOR_START + sensor * _CELL_WIDTH
    index = np.arange(flat.shape[0])
    shelf_there = flat[index, cell + _HAS_SHELF] > 0.5
    agent_there = flat[index, cell + _HAS_AGENT] > 0.5
    carrying = flat[:, 2] > 0.5
    center = _SENSOR_START + _CENTER_CELL * _CELL_WIDTH
    on_shelf = flat[:, center + _HAS_SHELF] > 0.5
    # Crossing a shelf, or walking into any shelf except the assigned pickup, is closed.
    shelf_closed = shelf_there & ~_assigned_step(flat, direction, carrying, on_shelf, reverse)
    blocked = wall | shelf_closed | agent_there
    return blocked.reshape(obs.shape[:-1])


def _assigned_step(flat, direction, carrying, on_shelf, reverse):
    """True when this step goes off an open cell onto this robot's own shelf."""
    if flat.shape[1] < OBS_SIZE + 2:
        return np.zeros(flat.shape[0], dtype=bool)
    dx = flat[:, OBS_SIZE] * DIAMETER
    dy = flat[:, OBS_SIZE + 1] * DIAMETER
    facing = np.asarray(_FACING_STEP, dtype=np.float32)[direction]
    if reverse:
        facing = -facing
    one_step = (np.abs(dx - facing[:, 0]) < 0.5) & (np.abs(dy - facing[:, 1]) < 0.5)
    return (~carrying) & (~on_shelf) & one_step


def legal_action_ids(observation, rows=GRID_ROWS, cols=GRID_COLS, mask_toggle=True):
    """Action ids this robot can take. No-op and both turns are always open.

    Forward and backward close on a wall, another robot, or a shelf that is
    not the assigned pickup. Toggle closes unless it can pick up the requested
    shelf or put a carried shelf down. mask_toggle is false on a layout whose
    highways are not the tiny warehouse, because that test would close a
    legal drop.
    """
    obs = np.asarray(observation, dtype=np.float32).reshape(1, -1)
    closed = set()
    if bool(blocked_forward(obs, rows=rows, cols=cols)[0]):
        closed.add(FORWARD)
    if bool(blocked_backward(obs, rows=rows, cols=cols)[0]):
        closed.add(BACKWARD)
    if mask_toggle and bool(useless_toggle(obs)[0]):
        closed.add(TOGGLE_LOAD)
    legal = tuple(action for action in range(N_ACTIONS) if action not in closed)
    if not legal:
        return (NOOP,)
    return legal


def empty_shelf_forwards(warehouse, owned_shelves=None):
    """One flag per robot. True when forward would enter or cross a shelf."""
    return _empty_shelf_steps(warehouse, reverse=False, owned_shelves=owned_shelves)


def empty_shelf_backwards(warehouse, owned_shelves=None):
    """One flag per robot. True when backward would enter or cross a shelf."""
    return _empty_shelf_steps(warehouse, reverse=True, owned_shelves=owned_shelves)


def _empty_shelf_steps(warehouse, reverse, owned_shelves=None):
    """One flag per robot for a forward or a backward shelf collision.

    An empty robot may step from an open cell onto the shelf assigned to it.
    Every other standing shelf is closed, including the next cell once the
    robot is already standing on a shelf. A robot that is carrying is left
    to the warehouse rule, so this returns False for it.
    """
    queue = list(warehouse.request_queue)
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
    flags = []
    rows, cols = warehouse.grid_size
    for index, agent in enumerate(warehouse.agents):
        if agent.carrying_shelf is not None:
            flags.append(False)
            continue
        column, row = _cell_step(
            int(agent.x), int(agent.y), int(agent.dir.value), cols, rows, reverse
        )
        if (column, row) == (int(agent.x), int(agent.y)):
            flags.append(False)
            continue
        standing = int(warehouse.grid[_SHELF_LAYER, row, column]) != 0
        if not standing:
            flags.append(False)
            continue
        on_shelf = int(warehouse.grid[_SHELF_LAYER, int(agent.y), int(agent.x)]) != 0
        flags.append(on_shelf or assigned[index] != (column, row))
    return tuple(flags)


def _cell_step(column, row, direction, cols, rows, reverse):
    step_x, step_y = _FACING_STEP[int(direction)]
    if reverse:
        step_x, step_y = -step_x, -step_y
    next_x = min(max(column + step_x, 0), cols - 1)
    next_y = min(max(row + step_y, 0), rows - 1)
    return next_x, next_y


def useless_toggle(observations):
    """True where toggle cannot pick up or put down.

    An empty robot may toggle only on the requested shelf it is standing on.
    A carrying robot may toggle only on a storage cell. A toggle on the
    highway, or on a shelf nobody assigned, does nothing useful, and the
    greedy policy was repeating that toggle beside the next shelf.
    """
    obs = np.asarray(observations, dtype=np.float32)
    if obs.shape[-1] <= REQUESTED_HERE_INDEX:
        raise ValueError(f"observation is too short to read the requested-shelf bit, got {obs.shape[-1]}")
    flat = obs.reshape(-1, obs.shape[-1])
    column = np.rint(flat[:, 0]).astype(np.int32)
    row = np.rint(flat[:, 1]).astype(np.int32)
    carrying = flat[:, 2] > 0.5
    on_requested = flat[:, REQUESTED_HERE_INDEX] > 0.5
    useful = (~carrying & on_requested) | (carrying & _storage_cell(column, row))
    return np.logical_not(useful).reshape(obs.shape[:-1])


def _storage_cell(column, row):
    """True on cells where a carried shelf can be put down.

    Matches the rware-tiny highway rule: column height 8, one shelf row,
    three shelf columns. A highway cell cannot hold a dropped shelf.
    """
    column_height = 8
    inside = (column >= 0) & (column < GRID_COLS) & (row >= 0) & (row < GRID_ROWS)
    vertical = (column % 3) == 0
    horizontal = (row % (column_height + 1)) == 0
    delivery_row = row == (GRID_ROWS - 1)
    queue = (row > GRID_ROWS - (column_height + 3)) & (
        (column == GRID_COLS // 2 - 1) | (column == GRID_COLS // 2)
    )
    return inside & ~(vertical | horizontal | delivery_row | queue)


def mask_toggle_logits(logits, blocked):
    """Set the load logit to the dtype minimum wherever toggle cannot succeed."""
    return _mask_action_logits(logits, blocked, TOGGLE_LOAD)


def mask_backward_logits(logits, blocked):
    """Set the backward logit to the dtype minimum wherever blocked is true."""
    return _mask_action_logits(logits, blocked, BACKWARD)


def mask_forward_logits(logits, blocked):
    """Set the forward logit to the dtype minimum wherever blocked is true.

    logits: (batch, n_actions) torch tensor. blocked: (batch,) bool tensor
    on the same device. A false mask returns the same tensor.
    """
    return _mask_action_logits(logits, blocked, FORWARD)


def _mask_action_logits(logits, blocked, action):
    """Set one action's logit to the dtype minimum wherever blocked is true."""
    if blocked.ndim != 1 or blocked.shape[0] != logits.shape[0]:
        raise ValueError(f"blocked shape {tuple(blocked.shape)} does not match logits {tuple(logits.shape)}")
    if int(action) < 0 or int(action) >= logits.shape[-1]:
        raise ValueError(f"action {action} is outside the logit width {logits.shape[-1]}")
    if not bool(blocked.any()):
        return logits
    masked = logits.clone()
    masked[blocked, int(action)] = torch.finfo(logits.dtype).min
    return masked
