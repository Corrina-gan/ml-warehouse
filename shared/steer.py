"""Stop a trained robot waiting on a blocked step or spinning in place.

A forward that can be taken is left alone, including a step along a highway
that is not the shortest line to the shelf. The correction runs only when
the chosen forward is blocked, the robot waits or toggles twice on the same
cell, or it turns twice without moving. A blocked step turns aside, and the next
free step commits to that side so the robot does not turn back into the
same shelf.
"""

from collections import deque

import numpy as np

from environment.config import FORWARD, LEFT, N_AGENTS, NOOP, OBS_SIZE, RIGHT, TOGGLE_LOAD
from shared.action_mask import blocked_forward
from shared.observation import REQUESTED_HERE_INDEX
from shared.task_features import DIAMETER, free_storage_cells

# Direction values match rware: up, down, left, right. Up decreases the row.
_FACING = ((0, -1), (0, 1), (-1, 0), (1, 0))
# Clockwise from up: up, right, down, left.
_CLOCKWISE = (0, 3, 1, 2)
_TURNS = (LEFT, RIGHT)


class ProgressSteer:
    """One episode of corrections. A detour remembers which way it turned."""

    def __init__(self):
        self._detour = [None] * N_AGENTS
        self._last = [None] * N_AGENTS
        self._pos = [None] * N_AGENTS

    def correct(self, observations, actions, hold=()):
        """Return one action per robot. Robots in hold stay on no-op."""
        observations = tuple(observations)
        actions = tuple(int(action) for action in actions)
        if len(observations) != N_AGENTS or len(actions) != N_AGENTS:
            raise ValueError(f"expected {N_AGENTS} observations and actions")
        held = {int(index) for index in hold}
        blocked = blocked_forward(np.stack([np.asarray(obs, dtype=np.float32) for obs in observations]))
        corrected = []
        for index, (observation, action) in enumerate(zip(observations, actions)):
            if index in held:
                self._clear(index)
                corrected.append(NOOP)
                continue
            corrected.append(self._one(index, np.asarray(observation, dtype=np.float32), bool(blocked[index]), action))
        return tuple(corrected)

    def _clear(self, index):
        """Forget this robot's detour when it is held on no-op."""
        self._detour[index] = None
        self._last[index] = None
        self._pos[index] = None

    def _one(self, index, observation, blocked, action):
        """Finish a remembered detour, or replace a stall with a turn or a forward.

        While the detour is active and forward is still blocked, the same turn
        is repeated. Two waits, two toggles, or two turns on one cell, and a
        forward that never left the cell, count as a stall.
        """
        position = (int(observation[0]), int(observation[1]))
        same_cell = self._pos[index] == position
        if self._detour[index] is not None:
            self._pos[index] = position
            if not blocked:
                self._detour[index] = None
                self._last[index] = FORWARD
                return FORWARD
            self._last[index] = self._detour[index]
            return self._detour[index]

        target = _target_offset(observation)
        if target is None:
            self._pos[index] = position
            self._last[index] = action
            return action

        dx, dy = target
        direction = _direction(observation)
        spinning = same_cell and action in _TURNS and self._last[index] in _TURNS
        waiting = same_cell and action == NOOP and self._last[index] == NOOP
        toggling = same_cell and action == TOGGLE_LOAD and self._last[index] == TOGGLE_LOAD
        failed_forward = same_cell and self._last[index] == FORWARD
        if (action == FORWARD and blocked) or waiting or toggling or spinning or failed_forward:
            chosen = self._unstick(index, direction, dx, dy, blocked, failed_forward)
        else:
            chosen = action
        self._pos[index] = position
        self._last[index] = chosen
        return chosen

    def _unstick(self, index, direction, dx, dy, blocked, failed_forward):
        """Turn aside when forward is blocked or failed. Any other stall steps forward."""
        if failed_forward or blocked:
            turn = _detour_turn(direction, dx, dy)
            self._detour[index] = turn
            return turn
        return FORWARD


class RemainingShelfGuide:
    """Keep both robots delivering until the episode runs out of steps.

    An empty robot walks to the shelf assigned to it and picks that shelf up.
    A robot carrying a requested shelf walks onto a goal, which is the
    delivery. It is still holding the shelf, so it then walks to a free
    storage cell and puts the shelf down. The next request is assigned and
    the same cycle starts again. A blocked forward turns aside and stays on
    that side until the next cell is free.
    """

    def __init__(self):
        self._detour = [None] * N_AGENTS
        self._job = [None] * N_AGENTS

    def reset(self):
        """Forget every robot's detour and current job."""
        self._detour = [None] * N_AGENTS
        self._job = [None] * N_AGENTS

    def apply(self, observations, actions, warehouse=None):
        """Replace each action with the next step of that robot's pickup, delivery, or return.

        A vector that does not yet carry the task features is left unchanged.
        Starting a new job forgets the previous detour.
        """
        observations = tuple(observations)
        actions = [int(action) for action in actions]
        if len(observations) != len(actions):
            raise ValueError(f"expected one action per observation, got {len(observations)} and {len(actions)}")
        if not observations or np.asarray(observations[0]).reshape(-1).shape[0] <= OBS_SIZE + 4:
            return tuple(actions)
        stacked = np.stack([np.asarray(obs, dtype=np.float32) for obs in observations])
        blocked = blocked_forward(stacked)
        for index, observation in enumerate(observations):
            obs = np.asarray(observation, dtype=np.float32)
            job = _delivery_job(obs)
            if job is None:
                self._detour[index] = None
                self._job[index] = None
                continue
            if self._job[index] != job:
                self._detour[index] = None
                self._job[index] = job
            actions[index] = self._fetch(index, obs, bool(blocked[index]), job, warehouse)
        return tuple(actions)

    def _fetch(self, index, observation, blocked, job, warehouse):
        """Toggle on arrival, wait on a goal, or take one step toward the job.

        A blocked step toward the target turns aside, and that turn is kept
        until the next cell is open.
        """
        if job == "pickup" and _on_requested_shelf(observation):
            self._detour[index] = None
            return TOGGLE_LOAD
        if job == "return" and _can_drop(warehouse, index):
            self._detour[index] = None
            return TOGGLE_LOAD
        # Standing on the goal already. Stepping off would miss the delivery.
        if job == "deliver" and _goal_offset(observation) is None:
            self._detour[index] = None
            return NOOP
        if self._detour[index] is not None:
            if not blocked:
                self._detour[index] = None
                return FORWARD
            return self._detour[index]
        heading = _walk_step(warehouse, index, _job_targets(warehouse, index, observation, job))
        if heading is None:
            heading = _goal_offset(observation) if job == "deliver" else _shelf_offset(observation)
        if heading is None:
            return NOOP if job == "deliver" else TOGGLE_LOAD
        dx, dy = heading
        direction = _direction(observation)
        if direction != _best_direction(dx, dy):
            return _shorter_turn(direction, _best_direction(dx, dy))
        if blocked:
            turn = _detour_turn(direction, dx, dy)
            self._detour[index] = turn
            return turn
        return FORWARD


def _delivery_job(observation):
    """pickup, deliver, or return. None when this robot has nothing to do."""
    obs = np.asarray(observation, dtype=np.float32).reshape(-1)
    if obs.shape[0] <= OBS_SIZE + 4:
        return None
    if _is_carrying(obs):
        if obs[OBS_SIZE + 4] > 0.5:
            return "deliver"
        return "return"
    if _on_requested_shelf(obs) or _shelf_offset(obs) is not None:
        return "pickup"
    return None


def _can_drop(warehouse, index):
    """True when this robot is already standing on a storage cell."""
    if warehouse is None:
        return False
    agent = warehouse.agents[index]
    return not bool(warehouse._is_highway(int(agent.x), int(agent.y)))


def _job_targets(warehouse, index, observation, job):
    """Cells this robot is trying to reach, as (column, row)."""
    if warehouse is None:
        return ()
    agent = warehouse.agents[index]
    column, row = int(agent.x), int(agent.y)
    if job == "deliver":
        return tuple((int(x), int(y)) for x, y in warehouse.goals)
    if job == "return":
        return free_storage_cells(warehouse, agent)
    offset = _shelf_offset(observation)
    if offset is None:
        return ()
    return ((column + int(round(offset[0])), row + int(round(offset[1]))),)


def _walk_step(warehouse, index, targets):
    """First step along a shortest path to any target. None when already there or blocked off."""
    step, _goal = _route(warehouse, index, targets)
    return step


def _route(warehouse, index, targets):
    """(first step, target cell). The step is None when the robot is already there or boxed in."""
    if warehouse is None or not targets:
        return None, None
    agent = warehouse.agents[index]
    start = (int(agent.x), int(agent.y))
    targets = {(int(x), int(y)) for x, y in targets}
    if start in targets:
        return None, start
    rows, cols = warehouse.grid_size
    others = {(int(other.x), int(other.y)) for other in warehouse.agents if other is not agent}
    carrying = agent.carrying_shelf is not None

    def open_cell(cell, source):
        """False off the map or on the other robot. A standing shelf is closed except one pickup step."""
        x, y = cell
        if not (0 <= y < rows and 0 <= x < cols):
            return False
        if cell in others:
            return False
        standing = int(warehouse.grid[1, y, x]) != 0
        if not standing:
            return True
        # One step from an open cell onto the assigned shelf. Standing on a
        # shelf already, including the search start, does not close the
        # shelf once the path has reached the highway beside it.
        source_shelf = int(warehouse.grid[1, source[1], source[0]]) != 0
        return (not carrying) and (not source_shelf) and cell in targets

    came = {start: None}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for step_x, step_y in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nxt = (current[0] + step_x, current[1] + step_y)
            if nxt in came or not open_cell(nxt, current):
                continue
            came[nxt] = current
            if nxt in targets:
                node = nxt
                while came[node] != start:
                    node = came[node]
                return (float(node[0] - start[0]), float(node[1] - start[1])), nxt
            queue.append(nxt)
    return None, None


def _is_carrying(observation):
    return bool(np.asarray(observation, dtype=np.float32).reshape(-1)[2] > 0.5)


def _on_requested_shelf(observation):
    obs = np.asarray(observation, dtype=np.float32).reshape(-1)
    if _is_carrying(obs) or obs.shape[0] <= REQUESTED_HERE_INDEX:
        return False
    return bool(obs[REQUESTED_HERE_INDEX] > 0.5)


def _shelf_offset(observation):
    """Offset to the assigned shelf. None when this robot is not walking to one."""
    obs = np.asarray(observation, dtype=np.float32).reshape(-1)
    if obs.shape[0] <= OBS_SIZE + 1:
        return None
    dx = float(obs[OBS_SIZE]) * DIAMETER
    dy = float(obs[OBS_SIZE + 1]) * DIAMETER
    if abs(dx) + abs(dy) < 0.5:
        return None
    return dx, dy


def _goal_offset(observation):
    """Offset to the nearest goal while this robot carries a requested shelf."""
    obs = np.asarray(observation, dtype=np.float32).reshape(-1)
    if obs.shape[0] <= OBS_SIZE + 3:
        return None
    dx = float(obs[OBS_SIZE + 2]) * DIAMETER
    dy = float(obs[OBS_SIZE + 3]) * DIAMETER
    if abs(dx) + abs(dy) < 0.5:
        return None
    return dx, dy


def _target_offset(observation):
    """Cell offset to the shelf, or to the goal once that shelf is carried."""
    if observation.shape[0] < OBS_SIZE + 4:
        return None
    shelf = observation[OBS_SIZE : OBS_SIZE + 2] * DIAMETER
    goal = observation[OBS_SIZE + 2 : OBS_SIZE + 4] * DIAMETER
    if abs(float(shelf[0])) + abs(float(shelf[1])) >= 0.5:
        return float(shelf[0]), float(shelf[1])
    if abs(float(goal[0])) + abs(float(goal[1])) >= 0.5:
        return float(goal[0]), float(goal[1])
    return None


def _direction(observation):
    bits = observation[3:7] > 0.5
    if int(bits.sum()) != 1:
        raise ValueError("observation direction is not a one-hot")
    return int(np.argmax(bits))


def _best_direction(dx, dy):
    best_score = None
    best = _CLOCKWISE[0]
    for direction in _CLOCKWISE:
        step_x, step_y = _FACING[direction]
        # Alignment of this facing with the offset. The largest score is the closest turn.
        score = step_x * dx + step_y * dy
        if best_score is None or score > best_score:
            best_score = score
            best = direction
    return best


def _facing_after(direction, turn):
    """Facing after one left or right. A forward leaves the facing unchanged."""
    start = _CLOCKWISE.index(direction)
    if turn == RIGHT:
        return _CLOCKWISE[(start + 1) % 4]
    if turn == LEFT:
        return _CLOCKWISE[(start - 1) % 4]
    return direction


def _shorter_turn(current, desired):
    """The single left or right that reduces the turn. A half turn goes right."""
    start = _CLOCKWISE.index(current)
    goal = _CLOCKWISE.index(desired)
    clockwise = (goal - start) % 4
    if clockwise == 0:
        return FORWARD
    if clockwise <= 2:
        return RIGHT
    return LEFT


def _detour_turn(direction, dx, dy):
    """Turn toward the smaller axis. A straight blocked line turns right."""
    if abs(dy) >= abs(dx):
        side_dx, side_dy = dx, 0.0
    else:
        side_dx, side_dy = 0.0, dy
    if abs(side_dx) + abs(side_dy) >= 0.5:
        side = _best_direction(side_dx, side_dy)
        if side != direction:
            return _shorter_turn(direction, side)
    return RIGHT


class StuckRecovery:
    """Finish the current shelf once the saved action stops making progress.

    The policy action is kept while the robot is getting closer. A toggle off
    the shelf, a wait, a spin, a step back onto the cell just left, or a few
    steps that do not get closer are replaced by the shortest path until that
    pickup, delivery, or put-down is done. The next shelf starts on the policy
    again. With nothing left to do, a spin or a step back becomes a wait.
    """

    def __init__(self):
        self._guiding = []
        self._job = []
        self._pos = []
        self._last = []
        self._trail = []
        self._dist = []
        self._flat = []
        self._pin = []
        self._aside = []

    def _fit(self, count):
        """Grow the per-robot memory. Tiny has two robots. A larger layout has more."""
        extra = int(count) - len(self._guiding)
        if extra <= 0:
            return
        self._guiding.extend([False] * extra)
        self._job.extend([None] * extra)
        self._pos.extend([None] * extra)
        self._last.extend([None] * extra)
        self._trail.extend([] for _ in range(extra))
        self._dist.extend([None] * extra)
        self._flat.extend([0] * extra)
        self._pin.extend([None] * extra)
        self._aside.extend([None] * extra)

    def correct(self, observations, actions, warehouse):
        """One action per robot: the policy, a path step after a stall, or a wait when idle."""
        actions = [int(action) for action in actions]
        if not observations:
            return tuple(actions)
        self._fit(len(observations))
        rows, cols = warehouse.grid_size
        stacked = np.stack([np.asarray(obs, dtype=np.float32) for obs in observations])
        blocked = blocked_forward(stacked, rows=int(rows), cols=int(cols))
        for index, observation in enumerate(observations):
            obs = np.asarray(observation, dtype=np.float32)
            job = _delivery_job(obs)
            if self._guiding[index] and job != self._job[index]:
                self._release(index)
            if job is None:
                self._release(index)
                if self._looping(index, obs, actions[index], warehouse):
                    actions[index] = NOOP
            elif self._guiding[index]:
                # Standing beside the other robot and not getting closer. One
                # wait lets that robot leave the cell that is in the way.
                if index > 0 and self._flat[index] >= 3 and self._beside_other(index, warehouse):
                    actions[index] = NOOP
                    self._flat[index] = 0
                else:
                    actions[index] = self._step_toward(index, obs, job, warehouse, bool(blocked[index]))
            elif self._stuck(index, obs, actions[index], job, warehouse):
                # Stay on the path until this shelf is finished. Handing the
                # next step back to the policy is what resumed the up-and-down loop.
                self._guiding[index] = True
                self._job[index] = job
                actions[index] = self._step_toward(index, obs, job, warehouse, bool(blocked[index]))
            self._remember(index, obs, actions[index], warehouse)
        return tuple(actions)

    def _release(self, index):
        """Drop path guidance and the pace memory for this robot."""
        self._guiding[index] = False
        self._job[index] = None
        self._flat[index] = 0
        self._trail[index] = []
        self._last[index] = None
        self._pin[index] = None
        self._aside[index] = None

    def _looping(self, index, obs, action, warehouse):
        """A second turn on this cell, or a forward back to the cell just left."""
        pos = (int(warehouse.agents[index].x), int(warehouse.agents[index].y))
        spinning = pos == self._pos[index] and action in _TURNS and self._last[index] in _TURNS
        return spinning or self._reversal(index, action, warehouse)

    def _reversal(self, index, action, warehouse):
        """True when forward would step back onto the cell this robot just left."""
        if action != FORWARD or not self._trail[index]:
            return False
        agent = warehouse.agents[index]
        here = (int(agent.x), int(agent.y))
        came_from = self._trail[index][-1]
        if came_from == here:
            return False
        step_x, step_y = _FACING[int(agent.dir.value)]
        return (here[0] + step_x, here[1] + step_y) == came_from

    def _stuck(self, index, obs, action, job, warehouse):
        """True on a useless action, a loop, a blocked forward, a pace, or six steps with no progress."""
        if self._useless(index, obs, action, job, warehouse):
            return True
        if self._looping(index, obs, action, warehouse):
            return True
        pos = (int(warehouse.agents[index].x), int(warehouse.agents[index].y))
        # A second forward that does not leave the cell is a wall or another robot.
        if pos == self._pos[index] and action == FORWARD and self._last[index] == FORWARD:
            return True
        if self._bouncing(index) or self._pacing(index):
            return True
        return self._flat[index] >= 6

    def _beside_other(self, index, warehouse):
        me = warehouse.agents[index]
        for other in warehouse.agents:
            if other is me:
                continue
            if abs(int(me.x) - int(other.x)) + abs(int(me.y) - int(other.y)) <= 1:
                return True
        return False

    def _pacing(self, index):
        """Up and down, or left and right, with turns in between.

        Six steps that visit only two cells never reach the shelf. A straight
        walk leaves that box on the first few steps.
        """
        recent = self._trail[index]
        if len(recent) < 6:
            return False
        columns = [cell[0] for cell in recent]
        rows = [cell[1] for cell in recent]
        return max(columns) - min(columns) <= 1 and max(rows) - min(rows) <= 1

    def _bouncing(self, index):
        """True when the last four cells alternate between two positions."""
        recent = self._trail[index][-4:]
        return (
            len(recent) == 4
            and recent[0] == recent[2]
            and recent[1] == recent[3]
            and recent[0] != recent[1]
        )

    def _step_toward(self, index, observation, job, warehouse, blocked):
        """One step of the shortest path. A blocked forward turns aside once, then steps."""
        if job == "pickup" and _on_requested_shelf(observation):
            self._aside[index] = None
            return TOGGLE_LOAD
        if job == "return" and _can_drop(warehouse, index):
            self._aside[index] = None
            return TOGGLE_LOAD
        if job == "deliver" and _goal_offset(observation) is None:
            self._aside[index] = None
            return NOOP
        direction = _direction(observation)
        # The cell ahead was closed, so the last step turned. Finish that turn
        # and take the open step. Turning back toward the same shelf is the spin.
        if self._aside[index] is not None:
            if direction != self._aside[index]:
                return _shorter_turn(direction, self._aside[index])
            self._aside[index] = None
            if not blocked:
                return FORWARD
        heading = self._heading(index, observation, job, warehouse)
        if heading is None:
            heading = _goal_offset(observation) if job == "deliver" else _shelf_offset(observation)
        if heading is None:
            return NOOP if job == "deliver" else TOGGLE_LOAD
        desired = _best_direction(heading[0], heading[1])
        if direction != desired:
            return _shorter_turn(direction, desired)
        if blocked:
            turn = _detour_turn(direction, heading[0], heading[1])
            self._aside[index] = _facing_after(direction, turn)
            return turn
        return FORWARD

    def _heading(self, index, observation, job, warehouse):
        """One step toward a target that stays put until the robot arrives.

        Picking the nearest free cell again every step makes two robots swap
        the up and down step between them. The first reachable cell is kept.
        """
        targets = _job_targets(warehouse, index, observation, job)
        pinned = self._pin[index]
        if pinned is not None and pinned in {(int(x), int(y)) for x, y in targets}:
            step, _goal = _route(warehouse, index, (pinned,))
            if step is not None:
                return step
        step, goal = _route(warehouse, index, targets)
        self._pin[index] = goal if step is not None else None
        return step

    def _useless(self, index, obs, action, job, warehouse):
        """A wait that is not already on the goal, or a toggle that cannot pick up or put down."""
        if action == NOOP:
            return not (job == "deliver" and _goal_offset(obs) is None)
        if action != TOGGLE_LOAD:
            return False
        if job == "pickup":
            return not _on_requested_shelf(obs)
        if job == "return":
            return not _can_drop(warehouse, index)
        return True

    def _remember(self, index, obs, action, warehouse):
        """Record the cell, action, and target distance so the next call can see a stall.

        flat grows while the distance does not fall. The trail keeps six cells.
        """
        agent = warehouse.agents[index]
        pos = (int(agent.x), int(agent.y))
        offset = _target_offset(obs)
        dist = None if offset is None else abs(offset[0]) + abs(offset[1])
        # Distance is in cells. A closer step drops it by about one, so 0.5 ignores float noise.
        if self._dist[index] is not None and dist is not None and dist < self._dist[index] - 0.5:
            self._flat[index] = 0
        elif self._dist[index] is not None:
            self._flat[index] += 1
        self._dist[index] = dist
        self._pos[index] = pos
        self._last[index] = int(action)
        self._trail[index].append(pos)
        if len(self._trail[index]) > 6:
            del self._trail[index][0]
