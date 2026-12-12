"""Training bonus shared by Q-learning, SARSA, REINFORCE, and PPO.

The warehouse pays 1 only when a carried shelf that is in the request
queue sits on a delivery goal. The robot is still carrying it. A goal cell
is a highway, and a shelf cannot be unloaded on a highway, so there is no
separate unload action in the score. The sequence that earns the 1 is:

1. Move to a requested shelf.
2. Toggle load to pick it up.
3. Carry it onto a goal. The warehouse then pays 1 and replaces the request.
4. Carry the delivered shelf to a free storage cell and toggle load to put
   it down. A robot holds one shelf at a time, so it cannot pick up the
   next request before this. Without this step each robot delivers once
   and then carries that shelf for the rest of the episode.

That 1 is the delivery reward. The bonus below is added on top of it during
training and is not part of the logged team return or evaluate().

Suggested schedule, per robot:

- Moves closer to the shelf assigned to this robot: +0.05 per cell of
  shortest-path distance. Moves farther: -0.05 per cell when a shorter
  step was open. A detour around a blocked cell pays 0, and those cells
  are not paid back. The path may go around a rack, so the first step can
  increase Manhattan distance and still be paid.
  A turn that stays at the same distance pays 0. A shelf another robot is
  carrying is not a target.
  The closer empty robot keeps the shelf it is nearest to, and the other
  empty robot is sent to the other request. Walking toward the other
  robot's shelf pays nothing.
- Picks up that requested shelf: +0.20. Dropping it again before a delivery
  pays 0.20 back, so toggling the same shelf up and down does not farm the bonus.
- Moves closer to a delivery goal while carrying the requested shelf: +0.05
  per cell. Moves farther from that goal: -0.05 per cell when a closer cell
  was open. A detour around a blocked cell pays 0.
- Hits an obstacle: -0.05. A forward or a backward that stays in place was
  rejected by a wall, a shelf, or another robot. A load toggle is not charged
  as an obstacle, even when it does nothing. Charging a missed toggle removed
  that action from the neural policies, so they walked past a shelf they were
  standing on. Invalid toggles are removed at action selection instead.
- Successfully delivers the shelf: the warehouse reward of +1.00, paid to
  the robot on the goal. This bonus does not add a second copy of that 1.
- Moves closer to a free storage cell while carrying a shelf nobody is
  asking for: +0.05 per cell. Moves farther from that cell: -0.05 per cell
  when a closer cell was open. A detour around a blocked cell pays 0.
  After a delivery that is the delivered shelf.
- Puts that shelf down on a storage cell: +0.20. Picking up a shelf nobody
  asked for costs 0.20, so lifting a shelf and setting it down again pays
  nothing in total, whether or not it was requested.
- Repeats an ineffective movement: -0.05. The first action that stays on a
  cell keeps the payment above. The next action that also stays, and a step
  back onto the cell just left, pay -0.05 on top of that. This is a spin, a
  blocked forward or backward held down, a useless toggle, or a left-right
  or up-down pace. Six recent cells that visit only two cells pay another
  -0.05, which is the oscillation. A step onto a new cell is not a repeat,
  so a detour around a shelf stays on the detour rule. A pickup, a store,
  and a delivery are not charged this, so those events keep +0.20 or the
  warehouse +1.00 in full.

Closer and farther are the change in shortest-path length on this step.
Walking one cell away and one cell back sums to zero when the robot could
have moved closer, so circling an open path is not worth more than picking
the shelf up. A turn that stays at the same distance is not charged.

A step that increases the distance pays nothing when every closer
neighbouring cell is blocked by the map edge, a standing shelf, or the
other robot. An empty robot may still step from an open cell onto the
shelf assigned to it, so that cell counts as open. The waived cells are
remembered. Coming back over them pays nothing, and the +0.05 starts again
only once the robot is closer than it was before the detour. A detour
therefore pays the same as the net drop in distance, and walking around an
obstacle and back cannot be farmed. Leaving a cell the robot has already
reached still pays -0.05, because no closer cell exists there. A blocked
forward or backward stays at -0.05.

Each robot is trained on its own warehouse reward plus its own bonus.
Evaluation still sums the warehouse rewards and ignores the bonus.
"""

from collections import deque

from environment.config import BACKWARD, FORWARD, GRID_COLS, GRID_ROWS, N_AGENTS
from shared.task_features import assign_requests

# Per cell of shortest-path progress. One forward changes that length by at
# most one cell, so a closer step pays 0.05. A farther step pays -0.05 when a
# shorter step was open, and 0 when that step is a detour around a blocked cell.
APPROACH_PER_CELL = 0.05
CARRY_PER_CELL = 0.05
PICKUP = 0.20
OBSTACLE = -0.05
# The walk back to storage pays like the other two walks, and putting the
# shelf down pays what a pickup pays.
RETURN_PER_CELL = 0.05
PUT_BACK = 0.20
# Second stay on a cell, a step back onto the cell just left, or a six-step
# pace that never leaves two cells. One correction stays free. A spin does not.
REPEAT_INEFFECTIVE = -0.05


class ProgressRecord:
    """Latest distance, per robot, for the shelf, the goal, and the way back to storage.

    Reset at each episode boundary. A robot's approach record also clears
    when the shelf assigned to that robot changes. The bonus itself uses the
    distance change on this step, not a best distance for the episode.

    Each leg also remembers cells of a detour that were not charged. Coming
    back over those cells pays nothing, so the detour cannot be farmed.
    """

    def __init__(self, n_agents=N_AGENTS):
        self.approach = [None] * int(n_agents)
        self.carry = [None] * int(n_agents)
        self.back = [None] * int(n_agents)
        self.approach_debt = [0.0] * int(n_agents)
        self.carry_debt = [0.0] * int(n_agents)
        self.back_debt = [0.0] * int(n_agents)
        self.previous_origin = [None] * int(n_agents)
        self.stayed = [False] * int(n_agents)
        self.trail = [[] for _ in range(int(n_agents))]
        self.assigned = None

    def reset(self):
        """Clear every robot's distances, detour debt, and pace memory."""
        for index in range(len(self.approach)):
            self.forget_approach(index)
            self.forget_carry(index)
            self.forget_back(index)
            self.previous_origin[index] = None
            self.stayed[index] = False
            self.trail[index] = []
        self.assigned = None

    def forget_approach(self, index):
        """Clear this robot's shelf distance and the detour length it was not charged."""
        self.approach[index] = None
        self.approach_debt[index] = 0.0

    def forget_carry(self, index):
        """Clear this robot's goal distance and the detour length it was not charged."""
        self.carry[index] = None
        self.carry_debt[index] = 0.0

    def forget_back(self, index):
        """Clear this robot's storage distance and the detour length it was not charged."""
        self.back[index] = None
        self.back_debt[index] = 0.0


def robot_bonuses(
    before,
    after,
    requested_cells,
    goals,
    warehouse_rewards,
    actions,
    progress,
    free_cells,
    standing_shelves,
):
    """One progress bonus per robot, excluding the warehouse reward.

    before and after are tuples of (x, y, carrying_requested, carrying).
    requested_cells and goals are (x, y) pairs from before the step.
    warehouse_rewards is one warehouse payment per robot. A delivery is 1
    for the robot on the goal and 0 for the other. This function does not
    add that 1 again. actions is one action id per robot, the action that
    produced after.
    free_cells is one tuple of (x, y) pairs per robot: the storage cells
    where that robot could put its shelf down, from before the step.
    standing_shelves are the shelf cells nobody is carrying, from before
    the step. The approach bonus uses the shelf assigned to that robot. A
    shelf another robot is carrying is not a target. On a delivery the
    approach term is skipped, because the queue has already been replaced.
    A rejected move is still charged. A farther step is not charged when
    every closer neighbouring cell is blocked.
    """
    actions = tuple(int(action) for action in actions)
    if len(before) != len(after) or len(before) != len(actions):
        raise ValueError(
            f"expected one snapshot and one action per robot, got {len(before)}, {len(after)}, {len(actions)}"
        )
    if not isinstance(progress, ProgressRecord):
        raise TypeError("robot_bonuses needs the episode ProgressRecord")
    if len(free_cells) != len(before):
        raise ValueError(f"expected one set of free storage cells per robot, got {len(free_cells)}")
    positions = tuple((int(robot[0]), int(robot[1])) for robot in before)
    assigned = assign_requests(
        positions,
        tuple(bool(robot[3]) for robot in before),
        _uncarried_requests(before, requested_cells),
    )
    _reset_changed_targets(progress, assigned)
    shelves = {(int(column), int(row)) for column, row in standing_shelves}
    paid = tuple(float(reward) for reward in warehouse_rewards)
    if len(paid) != len(before):
        raise ValueError(f"expected one warehouse reward per robot, got {len(paid)}")
    delivered = sum(paid) > 0.0
    return tuple(
        _robot_bonus(
            previous,
            current,
            requested_cells,
            goals,
            delivered,
            action,
            progress,
            index,
            free_cells[index],
            assigned[index],
            shelves,
            {cell for other, cell in enumerate(positions) if other != index},
            paid[index] > 0.0,
        )
        for index, (previous, current, action) in enumerate(zip(before, after, actions))
    )


def _uncarried_requests(robots, requested_cells):
    """Requested cells, excluding a shelf that a robot is already carrying.

    The carried shelf sits on that robot's cell. An empty robot standing
    on a requested shelf is not excluded, because it has not picked it up.
    """
    taken = {(int(robot[0]), int(robot[1])) for robot in robots if robot[2]}
    return tuple((int(column), int(row)) for column, row in requested_cells if (int(column), int(row)) not in taken)


def _reset_changed_targets(progress, assigned):
    """Drop a robot's best approach distance when its shelf changes."""
    previous = progress.assigned
    if previous == assigned:
        return
    for index, target in enumerate(assigned):
        old = None if previous is None else previous[index]
        if old != target:
            progress.forget_approach(index)
    progress.assigned = assigned


def _robot_bonus(
    previous,
    current,
    requested_cells,
    goals,
    delivered,
    action,
    progress,
    index,
    free,
    target,
    shelves,
    others,
    own_delivery,
):
    """Shaped bonus for one robot, excluding the warehouse delivery payment.

    A forward or backward that stays in place adds OBSTACLE. Carrying a
    requested shelf pays for progress toward a goal; carrying any other shelf
    pays for the walk back to storage and for putting it down. An empty robot
    is paid for approaching and picking up its assigned shelf. A repeated stay,
    a reversal, or a pace inside two cells then adds REPEAT_INEFFECTIVE, unless
    this step picked up, stored, or delivered.
    """
    px, py, was_carrying_requested, was_carrying = previous
    cx, cy, _now_carrying_requested, now_carrying = current
    bonus = 0.0
    useful = bool(own_delivery)
    if _rejected_move(action, previous, current):
        bonus += OBSTACLE
    origin = (int(px), int(py))
    on_shelf = origin in shelves and not was_carrying
    if was_carrying_requested:
        progress.forget_back(index)
        if goals:
            bonus += CARRY_PER_CELL * _paid_cells(
                progress.carry,
                progress.carry_debt,
                index,
                origin,
                (int(cx), int(cy)),
                goals,
                shelves,
                others,
                None,
            )
        if was_carrying and not now_carrying and not delivered:
            bonus -= PICKUP
            progress.forget_carry(index)
            progress.forget_approach(index)
    elif was_carrying:
        # A shelf nobody is asking for: the delivered one, or one lifted by
        # mistake. It cannot score, and the robot cannot pick up a request
        # while it holds it. The only useful move is to put it back.
        progress.forget_carry(index)
        if free:
            bonus += RETURN_PER_CELL * _paid_cells(
                progress.back,
                progress.back_debt,
                index,
                origin,
                (int(cx), int(cy)),
                free,
                shelves,
                others,
                None,
            )
        if not now_carrying:
            bonus += PUT_BACK
            useful = True
            progress.forget_back(index)
    else:
        # The assigned shelf is enterable from an open cell. Once the robot
        # is standing on a shelf, the next shelf cell is closed.
        allow_pickup = None if target is None or on_shelf else (int(target[0]), int(target[1]))
        if target is not None and not delivered:
            bonus += APPROACH_PER_CELL * _paid_cells(
                progress.approach,
                progress.approach_debt,
                index,
                origin,
                (int(cx), int(cy)),
                ((int(target[0]), int(target[1])),),
                shelves,
                others,
                allow_pickup,
            )
        if requested_cells and not delivered and now_carrying and _now_holds_requested(current):
            bonus += PICKUP
            useful = True
            progress.forget_approach(index)
            progress.carry[index] = _nearest(cx, cy, goals) if goals else None
            progress.carry_debt[index] = 0.0
        if now_carrying and not _now_holds_requested(current):
            # Lifting a shelf nobody asked for costs what putting it back pays.
            bonus -= PUT_BACK
            progress.forget_back(index)
    if delivered:
        progress.forget_approach(index)
    # A pickup, a store, and a delivery keep their full payment. Every other
    # repeated stay or immediate reversal adds the small pace penalty.
    if not useful:
        bonus += _repeat_penalty(progress, index, origin, (int(cx), int(cy)))
    else:
        _remember_step(progress, index, origin, (int(cx), int(cy)))
    return bonus


def _repeat_penalty(progress, index, origin, destination):
    """-0.05 for a repeated stay, a reversal, or a pace inside two cells."""
    repeated = _repeated_step(progress, index, origin, destination)
    boxed = _boxed(progress, index, destination)
    _remember_step(progress, index, origin, destination)
    penalty = 0.0
    if repeated:
        penalty += REPEAT_INEFFECTIVE
    if boxed:
        penalty += REPEAT_INEFFECTIVE
    return penalty


def _remember_step(progress, index, origin, destination):
    """Record this step so the next one can see a stay, a reversal, or a pace."""
    progress.previous_origin[index] = origin
    progress.stayed[index] = origin == destination
    progress.trail[index].append(destination)
    if len(progress.trail[index]) > 6:
        del progress.trail[index][0]


def _boxed(progress, index, destination):
    """True when the last six cells, including this one, visit only two cells.

    A walk down an aisle leaves that box. Turning in place, or stepping
    back and forth, does not. The first five steps of an episode are too
    short to call.
    """
    recent = progress.trail[index] + [destination]
    if len(recent) < 6:
        return False
    return len(set(recent[-6:])) <= 2


def _repeated_step(progress, index, origin, destination):
    """True on the second stay, or when this step returns to the prior cell.

    The first action that stays on a cell is not a repeat. A step onto a
    cell the robot has not just left is not a repeat either.
    """
    stayed = origin == destination
    previous = progress.previous_origin[index]
    if previous is None:
        return False
    if stayed and progress.stayed[index]:
        return True
    return (not stayed) and destination == previous


def _paid_cells(record, debt, index, origin, destination, targets, shelves, others, allow_pickup):
    """Cells of shortest-path progress to pay for.

    The record keeps the distance after the step. debt is the waived length
    for this leg. A farther step is charged only when a shorter neighbour was
    open, or the robot is already on a target. A closer step first repays any
    waived length and pays only for the distance beyond it. One step changes
    the length by at most one cell.
    """
    before_distance = _travel(origin, targets, shelves, others, allow_pickup)
    after_distance = _travel(destination, targets, shelves, others, allow_pickup)
    record[index] = after_distance
    delta = float(before_distance) - float(after_distance)
    delta = max(-1.0, min(1.0, delta))
    if (
        delta < 0.0
        and before_distance > 0.0
        and not _closer_cell_open(origin, targets, shelves, others, allow_pickup)
    ):
        debt[index] += -delta
        return 0.0
    if delta > 0.0:
        repay = min(debt[index], delta)
        debt[index] -= repay
        return delta - repay
    return delta


def _closer_cell_open(origin, targets, shelves, others, allow_pickup):
    """True when a neighbour would shorten the path and can be entered.

    allow_pickup is the assigned shelf. An empty robot that is not already
    standing on a shelf may step onto it. Every other standing shelf, the
    other robot, and a step off the map are closed.
    """
    distance = _travel(origin, targets, shelves, others, allow_pickup)
    column, row = origin
    for step_x, step_y in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        cell = (column + step_x, row + step_y)
        if not _enterable(cell, origin, shelves, others, allow_pickup):
            continue
        if _travel(cell, targets, shelves, others, allow_pickup) < distance:
            return True
    return False


def _travel(origin, targets, shelves, others, allow_pickup):
    """Shortest open path to any target. A sealed cell uses a large stand-in."""
    distance = _path_distance(origin, targets, shelves, others, allow_pickup)
    if distance is None:
        return float(GRID_ROWS * GRID_COLS)
    return float(distance)


def _path_distance(origin, targets, shelves, others, allow_pickup):
    """Length of a shortest open path, or None when every target is sealed off."""
    goals = {(int(x), int(y)) for x, y in targets}
    start = (int(origin[0]), int(origin[1]))
    if not goals:
        return None
    if start in goals:
        return 0
    seen = {start}
    queue = deque([(start, 0)])
    while queue:
        current, distance = queue.popleft()
        for step_x, step_y in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            cell = (current[0] + step_x, current[1] + step_y)
            if cell in seen or not _enterable(cell, current, shelves, others, allow_pickup):
                continue
            seen.add(cell)
            if cell in goals:
                return distance + 1
            queue.append((cell, distance + 1))
    return None


def _enterable(cell, source, shelves, others, allow_pickup):
    """True when a robot at source may step onto cell."""
    column, row = cell
    if not (0 <= column < GRID_COLS and 0 <= row < GRID_ROWS):
        return False
    if cell in others:
        return False
    if cell not in shelves:
        return True
    return cell == allow_pickup and source not in shelves


def _rejected_move(action, previous, current):
    """True when a forward or backward stays in place. A toggle is not an obstacle."""
    if action not in (FORWARD, BACKWARD):
        return False
    return (previous[0], previous[1]) == (current[0], current[1])


def first_open_step(origin, targets, shelves, others, allow_pickup):
    """Unit step along a shortest open path, or (0, 0) when already there.

    The step uses the same cells the progress bonus treats as open: the map,
    standing shelves other than the assigned pickup, and the other robot.
    A sealed target returns (0, 0). One call is one robot on this grid.
    """
    goals = {(int(x), int(y)) for x, y in targets}
    start = (int(origin[0]), int(origin[1]))
    if not goals or start in goals:
        return (0, 0)
    came = {start: None}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for step_x, step_y in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            cell = (current[0] + step_x, current[1] + step_y)
            if cell in came or not _enterable(cell, current, shelves, others, allow_pickup):
                continue
            came[cell] = current
            if cell in goals:
                node = cell
                while came[node] != start:
                    node = came[node]
                return (int(node[0] - start[0]), int(node[1] - start[1]))
            queue.append(cell)
    return (0, 0)


def _now_holds_requested(current):
    return bool(current[2])


def _nearest(column, row, points):
    point = _nearest_point(column, row, points)
    return _manhattan(column, row, point)


def _nearest_point(column, row, points):
    """Closest cell. Ties keep the lower column, then the lower row."""
    return min(
        ((int(x), int(y)) for x, y in points),
        key=lambda point: (abs(float(column) - point[0]) + abs(float(row) - point[1]), point[0], point[1]),
    )


def _manhattan(column, row, point):
    return abs(float(column) - point[0]) + abs(float(row) - point[1])
