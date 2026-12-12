"""Tabular SARSA on the shared warehouse.

SARSA is on-policy temporal-difference control. After a step leaves
(s, a) and arrives at s' with reward r, the behaviour policy picks one
next action a' with epsilon-greedy. The backup is

    Q(s, a) <- Q(s, a) + alpha * (r + gamma * Q(s', a') - Q(s, a))

a' is then the action executed on the next step. The action inside the
backup and the action that is carried forward are the same draw.

A true terminal step has no next action. Its target is the reward alone:

    Q(s, a) <- Q(s, a) + alpha * (r - Q(s, a))

This warehouse never produces that case. The only ending is the 500-step
limit, and is_true_terminal stays false there, so the last step still
bootstraps from the action epsilon-greedy would take. That action is not
executed, because the episode is over.

Both robots write the shared table. Each backup uses that robot's own
learning reward: its warehouse reward plus its own stage bonus. A delivery
pays 1 to the robot on the goal and 0 to the other. The logged team reward
is the sum of those warehouse rewards, and the update does not train on
that sum.
"""

from pathlib import Path

import numpy as np

from algorithms.SARSA.config import SARSASettings, scheduled_epsilon
from algorithms.SARSA.state import STATE_FIELDS, state_key
from environment.config import (
    BACKWARD,
    FORWARD,
    GRID_COLS,
    GRID_ROWS,
    LEARNING_SIGNAL,
    LEFT,
    N_ACTIONS,
    N_AGENTS,
    NOOP,
    OBS_SIZE,
    PARAM_SHARING,
    RIGHT,
)
from shared.action_mask import legal_action_ids

# Task numbers after the warehouse observation: shelf, goal, then the open path.
# A gap smaller than one repeat penalty is not a real preference for waiting.
_SHELF_DX = OBS_SIZE
_SHELF_DY = OBS_SIZE + 1
_GOAL_DX = OBS_SIZE + 2
_GOAL_DY = OBS_SIZE + 3
_PATH_DX = OBS_SIZE + 5
_PATH_DY = OBS_SIZE + 6
_PATH_MARGIN = 0.05
# Clockwise headings: up, right, down, left. Right is one step along this list.
_CLOCKWISE = (0, 3, 1, 2)
# These actions leave the robot on the same cell.
_STAY = (NOOP, LEFT, RIGHT)


def sarsa_target(reward, next_q, gamma, terminal):
    """Scalar TD target. A terminal step drops the next-state term.

    A continuing step returns reward + gamma * next_q, where next_q is
    Q(s', a') for the epsilon-greedy action already chosen.
    """
    reward = float(reward)
    if terminal:
        return reward
    return reward + float(gamma) * float(next_q)


class QTable:
    """Q(s, a) stored sparsely. A missing state reads as initial_q."""

    def __init__(self, n_actions, initial_q):
        """Empty sparse table. A row is stored only when that state is first updated."""
        if n_actions < 1:
            raise ValueError("the table needs at least one action")
        self.n_actions = int(n_actions)
        self.initial_q = float(initial_q)
        self.rows = {}

    def __len__(self):
        return len(self.rows)

    def get(self, state, action):
        """Q(s, a) for the on-policy target. An unseen state returns initial_q."""
        row = self.rows.get(state)
        if row is None:
            return self.initial_q
        return float(row[action])

    def max_value(self, state, legal=None):
        """Largest Q in this row. legal limits the max to actions that can be taken."""
        row = self.rows.get(state)
        if legal is None:
            if row is None:
                return self.initial_q
            return float(row.max())
        allowed = np.asarray(tuple(legal), dtype=np.int64)
        if allowed.size < 1:
            raise ValueError("max_value needs at least one legal action")
        if row is None:
            return self.initial_q
        return float(row[allowed].max())

    def update(self, state, action, target, alpha):
        """Apply one tabular step. Returns the TD error target - Q(s, a).

        The stored value moves by alpha times that error, toward the target
        the caller built. Q-learning and SARSA differ only in that target.
        """
        row = self.rows.get(state)
        if row is None:
            row = np.full(self.n_actions, self.initial_q, dtype=np.float64)
            self.rows[state] = row
        action = int(action)
        td_error = float(target) - float(row[action])
        row[action] += float(alpha) * td_error
        return td_error

    def greedy_action(self, state, rng, deterministic, legal=None):
        """An action whose Q is maximal.

        Training breaks ties at random, so equal values do not collapse
        onto action 0. Evaluation breaks ties by the lowest action id,
        which keeps the greedy policy repeatable. legal drops actions the
        warehouse would reject, so the argmax is still this table's policy.
        """
        if legal is None:
            allowed = np.arange(self.n_actions, dtype=np.int64)
        else:
            allowed = np.asarray(tuple(legal), dtype=np.int64)
        if allowed.size < 1:
            raise ValueError("greedy_action needs at least one legal action")
        row = self.rows.get(state)
        if row is None:
            if deterministic:
                return int(allowed[0])
            return int(rng.choice(allowed))
        values = row[allowed]
        best = allowed[np.flatnonzero(values == values.max())]
        if deterministic or len(best) == 1:
            return int(best[0])
        return int(rng.choice(best))


class SARSAAgent:
    """Shared Q-table, epsilon-greedy behaviour, and greedy evaluation."""

    def __init__(self, settings=None, seed=0):
        """One shared Q-table and the RNG that draws the on-policy actions.

        Both robots write that table. The action this RNG draws is the same
        a' the backup reads. seed affects only those draws. Epsilon starts
        at the schedule's value for episode 0. The recent-turn memory is
        for greedy playback only, not for the SARSA update.
        """
        if not PARAM_SHARING:
            raise ValueError("this SARSA agent uses one shared table for both robots")
        if LEARNING_SIGNAL != "individual":
            raise ValueError(
                f"SARSA trains on each robot's own learning reward, got {LEARNING_SIGNAL!r}"
            )

        self.settings = SARSASettings() if settings is None else settings
        self.q = QTable(N_ACTIONS, self.settings.initial_q)
        self.rng = np.random.default_rng(int(seed))
        self.completed_episodes = 0
        self.epsilon = scheduled_epsilon(self.settings, 0)
        self._recent_turn = [(None, None) for _ in range(N_AGENTS)]

    def choose_actions(self, observations, rows=GRID_ROWS, cols=GRID_COLS, mask_toggle=True):
        """Epsilon-greedy action for each robot. Training calls this."""
        return tuple(
            self._epsilon_greedy(state_key(observation), observation, rows, cols, mask_toggle)
            for observation in observations
        )

    def act_greedy(self, observations, rows=GRID_ROWS, cols=GRID_COLS, mask_toggle=True):
        """Argmax of Q for each robot. evaluate() requires this policy.

        A wait or a turn that faces away from the shelf or the goal is replaced
        while the Q gap is within one repeat penalty. A second wait or turn on
        the same cell takes a forward or a backward instead. The saved table
        is not changed.
        """
        chosen = []
        for robot, observation in enumerate(observations):
            legal = legal_action_ids(observation, rows, cols, mask_toggle)
            action = self.q.greedy_action(
                state_key(observation),
                self.rng,
                deterministic=True,
                legal=legal,
            )
            chosen.append(self._stop_spin(robot, observation, action, legal))
        return tuple(chosen)

    def backup(self, observations, actions, reward, next_observations=None, next_actions=None):
        """SARSA backup. Pass the next state and the chosen next action.

        Omit both when the step is a true terminal. The target is then
        the reward alone.
        """
        terminal = next_observations is None and next_actions is None
        if terminal:
            return self._backup_each(observations, actions, reward, terminal=True)
        if next_observations is None or next_actions is None:
            raise ValueError("a non-terminal SARSA backup needs the chosen next action")
        if len(next_actions) != N_AGENTS or len(next_observations) != N_AGENTS:
            raise ValueError(f"expected {N_AGENTS} next actions and observations")
        return self._backup_each(
            observations,
            actions,
            reward,
            terminal=False,
            next_observations=next_observations,
            next_actions=next_actions,
        )

    def finish_episode(self):
        """Apply the epsilon schedule after the episode has ended."""
        self.completed_episodes += 1
        self.epsilon = scheduled_epsilon(self.settings, self.completed_episodes)
        return self.epsilon

    def save(self, path):
        """Write the visited rows. Greedy playback only needs keys and values."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        states = list(self.q.rows.keys())
        if states:
            keys = np.asarray(states, dtype=np.int16)
            values = np.stack([self.q.rows[state] for state in states])
        else:
            keys = np.zeros((0, len(STATE_FIELDS)), dtype=np.int16)
            values = np.zeros((0, N_ACTIONS), dtype=np.float64)
        np.savez_compressed(
            path,
            keys=keys,
            values=np.asarray(values, dtype=np.float64),
            epsilon=np.float64(self.epsilon),
            completed_episodes=np.int64(self.completed_episodes),
        )
        return path

    def load(self, path):
        """Replace the table with rows saved by save()."""
        data = np.load(path)
        self.q.rows = {}
        keys = data["keys"]
        values = data["values"]
        if keys.shape[0] != values.shape[0]:
            raise ValueError("saved SARSA keys and values have different lengths")
        if values.ndim != 2 or values.shape[1] != self.q.n_actions:
            raise ValueError(
                f"saved SARSA rows have width {getattr(values, 'shape', None)}, expected {self.q.n_actions} actions"
            )
        for key, row in zip(keys, values):
            state = tuple(int(part) for part in key)
            self.q.rows[state] = np.asarray(row, dtype=np.float64).copy()
        self.epsilon = float(data["epsilon"])
        self.completed_episodes = int(data["completed_episodes"])
        self._recent_turn = [(None, None) for _ in range(N_AGENTS)]
        return self

    def _stop_spin(self, robot, observation, action, legal):
        """Leave a cell once two turns in a row have not moved the robot."""
        if not hasattr(self, "_recent_turn"):
            self._recent_turn = []
        while len(self._recent_turn) <= robot:
            self._recent_turn.append((None, None))
        aligned = _follow_open_path(self.q, observation, action, legal)
        obs = np.asarray(observation, dtype=np.float64).reshape(-1)
        position = (int(obs[0]), int(obs[1]))
        previous = self._recent_turn[robot]
        corrected = aligned
        if previous[0] is not None:
            previous_position, previous_action = previous
            jumped = abs(position[0] - previous_position[0]) + abs(position[1] - previous_position[1]) > 1
            same_cell = position == previous_position
            if (
                not jumped
                and same_cell
                and aligned in _STAY
                and previous_action in _STAY
            ):
                corrected = _leave_cell(self.q, observation, aligned, legal)
        self._recent_turn[robot] = (position, corrected)
        return corrected

    def _epsilon_greedy(self, state, observation, rows, cols, mask_toggle):
        """Behaviour action for one robot. SARSA backs up this same draw as a'."""
        legal = legal_action_ids(observation, rows, cols, mask_toggle)
        # Probability epsilon: ignore Q and sample a legal action uniformly.
        # Otherwise act greedy. Either choice is the action the on-policy target reads.
        if float(self.rng.random()) < self.epsilon:
            return int(self.rng.choice(legal))
        return self.q.greedy_action(state, self.rng, deterministic=False, legal=legal)

    def _backup_each(self, observations, actions, reward, terminal, next_observations=None, next_actions=None):
        """On-policy backup for every robot. Returns each robot's TD error.

        On a continuing step the target is r + gamma * Q(s', a'), where a'
        is the epsilon-greedy action already chosen for s'. Q-learning would
        put the max over s' there instead. A true terminal targets r alone.
        r is that robot's learning reward, not the logged team sum.
        """
        if len(observations) != N_AGENTS or len(actions) != N_AGENTS:
            raise ValueError(f"expected {N_AGENTS} observations and actions")
        errors = []
        alpha = self.settings.alpha
        gamma = self.settings.gamma
        for robot in range(N_AGENTS):
            state = state_key(observations[robot])
            action = int(actions[robot])
            if terminal:
                target = sarsa_target(_robot_reward(reward, robot), 0.0, gamma, terminal=True)
            else:
                next_state = state_key(next_observations[robot])
                next_action = int(next_actions[robot])
                # Q of the action that was selected, including when another
                # action in this row has a larger value.
                next_q = self.q.get(next_state, next_action)
                target = sarsa_target(_robot_reward(reward, robot), next_q, gamma, terminal=False)
            errors.append(self.q.update(state, action, target, alpha))
        return tuple(errors)


def _follow_open_path(table, observation, action, legal):
    """Use the open path, or the shelf or goal, when a wait or turn faces away.

    The learned gap on that loop is smaller than one repeat penalty, so the
    wait is not kept. An action the table prefers by more than that stays.
    A backward the table already chose is left alone.
    """
    obs = np.asarray(observation, dtype=np.float64).reshape(-1)
    desired = _desired_heading(obs)
    if desired is None:
        return int(action)
    direction = int(np.argmax(obs[3:7]))
    toward = _turn_toward(direction, desired)
    allowed = {int(item) for item in legal}
    if toward is None or toward not in allowed or int(toward) == int(action):
        return int(action)
    if toward == FORWARD and action not in _STAY:
        return int(action)
    if toward in (LEFT, RIGHT) and action not in _STAY:
        return int(action)
    state = state_key(observation)
    if table.get(state, action) - table.get(state, toward) <= _PATH_MARGIN:
        return int(toward)
    return int(action)


def _leave_cell(table, observation, action, legal):
    """Take a close forward or backward. A repeated wait may also turn."""
    allowed = {int(item) for item in legal}
    state = state_key(observation)
    for candidate in (FORWARD, BACKWARD):
        if candidate in allowed and _close(table, state, action, candidate):
            return candidate
    if int(action) in (LEFT, RIGHT):
        other = LEFT if int(action) == RIGHT else RIGHT
        if other in allowed and _close(table, state, action, other):
            return other
    elif int(action) == NOOP:
        turns = [turn for turn in (LEFT, RIGHT) if turn in allowed and _close(table, state, action, turn)]
        if turns:
            return max(turns, key=lambda turn: table.get(state, turn))
    return int(action)


def _close(table, state, action, candidate):
    return table.get(state, action) - table.get(state, candidate) <= _PATH_MARGIN


def _desired_heading(observation):
    """Direction of the open path. The shelf, then the goal, fill in a zero path."""
    obs = np.asarray(observation, dtype=np.float64).reshape(-1)
    if obs.shape[0] <= _PATH_DY:
        return None
    for dx, dy in ((_PATH_DX, _PATH_DY), (_SHELF_DX, _SHELF_DY), (_GOAL_DX, _GOAL_DY)):
        desired = _heading(float(obs[dx]), float(obs[dy]))
        if desired is not None:
            return desired
    return None


def _heading(dx, dy):
    """Direction id of one open-path step. None when the step is zero."""
    if abs(dx) <= 1e-6 and abs(dy) <= 1e-6:
        return None
    if abs(dx) >= abs(dy):
        return 3 if dx > 0 else 2
    return 1 if dy > 0 else 0


def _turn_toward(direction, desired):
    """Forward when already aligned, otherwise the single turn that faces the path.

    Two turns are equally far, so this returns None and the table keeps its choice.
    """
    steps = (_CLOCKWISE.index(desired) - _CLOCKWISE.index(direction)) % 4
    if steps == 0:
        return FORWARD
    if steps == 1:
        return RIGHT
    if steps == 3:
        return LEFT
    return None


def _robot_reward(reward, robot):
    """Per-robot reward, or one scalar applied to every robot."""
    if isinstance(reward, (int, float)):
        return float(reward)
    return float(reward[robot])
