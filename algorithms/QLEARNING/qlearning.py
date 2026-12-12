"""Tabular Q-learning on the shared warehouse.

Q-learning is off-policy temporal-difference control. The behaviour
policy is epsilon-greedy. After a step leaves (s, a) and arrives at s'
with reward r, the backup uses the best next action, not the action
that policy will execute:

    Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))

The next step draws a fresh epsilon-greedy action. That draw is not
stored, and it does not have to be the action inside the max.

A true terminal step has no next state. Its target is the reward alone:

    Q(s, a) <- Q(s, a) + alpha * (r - Q(s, a))

This warehouse never produces that case. The only ending is the 500-step
limit, and is_true_terminal stays false there, so the last step still
bootstraps from the max over the next state.

The table and the compact state key are the ones SARSA uses. The two
algorithms differ in the action the target reads. Both robots write the
shared table. Each backup uses that robot's own learning reward: its
warehouse reward plus its own stage bonus. A delivery pays 1 to the robot
on the goal and 0 to the other. The logged team reward is the sum of those
warehouse rewards, and the update does not train on that sum.
"""

from pathlib import Path

import numpy as np

from algorithms.QLEARNING.config import QLearningSettings, scheduled_epsilon
from algorithms.SARSA.sarsa import QTable
from algorithms.SARSA.state import STATE_FIELDS, state_key
from environment.config import GRID_COLS, GRID_ROWS, LEARNING_SIGNAL, N_ACTIONS, N_AGENTS, PARAM_SHARING
from shared.action_mask import legal_action_ids


def q_learning_target(reward, next_max_q, gamma, terminal):
    """Scalar TD target. A terminal step drops the next-state term.

    A continuing step returns reward + gamma * next_max_q. next_max_q is
    the best legal action in the next state, not the behaviour action.
    """
    reward = float(reward)
    if terminal:
        return reward
    return reward + float(gamma) * float(next_max_q)


class QLearningAgent:
    """Shared Q-table, epsilon-greedy behaviour, and greedy evaluation."""

    def __init__(self, settings=None, seed=0):
        """One shared Q-table and the RNG that draws behaviour actions.

        Both robots write that table, and each backup uses the robot's own
        learning reward. seed affects only the action draws. Epsilon starts
        at the schedule's value for episode 0, before any episode has ended.
        """
        if not PARAM_SHARING:
            raise ValueError("this Q-learning agent uses one shared table for both robots")
        if LEARNING_SIGNAL != "individual":
            raise ValueError(
                f"Q-learning trains on each robot's own learning reward, got {LEARNING_SIGNAL!r}"
            )

        self.settings = QLearningSettings() if settings is None else settings
        self.q = QTable(N_ACTIONS, self.settings.initial_q)
        self.rng = np.random.default_rng(int(seed))
        self.completed_episodes = 0
        self.epsilon = scheduled_epsilon(self.settings, 0)

    def choose_actions(self, observations, rows=GRID_ROWS, cols=GRID_COLS, mask_toggle=True):
        """Epsilon-greedy action for each robot. Training calls this."""
        return tuple(
            self._epsilon_greedy(state_key(observation), observation, rows, cols, mask_toggle)
            for observation in observations
        )

    def act_greedy(self, observations, rows=GRID_ROWS, cols=GRID_COLS, mask_toggle=True):
        """Argmax of Q for each robot. evaluate() requires this policy."""
        return tuple(
            self.q.greedy_action(
                state_key(observation),
                self.rng,
                deterministic=True,
                legal=legal_action_ids(observation, rows, cols, mask_toggle),
            )
            for observation in observations
        )

    def backup(self, observations, actions, reward, next_observations=None):
        """Q-learning backup. Pass the next observations on a continuing step.

        Omit them when the step is a true terminal. The target is then
        the reward alone. The behaviour action for the next step is not
        an argument: the target reads max over the next row.
        """
        terminal = next_observations is None
        if not terminal and len(next_observations) != N_AGENTS:
            raise ValueError(f"expected {N_AGENTS} next observations")
        return self._backup_each(observations, actions, reward, terminal, next_observations)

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
            raise ValueError("saved Q-learning keys and values have different lengths")
        if values.ndim != 2 or values.shape[1] != self.q.n_actions:
            raise ValueError(
                f"saved Q-learning rows have width {getattr(values, 'shape', None)}, expected {self.q.n_actions} actions"
            )
        for key, row in zip(keys, values):
            state = tuple(int(part) for part in key)
            self.q.rows[state] = np.asarray(row, dtype=np.float64).copy()
        self.epsilon = float(data["epsilon"])
        self.completed_episodes = int(data["completed_episodes"])
        return self

    def _epsilon_greedy(self, state, observation, rows, cols, mask_toggle):
        """Behaviour action for one robot. The TD target does not reuse this draw."""
        legal = legal_action_ids(observation, rows, cols, mask_toggle)
        # Probability epsilon: ignore Q and sample a legal action uniformly.
        # Otherwise act greedy. Q-learning still bootstraps from the max, not from this draw.
        if float(self.rng.random()) < self.epsilon:
            return int(self.rng.choice(legal))
        return self.q.greedy_action(state, self.rng, deterministic=False, legal=legal)

    def _backup_each(self, observations, actions, reward, terminal, next_observations):
        """Off-policy backup for every robot. Returns each robot's TD error.

        On a continuing step the target is r + gamma * max over legal Q(s', ·).
        SARSA would read Q(s', a') for the action its behaviour policy
        selected. This backup uses the max instead. A true terminal targets
        r alone. r is that robot's learning reward, not the logged team sum.
        """
        if len(observations) != N_AGENTS or len(actions) != N_AGENTS:
            raise ValueError(f"expected {N_AGENTS} observations and actions")
        errors = []
        alpha = self.settings.alpha
        gamma = self.settings.gamma
        for robot in range(N_AGENTS):
            state = state_key(observations[robot])
            action = int(actions[robot])
            robot_reward = _robot_reward(reward, robot)
            if terminal:
                target = q_learning_target(robot_reward, 0.0, gamma, terminal=True)
            else:
                next_state = state_key(next_observations[robot])
                # Best legal action, including when the behaviour policy
                # will execute a different one. An illegal toggle is not a
                # backup target, because the behaviour policy cannot take it.
                next_q = self.q.max_value(
                    next_state,
                    legal_action_ids(next_observations[robot]),
                )
                target = q_learning_target(robot_reward, next_q, gamma, terminal=False)
            errors.append(self.q.update(state, action, target, alpha))
        return tuple(errors)


def _robot_reward(reward, robot):
    """Per-robot reward, or one scalar applied to every robot."""
    if isinstance(reward, (int, float)):
        return float(reward)
    return float(reward[robot])
