# Warehouse EDA: rware-tiny-2ag-v2

This report was produced by `eda/warehouse_eda.py` from the installed
Gymnasium environment. The reward function and the warehouse were not modified.

## Environment inspection

- Environment id: `rware-tiny-2ag-v2`.
- Wrapper returned by `gym.make`: `_ShelfGuard`.
- Registration kwargs: `{"column_height": 8, "shelf_rows": 1, "shelf_columns": 3, "n_agents": 2, "msg_bits": 0, "sensor_range": 1, "request_queue_size": 2, "max_inactivity_steps": null, "max_steps": 500, "reward_type": "INDIVIDUAL"}`.
- Grid: 11 rows by 10 columns.
  `grid_size` is `(rows, columns)`. Column height is 8.
- Robots: 2.
- Shelves at reset: 32.
- Storage cells, defined as cells with `highways == 0`: 32.
  Shelf coordinates at the seed-0 reset match those storage cells:
  True. Across the baseline, distinct shelf
  layouts at reset: 1.
- Delivery goals `(x, y)`: (4, 10), (5, 10). Every goal cell is a highway:
  True. Shelves on a goal at reset:
  0.
- Seed 0 robots: robot 1 at (2, 9) facing DOWN, robot 2 at (0, 7) facing DOWN.
- Seed 0 requested shelves: (7, 1), (2, 1). Request queue size is
  2. Distinct request layouts over the
  100 resets: 92.
- Starting cells are resampled on every reset. The baseline recorded
  200 robot starts on 92
  distinct cells. 143 starts were on a highway and
  7 were on a goal. Direction counts at reset:
  {"UP": 43, "DOWN": 50, "LEFT": 51, "RIGHT": 56}.
- Sensor range: 1. Message bits: 0.
  Coordinates are normalised: False.
  Flattened observations: True.

## Observation analysis

- Space: `Tuple(Box(-inf, inf, (71,), float32), Box(-inf, inf, (71,), float32))`.
- Each robot receives its own vector. The reset observation is a tuple of
  length 2, and robot `i` coordinates in that vector
  match that robot's `(x, y)`: True.
  Robots do not receive one shared observation.
- Dtype: `float32`. Shape per robot: [71].
- Declared Box bounds: low {'min': '-inf', 'max': '-inf'}, high {'min': 'inf', 'max': 'inf'}.
  The space itself does not state the true numeric range.
- The vector is a flattened structured feature list: 8 self features, then a
  3 by 3
  sensor window. With message bits equal to 0, each
  sensor cell contributes 7 values.
- Values written by the environment are integers stored as float32. Every
  baseline observation was integer-valued:
  True. Observed per-index minima and
  maxima are in `observation_ranges.csv` (100200 robot
  observations).
- When a sensor cell has no robot, the environment writes the one-hot for UP in the direction fields. Those bits do not mean a robot is facing that way.

Self features, verified by rebuilding the vector from the live agents and
matching it to `reset()`:

| Index | Component | Meaning |
| --- | --- | --- |
| 0 | x | Column of this robot. Not normalised in this environment. |
| 1 | y | Row of this robot. Not normalised in this environment. |
| 2 | carrying_shelf | 1 when this robot is carrying a shelf, otherwise 0. |
| 3 | direction_up | 1 when this robot faces UP. |
| 4 | direction_down | 1 when this robot faces DOWN. |
| 5 | direction_left | 1 when this robot faces LEFT. |
| 6 | direction_right | 1 when this robot faces RIGHT. |
| 7 | on_highway | 1 when this robot's cell is a highway, including the delivery row. |

Seed-0 robot 1, first eight values: 2, 9, 0, 0, 1, 0, 0, 1. The full
vectors are in `representative_observations.csv`.

The observation is therefore a structured, discrete-valued float vector in a
continuous `Box`, one vector per robot. It is not a single shared image and
it is not a `Discrete` space.

## Action analysis

- Space: `Tuple(Discrete(6), Discrete(6))`.
- One `Discrete(6)` per robot. Actions are assigned
  individually. `step` requires one action id per robot.
- Joint combinations: 36.

| ID | Name | Effect in the installed environment |
| --- | --- | --- |
| 0 | NOOP | Stay in the current cell. Direction and load stay as they are. |
| 1 | FORWARD | Request one step in the facing direction. Agent.req_location clamps the target inside the grid. The collision resolver can cancel the move and leave the robot where it is. |
| 2 | BACKWARD | Request one step opposite the facing direction. Facing does not change. Agent.req_location clamps the target inside the grid. The collision resolver can cancel the move and leave the robot where it is. |
| 3 | LEFT | Turn one quarter to the left along UP -> LEFT -> DOWN -> RIGHT. The cell does not change. |
| 4 | RIGHT | Turn one quarter to the right along UP -> RIGHT -> DOWN -> LEFT. The cell does not change. |
| 5 | TOGGLE_LOAD | Pick up the shelf in this cell when the robot is empty. Drop a carried shelf when the cell is not a highway. A carried shelf stays loaded when the cell is a highway. |

Invalid ids are not legal samples of the action space. The probe submitted
action id 6 and the environment raised
`ValueError`: 6 is not a valid Action.

Blocked legal moves stay inside `step` and become a no-op. Over the random
baseline the forward outcomes were:

- Moved: 11947
- Stayed because the clamped target was the current cell: 2313
- Stayed because a carried shelf faced a standing shelf: 408
- Stayed for another collision rejection: 2038
- Carried-shelf rule matched but the robot still moved: 0

Turns: left 16807 (cell changed 0, unexpected
direction 0); right 16879 (cell
changed 0, unexpected direction 0).
No-op count 16629, of which the state changed 0.

Load toggles: pickup 283, drop on a non-highway cell
245, toggle with no shelf 13758,
toggle while carrying on a highway 2356, other
0.

The scripted examples for seed 0, the boundary move, and the
load sequence are stored in `observation_action_analysis.json`.

## Reward analysis

- Reward type: `INDIVIDUAL`.
- `reward_range` attribute: [0.0, 1.0].
- RewardType.INDIVIDUAL starts each step at 0 for every robot. When a requested shelf is on a goal, the robot standing on that goal receives +1 and the shelf is replaced in the request queue. The other robot's reward stays 0. This branch does not subtract.
- Reset `info`: `{}`.

The original reward was not modified. The baseline team reward is the sum of
the per-robot list returned by `step`.

- Mean episode reward: 0.1300
- Median episode reward: 0.0000
- Sample standard deviation (ddof=1): 0.3667
- Minimum episode reward: 0.0000
- Maximum episode reward: 2.0000
- Mean per-robot return: [0.09, 0.04]
- Steps with a positive team reward: 13 of
  50000 (0.0260%)
- Distinct per-robot step rewards: [0.0, 1.0]
- Distinct episode team rewards: [0.0, 1.0, 2.0]

Each per-robot reward in the baseline was 0 or 1, so the team sum equals deliveries. Total deliveries: 13. Episodes with at least one delivery: 12 of 100 (success rate 12.00%). Mean deliveries per episode: 0.1300.

## Termination

max_steps is 500. max_inactivity_steps is None, so an idle stretch does not end the episode. When the limit is reached, step returns terminated True and truncated False. A delivery does not set the terminated flag.

In the baseline, every episode had `terminated` True: True.
Any episode had `truncated` True: False. Episode length
ranged from 500 to 500
(mean 500.00).

## Random policy

100 episodes used seeds 0 through
99. `reset(seed)` used that seed. Actions were drawn
independently for each robot with `numpy.random.default_rng(seed)` from
`0 .. n_actions-1`. The same seed therefore repeats the same layout and the
same action sequence.

## Design consequences for Q-learning, SARSA, REINFORCE, and PPO

### Q-learning

Each robot has its own 71-value observation and its own 6 actions. A joint action is one of 36 pairs. The environment returns a list of individual rewards, not a shared scalar. Tabular Q-learning uses the same compact state and the same 6 actions as SARSA. It cannot use the raw 71-value vector as a table key. The grid is 11x10, and the shelves and the request queue change the sensor bits. A positive team reward occurred on 0.0260% of steps. The random policy delivered on 12.00% of episodes (13 deliveries in 100 episodes). There is no negative reward on the INDIVIDUAL path: rewards start at 0 and a delivery adds 1 to the robot on that goal. Episodes run to max_steps=500. A delivery does not end the episode. The baseline finished with every episode terminated=True and any episode truncated=False. The last transition is marked terminated, so a standard bootstrap treats it as a true ending even though the cause is the step limit. The backup reads the best next action, not the epsilon-greedy action that will be executed next. A step marked terminated, including the 500-step limit, drops that next-state term. The sensor covers a 3x3 window (sensor_range=1). Absolute x and y are in the vector, and goals are fixed at [[4, 10], [5, 10]], but goal cells are not a separate observation channel. Empty sensor cells still contain the UP direction one-hot. Forward requests that did not change the cell: 2313 at the boundary, 408 against a standing shelf while carrying, and 2038 rejected by the collision resolver. Those failures pay 0, the same as a successful step that does not deliver. Independent Q-learning on each robot's own reward never credits the robot that did not deliver. Summing the list matches the cooperative task and gives both robots the same team target.

### SARSA

Each robot has its own 71-value observation and its own 6 actions. A joint action is one of 36 pairs. The environment returns a list of individual rewards, not a shared scalar. Tabular SARSA can index the 6 actions, or the 36 joint actions, but it cannot use the raw 71-value vector as a table key. The grid is 11x10, and the shelves and the request queue change the sensor bits. A practical SARSA state has to be a compact encoding or a function approximator. A positive team reward occurred on 0.0260% of steps. The random policy delivered on 12.00% of episodes (13 deliveries in 100 episodes). There is no negative reward on the INDIVIDUAL path: rewards start at 0 and a delivery adds 1 to the robot on that goal. Episodes run to max_steps=500. A delivery does not end the episode. The baseline finished with every episode terminated=True and any episode truncated=False. The last transition is marked terminated, so a standard bootstrap treats it as a true ending even though the cause is the step limit. The sensor covers a 3x3 window (sensor_range=1). Absolute x and y are in the vector, and goals are fixed at [[4, 10], [5, 10]], but goal cells are not a separate observation channel. Empty sensor cells still contain the UP direction one-hot. Forward requests that did not change the cell: 2313 at the boundary, 408 against a standing shelf while carrying, and 2038 rejected by the collision resolver. Those failures pay 0, the same as a successful step that does not deliver. Independent SARSA on each robot's own reward never credits the robot that did not deliver. Summing the list matches the cooperative task and gives both robots the same team target.

### REINFORCE

A categorical policy of 6 actions per robot matches the Tuple action space. The float32 vector can be the policy input; the declared Box bounds are infinite, while the observed values are small integers (integer-valued=True). Each robot has its own 71-value observation and its own 6 actions. A joint action is one of 36 pairs. The environment returns a list of individual rewards, not a shared scalar. REINFORCE credits a whole episode return, so the learning signal is the sum of the team rewards over 500 steps. A positive team reward occurred on 0.0260% of steps. The random policy delivered on 12.00% of episodes (13 deliveries in 100 episodes). There is no negative reward on the INDIVIDUAL path: rewards start at 0 and a delivery adds 1 to the robot on that goal. Most episode returns are 0, so most episodes produce a zero gradient. A delivery anywhere in the episode is spread across every earlier action. Episodes run to max_steps=500. A delivery does not end the episode. The baseline finished with every episode terminated=True and any episode truncated=False. The last transition is marked terminated, so a standard bootstrap treats it as a true ending even though the cause is the step limit. REINFORCE does not bootstrap, so the terminated flag at the step limit only ends the return sum. The sensor covers a 3x3 window (sensor_range=1). Absolute x and y are in the vector, and goals are fixed at [[4, 10], [5, 10]], but goal cells are not a separate observation channel. Empty sensor cells still contain the UP direction one-hot. Forward requests that did not change the cell: 2313 at the boundary, 408 against a standing shelf while carrying, and 2038 rejected by the collision resolver. Those failures pay 0, the same as a successful step that does not deliver. The same team sum should be the return for both robots, so a delivery by one robot can update the shared policy.

### PPO

A categorical policy of 6 actions per robot matches the Tuple action space, and the identical observation layout supports shared actor weights. Each robot has its own 71-value observation and its own 6 actions. A joint action is one of 36 pairs. The environment returns a list of individual rewards, not a shared scalar. The trainer has to decide whether the value target is one robot's reward or the sum. A positive team reward occurred on 0.0260% of steps. The random policy delivered on 12.00% of episodes (13 deliveries in 100 episodes). There is no negative reward on the INDIVIDUAL path: rewards start at 0 and a delivery adds 1 to the robot on that goal. The value function therefore stays near the measured mean return of 0.1300 until a delivery appears, and the advantage of that delivery is rare. A rollout has to cover the 500-step horizon because nothing else ends the episode. Episodes run to max_steps=500. A delivery does not end the episode. The baseline finished with every episode terminated=True and any episode truncated=False. The last transition is marked terminated, so a standard bootstrap treats it as a true ending even though the cause is the step limit. The sensor covers a 3x3 window (sensor_range=1). Absolute x and y are in the vector, and goals are fixed at [[4, 10], [5, 10]], but goal cells are not a separate observation channel. Empty sensor cells still contain the UP direction one-hot. A critic that sees both observations has information neither actor has alone. Forward requests that did not change the cell: 2313 at the boundary, 408 against a standing shelf while carrying, and 2038 rejected by the collision resolver. Those failures pay 0, the same as a successful step that does not deliver. Entropy is part of the exploration the random baseline shows is otherwise unlikely to deliver. Do not change the environment reward to create that signal.

## Outputs

All files are in `results/eda/`.
