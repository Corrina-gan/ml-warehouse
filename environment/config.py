"""Facts about the installed ``rware-tiny-2ag-v2`` warehouse.

These match the environment registered by
https://github.com/semitable/robotic-warehouse. Algorithm files should
import them instead of hard-coding a different warehouse.
"""

ENV_ID = "rware-tiny-2ag-v2"

# The simulation page and the training runs use this warehouse.
SIMULATOR_WAREHOUSES = (
    {"id": ENV_ID, "label": "Tiny · 2 robots"},
)

N_AGENTS = 2
# Length of one raw warehouse observation, before the seven task numbers.
OBS_SIZE = 71
N_ACTIONS = 6

# rware-tiny-2ag-v2 grid. Rows are grid_size[0], columns are grid_size[1]:
# (column_height + 1) * shelf_rows + 2, (2 + 1) * shelf_columns + 1
# with shelf_rows 1, shelf_columns 3, column_height 8.
GRID_ROWS = 11
GRID_COLS = 10

# Registered episode length. A delivery does not end the episode.
MAX_STEPS = 500

# Same integers as rware.warehouse.Action.
NOOP = 0
FORWARD = 1
BACKWARD = 2
LEFT = 3
RIGHT = 4
TOGGLE_LOAD = 5
ACTION_NAMES = (
    "No Operation",
    "Forward",
    "Backward",
    "Turn Left",
    "Turn Right",
    "Toggle Load",
)

# RewardType.INDIVIDUAL: the delivering robot receives 1, the other receives 0.
DELIVERY_REWARD = 1.0

# Discount used when an algorithm learns from these rewards. Not an environment attribute.
GAMMA = 0.95

# evaluate() plays these episodes. Report that result for every algorithm.
EVAL_EPISODES = 10
# Kept away from the EDA seeds 0..99 and from training episode seeds.
EVAL_SEED_START = 10_000_000
EVAL_SEEDS = tuple(range(EVAL_SEED_START, EVAL_SEED_START + EVAL_EPISODES))
# evaluate() takes argmax. Sampled actions are for training only.
EVAL_DETERMINISTIC = True

# Hyperparameter search. Each trial uses the same budget as a default run,
# so the winning checkpoints are the tuned models and do not need a second training.
TUNE_ENV_STEPS = 100_000

# Compare algorithms by environment steps, on the same run ids.
TOTAL_ENV_STEPS = 100_000
# A comparison run continues to this budget when the greedy delivery mean
# is still higher at TOTAL_ENV_STEPS than at the previous check. The
# comparison score stays the score taken at TOTAL_ENV_STEPS.
EXTENDED_ENV_STEPS = 200_000
# Environment-step stride between greedy evaluation checkpoints.
EVAL_EVERY_STEPS = 10_000
# Comparison run ids. Episode seeds for a run are separate from these ids.
SEEDS = (0, 1, 2)

# Run `s` starts its episode seeds at s * TRAIN_SEED_STRIDE.
TRAIN_SEED_STRIDE = 100_000

# One network shape and one learning signal for every algorithm.
HIDDEN = (128, 128)
# Both robots use one network. The appended agent id tells them apart.
PARAM_SHARING = True

# What the four algorithms train on. Each robot receives its own warehouse
# reward plus its own stage bonus. The logged team reward and evaluate()
# still use the warehouse sum only. The agents refuse to start if this
# value changes, because none of them has a second reward path.
LEARNING_SIGNAL = "individual"

