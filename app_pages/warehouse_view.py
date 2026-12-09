"""Draw both robots on the shared warehouse and step through one episode."""

import json
import time
import warnings
from html import escape
from pathlib import Path

import streamlit as st

from environment.config import ACTION_NAMES, ENV_ID, GRID_COLS, GRID_ROWS, MAX_STEPS, N_AGENTS, SEEDS
from environment.environment import make_warehouse
from shared.evaluation import seed_action_rng
from shared.shelf_catalog import read_shelves
from shared.steer import StuckRecovery
from shared.task_features import attach_task

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_FILES = {
    "Q-learning": ("qlearning", "qlearning.npz"),
    "SARSA": ("sarsa", "sarsa.npz"),
    "REINFORCE": ("reinforce", "reinforce.pt"),
    "PPO": ("ppo", "ppo.pt"),
}

ROBOT_COLORS = ("#b9470f", "#205ab7", "#087f78", "#6b3fa0", "#b45309", "#be185d")
ROBOT_TINTS = ("#feecd5", "#deebff", "#d5f5f2", "#f3e8ff", "#ffedd5", "#fce7f3")
DIRECTION_NAMES = ("up", "down", "left", "right")
# Degrees clockwise from up, in the same order.
DIRECTION_ANGLES = (0, 180, 270, 90)


ALGORITHMS = ("Q-learning", "SARSA", "REINFORCE", "PPO")
SPEEDS = ("Slow", "Normal", "Fast")
# Seconds for one step, and the steps one refresh of the grids covers. A
# refresh takes Streamlit about 0.2 seconds, so Normal and Fast send several
# steps at once and the browser moves the robots through them.
PLAYBACK = {"Slow": (0.4, 1), "Normal": (0.15, 3), "Fast": (0.05, 8)}
# Streamlit drops what it has not sent yet when the next refresh starts, and
# that was always the picture drawn last. Waiting this long sends it first.
SEND_PAUSE = 0.03


def show_warehouse():
    """Algorithm, speed, seed, play, and step controls for one episode."""
    st.session_state.setdefault("warehouse_step", 0)
    st.session_state.setdefault("warehouse_playing", False)
    st.session_state.setdefault("warehouse_seed", 0)
    st.session_state.setdefault("warehouse_algorithm", "PPO")
    st.session_state.setdefault("warehouse_speed", "Normal")
    st.session_state["warehouse_env"] = ENV_ID
    if st.session_state["warehouse_algorithm"] not in ALGORITHMS:
        st.session_state["warehouse_algorithm"] = "PPO"
    if st.session_state["warehouse_speed"] not in SPEEDS:
        st.session_state["warehouse_speed"] = "Normal"

    def reset_view():
        st.session_state["warehouse_step"] = 0
        st.session_state["warehouse_playing"] = False
        st.session_state["warehouse_pending_steps"] = 0
        _close_runners(st.session_state.get("warehouse_runners"))
        st.session_state["warehouse_runners"] = None

    with st.container(border=True):
        algorithm_col, speed_col, seed_col = st.columns([4, 2, 1.5])
        with algorithm_col:
            st.segmented_control(
                "Algorithm", ALGORITHMS, key="warehouse_algorithm", required=True,
                width="stretch", on_change=reset_view,
                help="Before training samples the untrained policy. After training plays the saved greedy policy.",
            )
        with speed_col:
            st.segmented_control(
                "Playback speed", SPEEDS, key="warehouse_speed", required=True, width="stretch",
                help="Changes how fast the replay runs on screen.",
            )
        with seed_col:
            st.number_input(
                "Episode seed", min_value=0, max_value=99, key="warehouse_seed",
                on_change=reset_view,
                help="Changes the starting robot positions and shelf requests for both panels.",
            )
    algorithm = st.session_state["warehouse_algorithm"]
    env_id = ENV_ID
    checkpoint = _checkpoint(algorithm)
    if checkpoint is None:
        st.info(
            f"{algorithm} has no saved 100,000-step policy, so the after-training grid cannot play.",
            icon=":material/info:",
        )
        return
    training_seed, weights_path, policy_note = checkpoint
    st.session_state["warehouse_train_seed"] = training_seed
    st.session_state["warehouse_policy_note"] = policy_note
    episode_seed = int(st.session_state["warehouse_seed"])
    key = (algorithm, episode_seed, env_id, str(weights_path), weights_path.stat().st_mtime_ns)
    runners = st.session_state.get("warehouse_runners")
    if runners is not None and runners["key"] != key:
        _close_runners(runners)
        runners = None
        st.session_state["warehouse_runners"] = None
        st.session_state["warehouse_step"] = 0
        st.session_state["warehouse_playing"] = False
    pending = int(st.session_state.pop("warehouse_pending_steps", 0))
    if st.session_state["warehouse_playing"] or pending or runners is not None:
        if runners is None:
            try:
                runners = _open_runners(algorithm, episode_seed, str(weights_path), key, env_id)
            except ModuleNotFoundError as exc:
                if exc.name != "torch":
                    raise
                st.error(f"{algorithm} needs PyTorch in the environment that runs this app.")
                return
            st.session_state["warehouse_runners"] = runners
        for _ in range(pending):
            if not _runners_finished(runners):
                _advance_runners(runners)
            st.session_state["warehouse_step"] = _runner_length(runners)
    if runners is None:
        opening = _opening_episode(episode_seed, env_id)
        before = after = opening
    else:
        before = runners["before"].episode()
        after = runners["after"].episode()
    length = min(len(before["frames"]), len(after["frames"])) - 1
    st.session_state["warehouse_step"] = min(int(st.session_state["warehouse_step"]), length)

    playing = st.session_state["warehouse_playing"]
    step_now = int(st.session_state["warehouse_step"])
    with st.container(horizontal=True, border=True):
        st.button(
            "Play",
            type="primary",
            icon=":material/play_arrow:",
            disabled=playing,
            on_click=_play,
            args=(length,),
        )
        st.button(
            "Pause",
            icon=":material/pause:",
            disabled=not playing,
            on_click=_pause,
        )
        st.button(
            "Reset",
            icon=":material/replay:",
            disabled=step_now == 0 and not playing,
            on_click=_reset,
        )
        st.button("Step", icon=":material/skip_next:", on_click=_step_once, args=(length,))

    if st.session_state["warehouse_playing"]:
        _players()[st.session_state["warehouse_speed"]](before, after)
    else:
        _paused(before, after)


def _tick(before, after, speed):
    seconds, steps = PLAYBACK[speed]
    runners = st.session_state.get("warehouse_runners")
    step = int(st.session_state.get("warehouse_step", 0))
    if runners is not None:
        while _runner_length(runners) < step + steps and not _runners_finished(runners):
            _advance_runners(runners)
        before = runners["before"].episode()
        after = runners["after"].episode()
    nxt = min(step + steps, _episode_length(before, after))
    st.session_state["warehouse_step"] = nxt
    _draw(before, after, nxt - step, seconds)
    time.sleep(SEND_PAUSE)
    if nxt == step:
        # Nothing was left to play: the refresh before this one showed the last steps.
        st.session_state["warehouse_playing"] = False
        st.rerun()


def _refresh(speed):
    """Seconds between two refreshes at this speed."""
    seconds, steps = PLAYBACK[speed]
    return seconds * steps


@st.fragment(run_every=_refresh("Slow"))
def _playing_slow(before, after):
    _tick(before, after, "Slow")


@st.fragment(run_every=_refresh("Normal"))
def _playing_normal(before, after):
    _tick(before, after, "Normal")


@st.fragment(run_every=_refresh("Fast"))
def _playing_fast(before, after):
    _tick(before, after, "Fast")


def _players():
    return {"Slow": _playing_slow, "Normal": _playing_normal, "Fast": _playing_fast}


@st.fragment
def _paused(before, after):
    _draw(before, after)


def _episode_length(before, after):
    return min(len(before["frames"]), len(after["frames"])) - 1


def _play(length):
    if length > 0 and int(st.session_state.get("warehouse_step", 0)) >= length:
        st.session_state["warehouse_step"] = 0
    st.session_state["warehouse_playing"] = True


def _pause():
    st.session_state["warehouse_playing"] = False


def _reset():
    st.session_state["warehouse_step"] = 0
    st.session_state["warehouse_playing"] = False


def _step_once(length):
    st.session_state["warehouse_playing"] = False
    step = int(st.session_state.get("warehouse_step", 0))
    if step < length:
        st.session_state["warehouse_step"] = step + 1
    else:
        st.session_state["warehouse_pending_steps"] = 1


def _draw(before, after, steps=0, seconds=0.0):
    """Both grids at the current step. With steps above 0 they play that many steps up to it."""
    length = _episode_length(before, after)
    st.slider(
        "Replay step", min_value=0, max_value=max(length, 1), key="warehouse_step",
        disabled=length == 0,
        help="Scrub through steps that have already been recorded.",
    )
    step = min(int(st.session_state["warehouse_step"]), length)
    st.caption(f"Viewing step {step}" if length else "Step 0 · Press Play or Step to begin.")
    st.html(_legend(len(before["frames"][0]["agents"])))
    left, right = st.columns(2)
    with left, st.container(border=True):
        _panel(
            "Before training",
            before,
            step,
            "The untrained policy plays the episode. It has not learned the delivery yet.",
            steps,
            seconds,
        )
    with right, st.container(border=True):
        blurb = (
            "The saved policy chooses the action. "
            + st.session_state.get("warehouse_policy_note", "")
            + " If a robot spins, waits, paces, or blocks the other robot, "
            "the grid follows the open path to the shelf or the goal until that delivery is finished."
        )
        _panel(
            f"After training ({st.session_state['warehouse_algorithm']})",
            after,
            step,
            blurb,
            steps,
            seconds,
        )


def _panel(title, episode, step, blurb, steps=0, seconds=0.0):
    frames = episode["frames"]
    frame = frames[step]
    total_reward, pickups, deliveries = _score_so_far(episode, step)
    st.markdown(f"**{title}**")
    st.caption(blurb)
    catalog = _tiny_layout(episode["layout"])
    st.html(_image_html(
        render(episode["layout"], frame, frames[:step], steps, seconds, catalog=catalog),
        title,
        len(frame["agents"]),
    ))
    if catalog:
        shelf_ids = [
            code for shelf, code in zip(frame["shelves"], _shelf_codes(frames[0]))
            if _asked_for(shelf) and code
        ]
    else:
        shelf_ids = [
            f"({shelf['x']}, {shelf['y']})" for shelf in frame["shelves"] if _asked_for(shelf)
        ]
    reward, lifted, count = st.columns(3)
    reward.metric("Reward", _count_text(total_reward), border=True,
                  help="Total reward points earned by the robots so far.")
    lifted.metric("Pickups", pickups, border=True,
                  help="Times either robot lifted a shelf, counted through this step.")
    count.metric("Shelves delivered", deliveries, border=True,
                 help="Successful deliveries by the robots so far.")
    st.markdown("**Current requests**")
    st.caption(", ".join(shelf_ids) or "None")
    st.html(_robot_status(frame))
    with st.expander("Robot actions and positions"):
        st.caption(_frame_caption(frame))


def _frame_caption(frame):
    lines = []
    for index, agent in enumerate(frame["agents"]):
        lines.append(
            f"Robot {index + 1} is at column {agent['x']}, row {agent['y']}, "
            f"facing {DIRECTION_NAMES[agent['dir']]}, {_load_text(frame, agent)}."
        )
    if frame["actions"] is None:
        lines.append("This is the start of the episode.")
    else:
        action_text = ", ".join(
            f"robot {index + 1} {ACTION_NAMES[action].lower()}"
            for index, action in enumerate(frame["actions"])
        )
        lines.append(f"Last actions: {action_text}.")
    return " ".join(lines)


def _load_text(frame, agent):
    if not agent["carrying"]:
        return "not carrying"
    # A carried shelf is stored on its robot's cell.
    for shelf in frame["shelves"]:
        if (shelf["x"], shelf["y"]) == (agent["x"], agent["y"]):
            if _asked_for(shelf):
                return "carrying a requested shelf"
            return "carrying a shelf that is not requested"
    return "carrying a shelf"


def _asked_for(shelf):
    return bool(shelf["requested"] or shelf.get("highlight"))


def _score_so_far(episode, step):
    """Team reward, pickups, and deliveries from the start through this step."""
    total = 0.0
    pickups = 0
    deliveries = 0
    previous = episode["frames"][0]
    for frame in episode["frames"][1 : step + 1]:
        for reward in frame["rewards"] or ():
            total += float(reward)
            if reward > 0:
                deliveries += 1
        for before, after in zip(previous["agents"], frame["agents"]):
            if not before["carrying"] and after["carrying"]:
                pickups += 1
        previous = frame
    return total, pickups, deliveries


def _count_text(value):
    rounded = round(value)
    if abs(value - rounded) < 1e-6:
        return str(int(rounded))
    return f"{value:.2f}"


def _checkpoint(algorithm):
    """The policy played after training.

    Each algorithm uses the winning tuned run when that search has been
    saved. The file is the training seed with the highest validation
    return inside the selected trial. Without a tuned checkpoint, the
    grid uses the 100,000-step policy in results/official.
    """
    folder, filename = POLICY_FILES[algorithm]
    tuned = _tuned_checkpoint(algorithm, folder, filename)
    if tuned is not None:
        return tuned
    root = PROJECT_ROOT / "results" / "official" / folder
    for seed in SEEDS:
        path = root / f"seed_{seed}" / filename
        if path.is_file():
            return (
                seed,
                path,
                f"This grid plays the 100,000-step policy in results/official, training seed {seed}.",
            )
    return None


def _tuned_checkpoint(algorithm, folder, filename):
    """Winning trial and its best training seed, or None when that file is absent."""
    best_path = PROJECT_ROOT / "results" / "tuning" / folder / "best.json"
    if not best_path.is_file():
        return None
    try:
        selected = json.loads(best_path.read_text(encoding="utf-8"))
        trial = int(selected["trial"])
        per_seed = list(selected["per_seed"])
        winner = max(per_seed, key=_seed_rank)
        seed = int(winner["seed"])
    except (OSError, json.JSONDecodeError, TypeError, KeyError, ValueError):
        return None
    path = (
        PROJECT_ROOT / "results" / "tuning" / folder
        / f"trial_{trial:02d}" / f"seed_{seed}" / filename
    )
    if not path.is_file():
        return None
    score = f"{float(winner['team_return_mean']):.2f}".rstrip("0").rstrip(".")
    note = (
        f"This grid plays trial {trial}, training seed {seed}. "
        f"That run had the highest {algorithm} validation return, {score}."
    )
    return seed, path, note


def _seed_rank(item):
    """Same order as the search: higher return, then success, then tighter spread."""
    return (
        float(item["team_return_mean"]),
        float(item.get("success_rate") or 0.0),
        -float(item.get("team_return_std") or 0.0),
        -float(item.get("blocked_forward_rate") or 0.0),
        -int(item["seed"]),
    )


@st.cache_resource(show_spinner=False, max_entries=8)
def _load_agent(algorithm, path):
    """The greedy policy. Models stay in memory; episode frames do not.

    SARSA playback includes the stay correction, so this text is part of the
    cache key and a change here drops a policy loaded by an older class.
    """
    if algorithm == "Q-learning":
        from algorithms.QLEARNING.qlearning import QLearningAgent

        agent = QLearningAgent()
        agent.load(path)
        return agent
    if algorithm == "SARSA":
        from algorithms.SARSA.sarsa import SARSAAgent

        agent = SARSAAgent()
        agent.load(path)
        return agent
    if algorithm == "REINFORCE":
        from algorithms.REINFORCE.reinforce import load_agent

        return load_agent(path)
    if algorithm == "PPO":
        from algorithms.PPO.ppo import load_agent

        return load_agent(path)
    raise ValueError(f"unknown algorithm {algorithm}")


def _greedy_playback(agent, warehouse):
    """Saved greedy action, replaced while that robot is no longer making progress.

    A spin, a wait, a pace between two cells, or a block against the other
    robot follows the open path until the current shelf is picked up,
    delivered, or put down. The next shelf starts from the saved policy again.
    """
    guide = StuckRecovery()
    greedy = agent.act_greedy

    def choose(observations):
        return guide.correct(observations, greedy(observations), warehouse)

    return choose


def _untrained_agent(algorithm, seed):
    """A policy with no learned weights. Training starts from this agent."""
    if algorithm == "Q-learning":
        from algorithms.QLEARNING.qlearning import QLearningAgent

        return QLearningAgent(seed=int(seed))
    if algorithm == "SARSA":
        from algorithms.SARSA.sarsa import SARSAAgent

        return SARSAAgent(seed=int(seed))
    if algorithm == "REINFORCE":
        from algorithms.REINFORCE.reinforce import REINFORCEAgent

        return REINFORCEAgent()
    if algorithm == "PPO":
        from algorithms.PPO.ppo import PPOAgent

        return PPOAgent()
    raise ValueError(f"unknown algorithm {algorithm}")


@st.cache_data(show_spinner=False, max_entries=8)
def _opening_episode(seed, env_id=ENV_ID):
    """The starting grid only. The episode runs later, one step at a time."""
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module=r"gymnasium\.utils\.passive_env_checker",
    )
    env = make_warehouse(env_id=env_id)
    try:
        env.reset(seed=int(seed))
        warehouse = env.unwrapped
        return {"layout": _layout(warehouse), "frames": [_snapshot(warehouse, None)]}
    finally:
        env.close()


def _open_runners(algorithm, seed, weights_path, key, env_id=ENV_ID):
    before = _start_runner(algorithm, seed, weights_path, "before", env_id)
    try:
        after = _start_runner(algorithm, seed, weights_path, "after", env_id)
    except Exception:
        before.close()
        raise
    return {"key": key, "before": before, "after": after}


def _start_runner(algorithm, seed, weights_path, stage, env_id=ENV_ID):
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module=r"gymnasium\.utils\.passive_env_checker",
    )
    env = make_warehouse(env_id=env_id)
    observations, _info = env.reset(seed=int(seed))
    seed_action_rng(int(seed))
    warehouse = env.unwrapped
    agent = _untrained_agent(algorithm, seed) if stage == "before" else _load_agent(algorithm, weights_path)
    choose = _chooser(algorithm, agent, stage, warehouse)
    return _Runner(env, choose, observations, _layout(warehouse), [_snapshot(warehouse, None)])


def _chooser(algorithm, agent, stage, warehouse):
    """One action per robot on this layout.

    The saved networks were built for two robots. On the tiny warehouse the
    agent's own method is used, so that playback matches training. On a
    larger layout each robot is scored with the shared weights. A robot
    past the second gets an all-zero identity.
    """
    if int(warehouse.n_agents) == N_AGENTS:
        if stage == "before":
            return lambda observations: agent.choose_actions(observations)
        return _greedy_playback(agent, warehouse)
    from analysis.conditions import TransferPlayer

    player = TransferPlayer(
        POLICY_FILES[algorithm][0],
        agent,
        int(warehouse.grid_size[0]),
        int(warehouse.grid_size[1]),
    )
    player.reset()
    greedy = stage == "after"

    def choose(observations, player=player, warehouse=warehouse, greedy=greedy):
        return player(warehouse, observations, greedy=greedy)

    return choose


def _layout(warehouse):
    return {
        "rows": int(warehouse.grid_size[0]),
        "cols": int(warehouse.grid_size[1]),
        "highways": warehouse.highways.astype(bool).tolist(),
        "goals": [(int(x), int(y)) for x, y in warehouse.goals],
    }


class _Runner:
    """One warehouse kept open so play can advance a single step."""

    def __init__(self, env, choose, observations, layout, frames):
        self.env = env
        self.choose = choose
        self.observations = observations
        self.layout = layout
        self.frames = frames
        self.done = False

    def episode(self):
        return {"layout": self.layout, "frames": self.frames}

    def advance(self):
        if self.done:
            return
        warehouse = self.env.unwrapped
        attached = attach_task(warehouse, self.observations)
        actions = self.choose(attached)
        self.observations, rewards, terminated, truncated, _info = self.env.step(tuple(actions))
        self.frames.append(_snapshot(warehouse, actions, rewards))
        if terminated or truncated or len(self.frames) - 1 >= MAX_STEPS:
            self.done = True

    def close(self):
        self.env.close()


def _advance_runners(runners):
    runners["before"].advance()
    runners["after"].advance()


def _runners_finished(runners):
    return runners["before"].done and runners["after"].done


def _runner_length(runners):
    return min(len(runners["before"].frames), len(runners["after"].frames)) - 1


def _close_runners(runners):
    if not runners:
        return
    runners["before"].close()
    runners["after"].close()


@st.cache_data(show_spinner=False, max_entries=16)
def record_episode(algorithm, seed, weights_path, weights_mtime, stage):
    """One episode. Before training samples the untrained policy. After training is greedy."""
    del weights_mtime
    if stage not in ("before", "after"):
        raise ValueError(f"stage must be before or after, got {stage}")
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module=r"gymnasium\.utils\.passive_env_checker",
    )
    env = make_warehouse()
    try:
        observations, _info = env.reset(seed=int(seed))
        seed_action_rng(int(seed))
        warehouse = env.unwrapped
        layout = {
            "rows": int(warehouse.grid_size[0]),
            "cols": int(warehouse.grid_size[1]),
            "highways": warehouse.highways.astype(bool).tolist(),
            "goals": [(int(x), int(y)) for x, y in warehouse.goals],
        }
        frames = [_snapshot(warehouse, None)]
        if stage == "before":
            agent = _untrained_agent(algorithm, seed)
            choose = agent.choose_actions
        else:
            agent = _load_agent(algorithm, weights_path)
            choose = _greedy_playback(agent, warehouse)
        for _step in range(MAX_STEPS):
            attached = attach_task(warehouse, observations)
            actions = choose(attached)
            observations, rewards, terminated, truncated, _info = env.step(actions)
            frames.append(_snapshot(warehouse, actions, rewards))
            if terminated or truncated:
                break
        return {"layout": layout, "frames": frames}
    finally:
        env.close()


def _snapshot(warehouse, actions, rewards=None):
    requested = set(warehouse.request_queue)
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
            }
            for shelf in warehouse.shelfs
        ],
        "actions": None if actions is None else tuple(int(action) for action in actions),
        "rewards": None if rewards is None else tuple(float(reward) for reward in rewards),
    }


# The picture is HTML, so the browser itself can move the robots between two
# refreshes. Every part is one cell big, and --x and --y are its column and row.
STYLE = """
<style>
.wv-shell { padding: .85rem; border: 1px solid #dedcf0; border-radius: .65rem; background: #f2f0fb; }
.wv-coordinate-frame { position: relative; width: min(100%, max(30rem, calc(var(--c) * 2rem))); margin: auto;
  padding: 1.1rem 0 0 1.1rem; box-sizing: border-box; }
.wv-label { position: absolute; color: #514c67; font: 600 .64rem/1 ui-monospace, monospace; }
.wv-cols { position: absolute; top: 0; right: 0; left: 1.1rem; }
.wv-cols .wv-label { left: calc((var(--index) + .5) * 100% / var(--c)); transform: translateX(-50%); }
.wv-rows { position: absolute; top: 1.1rem; bottom: 0; left: 0; }
.wv-rows .wv-label { top: calc((var(--index) + .5) * 100% / var(--r)); transform: translateY(-50%); }
.wv { container-type: inline-size; position: relative; width: 100%; aspect-ratio: var(--c) / var(--r);
  overflow: hidden; border: 1px solid #c8c4da; border-radius: .55rem; background-color: #ebe9f5;
  background-image: linear-gradient(#d8d4e6 1px, transparent 1px),
    linear-gradient(90deg, #d8d4e6 1px, transparent 1px);
  background-size: calc(100% / var(--c)) calc(100% / var(--r)); }
.wv > * { position: absolute; box-sizing: border-box; width: calc(100% / var(--c)); height: calc(100% / var(--r));
  left: calc(var(--x) * 100% / var(--c)); top: calc(var(--y) * 100% / var(--r)); }
.wv > .floor { background: #dcd8ed55; }
.wv > .goal, .wv > .shelf { display: grid; place-items: center; border-radius: 16%; }
.wv > .goal { transform: scale(.78); background: #202b3e; color: white; border-top: .11rem solid #f0b844;
  box-shadow: 0 2px 2px #25203155; font: 800 calc(25cqw / var(--c))/1 system-ui; }
.wv > .shelf { background: #5144c9; border: 1px solid #675ee4; box-shadow: inset 0 -3px #352a9c; }
.wv > .shelf::before { content: ""; position: absolute; inset: 28% 13%; border-block: 1px solid #b4afff; }
.wv .parcel { position: absolute; inset: -1px; display: grid; place-items: center;
  border-radius: inherit; border: 1px solid #8b5319; outline: 1px dashed #087f78; outline-offset: 2px;
  opacity: var(--parcel); background: linear-gradient(90deg, transparent 40%, #fff1b1 40% 60%, transparent 60%),
    linear-gradient(155deg, #f5c065 65%, #ad6828 66%);
  box-shadow: inset 0 -3px #864b1855; }
.wv .parcel-label { padding: 8%; border-radius: 2px; color: white; background: #086760;
  font: 800 calc(29cqw / var(--c))/1 ui-monospace, monospace; }
.wv > .robot { z-index: 2; }
.wv > .robot > .body { position: absolute; inset: 13% 12%; border-radius: 23%;
  border: 1px solid #263345; background: linear-gradient(145deg, #ffffff45, transparent 60%), var(--k);
  box-shadow: inset 0 -3px #16223566, 0 2px 2px #20263866; }
.wv > .robot > .wheels { position: absolute; inset: 29% 4%; border-left: .14rem solid #202b3e;
  border-right: .14rem solid #202b3e; border-radius: 22%; }
.wv > .robot > .nose { position: absolute; left: 28%; right: 28%; top: 15%; height: 8%;
  border-radius: 4px; background: #fff7d4; box-shadow: 0 0 3px #fff4a4; }
.wv > .robot > .robot-label { position: absolute; inset: 0; display: grid; place-items: center;
  color: white; text-shadow: 0 1px 2px #202b3e; font: 800 calc(30cqw / var(--c))/1 system-ui; }
.wv > .plus { z-index: 4; display: grid; place-items: center; border-radius: 50%;
  background: #087f78; color: #fff; font: 700 calc(36cqw / var(--c))/1 system-ui; }
.wv-key, .wv-robots { display: flex; flex-wrap: wrap; gap: .45rem; color: #25243b; font-size: .75rem; }
.wv-key { padding: .6rem .75rem; background: #f2f0fb; border: 1px solid #dedcf0; border-radius: .6rem; }
.wv-key span, .wv-robots span { display: inline-flex; gap: .35rem; align-items: center; }
.wv-key i, .wv-robots i { width: .7rem; height: .7rem; border-radius: 25%; background: var(--swatch); }
.wv-robots span { flex: 1; justify-content: space-between; min-width: max-content; padding: .4rem .55rem;
  border-radius: .4rem; background: var(--tint); }
.wv-robots b { display: inline-flex; align-items: center; gap: .35rem; }
</style>
"""
LEGEND = STYLE + (
    '<div class="wv-key">'
    '<span><i style="--swatch:#b9470f"></i>Robot 1</span>'
    '<span><i style="--swatch:#205ab7"></i>Robot 2</span>'
    '<span><i style="--swatch:#f5c065"></i>Gold parcel · requested shelf</span>'
    '<span><i style="--swatch:#5144c9"></i>Purple · storage shelf</span>'
    '<span><i style="--swatch:#202b3e"></i>GOAL · delivery dock</span>'
    '<span>Light bar shows facing direction</span></div>'
)


@st.cache_data(show_spinner=False)
def shelf_codes_by_cell():
    return {(row["column"], row["row"]): row["code"] for row in read_shelves()}


def _shelf_codes(opening_frame):
    codes = shelf_codes_by_cell()
    return [codes.get((shelf["x"], shelf["y"]), "") for shelf in opening_frame["shelves"]]


def _legend(agent_count):
    robots = "".join(
        f'<span><i style="--swatch:{ROBOT_COLORS[index]}"></i>Robot {index + 1}</span>'
        for index in range(agent_count)
    )
    return STYLE + (
        '<div class="wv-key">'
        f"{robots}"
        '<span><i style="--swatch:#f5c065"></i>Gold parcel · requested shelf</span>'
        '<span><i style="--swatch:#5144c9"></i>Purple · storage shelf</span>'
        '<span><i style="--swatch:#202b3e"></i>GOAL · delivery dock</span>'
        "<span>Light bar shows facing direction</span></div>"
    )


def _robot_status(frame):
    badges = []
    for index, agent in enumerate(frame["agents"]):
        direction = DIRECTION_NAMES[agent["dir"]]
        load = " · Carrying" if agent["carrying"] else ""
        badges.append(
            f'<span style="--swatch:{ROBOT_COLORS[index]};--tint:{ROBOT_TINTS[index]}">'
            f'<b><i></i>Robot {index + 1}</b>{agent["x"]}, {agent["y"]} · {direction}{load}</span>'
        )
    return f'{STYLE}<div class="wv-robots">{"".join(badges)}</div>'


def _image_html(drawing, title, robots=2):
    if robots == 2:
        described = "robot 1 in orange and robot 2 in blue"
    else:
        described = f"{robots} robots"
    label = escape(f"{title}: warehouse grid with {described}")
    return f'{STYLE}<div role="img" aria-label="{label}">{drawing}</div>'


def _tiny_layout(layout):
    return int(layout["rows"]) == GRID_ROWS and int(layout["cols"]) == GRID_COLS


def render(layout, frame, before=(), steps=0, seconds=0.0, *, target_code=None, catalog=True):
    """The grid as HTML: floor, goals, shelves, and both robots.

    before holds every earlier frame of the episode, oldest first. With
    steps above 0 the picture starts that many steps back and plays forward
    to frame, taking that many seconds for each step. Otherwise it is still.
    """
    steps = min(int(steps), len(before)) if seconds > 0 else 0
    # A +1 stays over its goal for this many steps after the delivery.
    linger = max(2, round(0.8 / seconds)) if steps else 2
    recent = [*before[max(0, len(before) - steps - linger) :], frame]
    start = len(recent) - 1 - steps
    played = recent[start:]
    rules = []
    parts = []

    def add(kind, x, y, looks, inner="", fixed=""):
        rule, style = _motion(looks, seconds)
        if rule:
            rules.append(rule)
        parts.append(f'<div class="{kind}" style="--x:{x};--y:{y};{fixed}{style}">{inner}</div>')

    for y, row in enumerate(layout["highways"]):
        for x, aisle in enumerate(row):
            if not aisle:
                add("floor", x, y, [""])
    for x, y in layout["goals"]:
        add("goal", x, y, [""], "GOAL")

    for index, robot in enumerate(frame["agents"]):
        path = [earlier["agents"][index] for earlier in played]
        angles = _angles([point["dir"] for point in path])
        label_rule, label_style = _motion([f"transform:rotate({-angle}deg)" for angle in angles], seconds)
        if label_rule:
            rules.append(label_rule)
        add(
            "robot",
            robot["x"],
            robot["y"],
            [
                f"transform:translate({(point['x'] - robot['x']) * 100}%,{(point['y'] - robot['y']) * 100}%) "
                f"rotate({angle}deg)"
                for point, angle in zip(path, angles)
            ],
            '<div class="wheels"></div><div class="body"></div><div class="nose"></div>'
            f'<div class="robot-label" style="{label_style}">R{index + 1}</div>',
            f"--k:{ROBOT_COLORS[index]};",
        )

    # Shelves come after the robots, so a shelf stays in view while it is lifted or put down.
    loaded = [{(robot["x"], robot["y"]) for robot in earlier["agents"] if robot["carrying"]} for earlier in played]
    opening = before[0] if before else frame
    codes = _shelf_codes(opening) if target_code is None and catalog else None
    for index, shelf in enumerate(frame["shelves"]):
        stored = shelf.get("code") or ""
        if stored:
            code = stored
        elif codes is not None:
            code = codes[index]
        else:
            code = target_code if shelf.get("highlight") else ""
        parcel_label = f'<span class="parcel-label">{escape(code)}</span>' if code else ""
        path = [earlier["shelves"][index] for earlier in played]
        add(
            "shelf",
            shelf["x"],
            shelf["y"],
            [
                _shelf_look(
                    point["x"] - shelf["x"],
                    point["y"] - shelf["y"],
                    (point["x"], point["y"]) in cells,
                    _asked_for(point),
                )
                for point, cells in zip(path, loaded)
            ],
            f'<div class="parcel">{parcel_label}</div>',
        )

    for index, earlier in enumerate(recent):
        ages = range(start - index, len(recent) - index)
        for robot, reward in zip(earlier["agents"], earlier["rewards"] or ()):
            if reward > 0 and any(0 <= age < linger for age in ages):
                add("plus", robot["x"], robot["y"], [_plus_look(age, linger) for age in ages], "+1")

    keyframes = f"<style>{''.join(rules)}</style>" if rules else ""
    cols, rows = layout["cols"], layout["rows"]
    col_labels = "".join(f'<span class="wv-label" style="--index:{i}">{i}</span>' for i in range(cols))
    row_labels = "".join(f'<span class="wv-label" style="--index:{i}">{i}</span>' for i in range(rows))
    # data-step lets the browser restart motion on each refresh.
    return (
        f'{keyframes}<div class="wv-shell"><div class="wv-coordinate-frame" style="--c:{cols};--r:{rows}">'
        f'<div class="wv-cols">{col_labels}</div><div class="wv-rows">{row_labels}</div>'
        f'<div class="wv" data-step="{len(before)}">{"".join(parts)}</div></div></div>'
    )


def _shelf_look(dx, dy, carried, asked_for):
    """Keep a carried shelf above its robot and reveal the parcel for an active request."""
    size, depth = (.55, 3) if carried else (.72, 1)
    parcel = int(asked_for)
    return (
        f"transform:translate({dx * 100}%,{dy * 100}%) scale({size});"
        f"z-index:{depth};--parcel:{parcel}"
    )


def _plus_look(age, linger):
    """CSS for a +1: it grows in on the delivery step, then rises and fades."""
    if age < 0:
        return "opacity:0;transform:translateY(-75%) scale(.2)"
    share = min(age / linger, 1.0)
    return f"opacity:{1 - share:g};transform:translateY({-75 - 45 * share:g}%) scale(.7)"


def _angles(directions):
    """Degrees for each facing, counted so that every turn goes the short way round."""
    angles = [DIRECTION_ANGLES[directions[0]]]
    for direction in directions[1:]:
        turn = (DIRECTION_ANGLES[direction] - angles[-1] + 180) % 360 - 180
        angles.append(angles[-1] + turn)
    return angles


def _motion(looks, seconds):
    """Turn one look per step into CSS: the @keyframes rule, if anything changes, and the style.

    The style ends on the last look. A rule is named after its own text, so
    the two grids on the page can share one but never pick up each other's.
    """
    last = looks[-1]
    if all(look == last for look in looks):
        return "", last
    span = len(looks) - 1
    stops = "".join(f"{100 * index / span:g}%{{{look}}}" for index, look in enumerate(looks))
    name = f"wv{hash(stops) & 0xFFFFFFFF:x}"
    return f"@keyframes {name}{{{stops}}}", f"{last};animation:{name} {seconds * span:g}s linear both"
