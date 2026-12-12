"""Ask which robots should carry which shelf IDs, then play a saved policy."""

import time

import streamlit as st

from app_pages.shelf_grid import shelf_click_grid
from app_pages.warehouse_view import (
    ALGORITHMS,
    LEGEND,
    PLAYBACK,
    SEND_PAUSE,
    SPEEDS,
    _checkpoint,
    _count_text,
    _frame_caption,
    _image_html,
    _load_agent,
    _opening_episode,
    _outside_sensor,
    _refresh,
    _robot_status,
    _score_so_far,
    _shelf_codes,
    record_episode,
    render,
    sensor_note,
)
from environment.config import MAX_STEPS
from shared.chosen_shelf import play_shelf_plan
from shared.shelf_catalog import read_shelves

MAX_SHELVES_PER_ROBOT = 10


def show_shelf_request():
    """Whether to request, which robot carries how many shelves, then playback."""
    st.session_state.setdefault("shelf_submitted", False)
    st.session_state.setdefault("shelf_step", 0)
    st.session_state.setdefault("shelf_playing", False)
    st.session_state.setdefault("shelf_request_error", "")
    st.session_state.setdefault("shelf_request_choice", "No")
    st.session_state.setdefault("shelf_choice_1", [])
    st.session_state.setdefault("shelf_choice_2", [])
    st.session_state.setdefault("shelf_choice_version", 0)
    st.session_state.setdefault("shelf_assignments", None)
    st.session_state.setdefault("shelf_speed", "Normal")
    st.session_state.setdefault("shelf_episode_seed", 0)
    if st.session_state.get("shelf_algorithm") not in ALGORITHMS:
        st.session_state["shelf_algorithm"] = ALGORITHMS[0]

    catalog = _catalog()
    requesting = st.session_state["shelf_request_choice"] == "Yes"

    with st.container(border=True):
        algorithm_col, speed_col, seed_col = st.columns([4, 2, 1.5])
        with algorithm_col:
            st.segmented_control(
                "Algorithm", ALGORITHMS, required=True, key="shelf_algorithm",
                width="stretch", on_change=_reset_algorithm_settings,
            )
        with speed_col:
            st.segmented_control(
                "Playback speed", SPEEDS, key="shelf_speed", width="stretch",
                help="Changes how fast the replay runs on screen.",
            )
        with seed_col:
            st.number_input(
                "Episode seed", min_value=0, max_value=99, key="shelf_episode_seed",
                on_change=_reset_playback,
                help=(
                    "Places the two robots. The shelf IDs do not change with the seed."
                    if requesting
                    else "Places the two robots and draws the random shelf requests."
                ),
            )

    st.html(LEGEND)
    picker, arena = st.columns(2, border=True)
    with picker, st.container(border=True):
        st.markdown("**Target shelf request**")
        st.segmented_control(
            "Do you want to request shelves?",
            ["No", "Yes"],
            key="shelf_request_choice",
            required=True,
            width="stretch",
            on_change=_request_choice_changed,
        )
        if st.session_state["shelf_request_choice"] == "Yes":
            _request_form(catalog)
            st.caption(
                "Click a shelf in the delivery arena. A second click removes it. "
                "A bright turquoise line is robot 1. A bright yellow line is robot 2. "
                "A pink dashed line means that robot cannot see the shelf."
            )
        else:
            st.caption("The warehouse chooses the shelves, and both robots can move.")
        with st.expander("Shelf IDs on this grid"):
            st.dataframe(
                [
                    {"Shelf ID": row["code"], "Column": row["column"], "Row": row["row"]}
                    for row in catalog
                ],
                hide_index=True, width="stretch",
            )

    if st.session_state["shelf_request_choice"] != "Yes":
        _play_random(picker, arena)
        return

    if not st.session_state["shelf_submitted"]:
        _arena(arena, _preview_episode(int(st.session_state["shelf_episode_seed"])))
        return

    assignments = tuple(tuple(group) for group in st.session_state["shelf_assignments"])
    episode_seed = int(st.session_state["shelf_episode_seed"])
    algorithm = st.session_state["shelf_algorithm"]
    checkpoint = _checkpoint(algorithm)
    if checkpoint is None:
        st.info(f"{algorithm} has no saved policy for this request.")
        return
    _, weights_path, _ = checkpoint
    try:
        episode = _record_request_replay(
            assignments, episode_seed, algorithm, str(weights_path), weights_path.stat().st_mtime_ns,
        )
    except ValueError as exc:
        st.error(str(exc))
        return
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        st.error(f"{algorithm} needs PyTorch in the environment that runs this app.")
        return

    with picker, st.container(border=True):
        _outcome(episode, episode_seed)
    _arena(arena, episode)


def _request_choice_changed():
    st.session_state["shelf_submitted"] = False
    st.session_state["shelf_assignments"] = None
    st.session_state["shelf_request_error"] = ""
    _reset_playback()


def _clear_request():
    st.session_state["shelf_submitted"] = False
    st.session_state["shelf_assignments"] = None
    st.session_state["shelf_request_error"] = ""
    _reset_playback()


def _reset_algorithm_settings():
    st.session_state["shelf_speed"] = "Normal"
    st.session_state["shelf_episode_seed"] = 0
    st.session_state["shelf_request_choice"] = "No"
    st.session_state["shelf_which_robot"] = "Robot 1"
    st.session_state["shelf_choice_1"] = []
    st.session_state["shelf_choice_2"] = []
    st.session_state["shelf_choice_version"] = int(st.session_state.get("shelf_choice_version", 0)) + 1
    _clear_request()


def _robot_choice():
    """The robot that receives a shelf click. An empty control means robot 1."""
    which = st.session_state.get("shelf_which_robot")
    if which in ("Robot 1", "Robot 2", "Both"):
        return which
    return "Robot 1"


def _choice_list(index):
    return [str(code) for code in st.session_state.get(f"shelf_choice_{index}", ())]


def _picks():
    chosen = {}
    for index in (1, 2):
        for code in _choice_list(index):
            chosen[code] = index - 1
    return chosen


def _remember_dropdown(index, widget_key):
    """The shelf-ID list and the grid share one request list."""
    st.session_state[f"shelf_choice_{index}"] = [
        str(code) for code in st.session_state.get(widget_key, ())
    ]
    _clear_request()


def _toggle_shelf():
    """Add or remove the shelf that was clicked on the grid."""
    state = st.session_state.get("shelf_grid", {})
    token = state.get("shelf") if isinstance(state, dict) else None
    if not token or token == st.session_state.get("shelf_click_token"):
        return
    st.session_state["shelf_click_token"] = token
    code = str(token).split("|", 1)[0]
    if not code:
        return
    which = _robot_choice()
    index = 2 if which == "Robot 2" else 1
    other = 1 if index == 2 else 2
    chosen = _choice_list(index)
    st.session_state[f"shelf_choice_{other}"] = [
        item for item in _choice_list(other) if item != code
    ]
    if code in chosen:
        st.session_state[f"shelf_choice_{index}"] = [item for item in chosen if item != code]
        st.session_state["shelf_request_error"] = ""
    elif len(chosen) >= MAX_SHELVES_PER_ROBOT:
        st.session_state["shelf_request_error"] = (
            f"Robot {index} can request up to {MAX_SHELVES_PER_ROBOT} shelves. "
            "Remove a shelf to add another."
        )
        return
    else:
        st.session_state[f"shelf_choice_{index}"] = [*chosen, code]
        st.session_state["shelf_request_error"] = ""
    st.session_state["shelf_choice_version"] = int(st.session_state.get("shelf_choice_version", 0)) + 1
    st.session_state["shelf_submitted"] = False
    st.session_state["shelf_assignments"] = None
    _reset_playback()


def _play_request():
    which = _robot_choice()
    active = (which != "Robot 2", which != "Robot 1")
    _submit_plan(active)
    if st.session_state.get("shelf_submitted"):
        st.session_state["shelf_playing"] = True


def _preview_episode(seed):
    """The opening layout, before Play records a request."""
    opening = _opening_episode(int(seed))
    source = opening["frames"][0]
    frame = {
        "agents": [dict(agent) for agent in source["agents"]],
        "shelves": [{**shelf, "requested": False} for shelf in source["shelves"]],
        "actions": None,
        "rewards": None,
    }
    return {"layout": opening["layout"], "frames": [frame]}


def _hidden_picks(frame, picks, opening=None):
    codes = _shelf_codes(opening or frame)
    notes = []
    for index, shelf in enumerate(frame["shelves"]):
        code = codes[index] if index < len(codes) else ""
        owner = picks.get(code)
        if owner is None or not _outside_sensor(frame["agents"][owner], shelf):
            continue
        notes.append(f"{code} is outside robot {owner + 1}'s sensor")
    if not notes:
        return ""
    return ". ".join(notes) + "."


def _pick_sentence(picks):
    groups = [[], []]
    for code, owner in picks.items():
        groups[owner].append(code)
    parts = []
    for index, group in enumerate(groups):
        if group:
            parts.append(f"Robot {index + 1}: {', '.join(group)}")
    return " ".join(parts) if parts else "No shelves chosen yet."


def _request_form(catalog):
    """Choose the shelves for each active robot."""
    which = st.segmented_control(
        "Which robot should do the transport?",
        ["Robot 1", "Robot 2", "Both"],
        key="shelf_which_robot",
        default="Robot 1",
        required=True,
        width="stretch",
        on_change=_clear_request,
    )
    if which not in ("Robot 1", "Robot 2", "Both"):
        which = "Robot 1"
    options = [row["code"] for row in catalog]
    active = (which != "Robot 2", which != "Robot 1")
    version = int(st.session_state.get("shelf_choice_version", 0))
    for index, enabled in enumerate(active, start=1):
        if enabled:
            widget_key = f"shelf_selection_{index}_{version}"
            st.multiselect(
                f"Robot {index} shelf IDs",
                options,
                key=widget_key,
                default=_choice_list(index),
                placeholder="Search or select shelf IDs",
                help=f"Select up to {MAX_SHELVES_PER_ROBOT} shelves for this robot.",
                on_change=_remember_dropdown,
                args=(index, widget_key),
            )

    st.button(
        "Request shelves",
        type="primary",
        icon=":material/inventory_2:",
        width="stretch",
        on_click=_play_request,
        key="shelf_submit",
    )
    if st.session_state["shelf_request_error"]:
        st.error(st.session_state["shelf_request_error"])


def _submit_plan(active):
    """Check the shelf IDs for each active robot and store them for playback.

    Playback then uses the saved policy: the best tuned checkpoint when
    results/tuning has one, otherwise the default in results/official.
    """
    chosen = tuple(
        tuple(_choice_list(index)) if enabled else ()
        for index, enabled in enumerate(active, start=1)
    )
    for index, group in enumerate(chosen, start=1):
        if len(group) > MAX_SHELVES_PER_ROBOT:
            st.session_state["shelf_request_error"] = (
                f"Robot {index} can request up to {MAX_SHELVES_PER_ROBOT} shelves. "
                "Remove shelves to continue."
            )
            return
    if any(enabled and not group for enabled, group in zip(active, chosen)):
        st.session_state["shelf_request_error"] = "Select at least one shelf for each active robot."
        return
    if set(chosen[0]).intersection(chosen[1]):
        st.session_state["shelf_request_error"] = "Each shelf ID can only be given to one robot."
        return
    st.session_state["shelf_request_error"] = ""
    st.session_state["shelf_assignments"] = chosen
    st.session_state["shelf_submitted"] = True
    _reset_playback()


@st.cache_data(show_spinner=False, max_entries=2)
def _catalog():
    return read_shelves()


@st.cache_data(show_spinner=False, max_entries=16)
def _record_request_replay(assignments, seed, algorithm, weights_path, weights_mtime):
    # The modification time is part of the replay cache key.
    agent = _load_agent(algorithm, weights_path)
    return play_shelf_plan(agent.act_greedy, assignments, seed)


def _outcome(episode, episode_seed, policy_note=None):
    """Deliveries, steps, and warehouse reward for this replay of the saved policy.

    The policy is the best tuned checkpoint in results/tuning when that
    search is saved, and otherwise the default run in results/official.
    """
    assignments = episode.get("assignments")
    if assignments is None:
        frames = episode["frames"]
        steps = len(frames) - 1
        reward, pickups, delivered_count = _score_so_far(episode, steps)
        requested_count = delivered_count + sum(shelf["requested"] for shelf in frames[-1]["shelves"])
        delivered_by_robot = [0] * len(frames[0]["agents"])
        for frame in frames[1:]:
            for index, amount in enumerate(frame["rewards"]):
                delivered_by_robot[index] += int(amount > 0)
        status = "Episode complete"
    else:
        steps = episode["steps"]
        reward = episode["reward"]
        requested_count = episode["requested_count"]
        delivered_count = episode["delivered_count"]
        delivered_by_robot = episode["delivered_by_robot"]
        status = "Finished" if episode["delivered"] else "Not finished"

    st.markdown("**Final result for this attempt**")
    left, right = st.columns(2)
    left.metric("Shelves requested", requested_count, border=True)
    right.metric("Shelves delivered", delivered_count, border=True)
    for index, (column, delivered) in enumerate(zip((left, right), delivered_by_robot)):
        value = delivered if assignments is None else f"{delivered} of {len(assignments[index])}"
        column.metric(f"Robot {index + 1} delivered", value, border=True)
    left.metric("Result", status, border=True)
    right.metric("Steps", steps, border=True)
    left.metric("Reward", _count_text(reward), border=True)
    if assignments is None:
        right.metric("Pickups", pickups, border=True)
        st.caption("The warehouse adds a new random request after each delivery.")
    else:
        st.caption(_assignment_sentence(episode))
        st.caption(
            "The picture keeps going until every shelf has been returned to storage. "
            "The reward above is the warehouse delivery score only. "
            "The extra bonuses that guide a robot to the shelf, the goal, and back to storage "
            "are used in training, not added here. "
            f"Simulation runtime {_seconds(episode['seconds'])}."
        )
    st.caption(
        "The saved policy drives the robots. A robot that stalls follows an open path."
    )
    with st.expander("Run details"):
        st.caption(f"Episode seed {episode_seed} · Step limit {MAX_STEPS}")
        if policy_note:
            st.caption(policy_note)


def _assignment_sentence(episode):
    labels = ("Robot 1", "Robot 2")
    parts = []
    for robot, codes in enumerate(episode["assignments"]):
        if not codes:
            parts.append(f"{labels[robot]} stays in place")
        elif len(codes) == 1:
            parts.append(f"{labels[robot]} carries {codes[0]}")
        else:
            parts.append(f"{labels[robot]} carries {', '.join(codes)}")
    return ". ".join(parts) + "."


def _seconds(value):
    return f"{float(value):.2f} s"


def _reset_playback():
    st.session_state["shelf_step"] = 0
    st.session_state["shelf_playing"] = False


def _play(length):
    if int(st.session_state.get("shelf_step", 0)) >= length:
        st.session_state["shelf_step"] = 0
    st.session_state["shelf_playing"] = True


def _pause():
    st.session_state["shelf_playing"] = False


def _step_once(length):
    st.session_state["shelf_playing"] = False
    st.session_state["shelf_step"] = min(int(st.session_state.get("shelf_step", 0)) + 1, length)


def _tick(episode, speed):
    seconds, steps = PLAYBACK[speed]
    length = len(episode["frames"]) - 1
    step = int(st.session_state.get("shelf_step", 0))
    nxt = min(step + steps, length)
    st.session_state["shelf_step"] = nxt
    _draw(episode, nxt - step, seconds)
    time.sleep(SEND_PAUSE)
    if nxt == step:
        # Nothing was left to play: the refresh before this one showed the last steps.
        st.session_state["shelf_playing"] = False
        st.rerun()


@st.fragment(run_every=_refresh("Slow"))
def _playing_slow(episode):
    _tick(episode, "Slow")


@st.fragment(run_every=_refresh("Normal"))
def _playing_normal(episode):
    _tick(episode, "Normal")


@st.fragment(run_every=_refresh("Fast"))
def _playing_fast(episode):
    _tick(episode, "Fast")


def _players():
    return {"Slow": _playing_slow, "Normal": _playing_normal, "Fast": _playing_fast}


def _paused(episode):
    _draw(episode)


def _arena(arena, episode):
    """Playback controls and the delivery grid for this shelf request or random episode."""
    length = len(episode["frames"]) - 1
    st.session_state["shelf_step"] = min(int(st.session_state["shelf_step"]), length)
    playing = st.session_state["shelf_playing"]
    step_now = int(st.session_state["shelf_step"])
    with arena:
        choosing = (
            st.session_state.get("shelf_request_choice") == "Yes"
            and not st.session_state.get("shelf_submitted")
        )
        with st.container(horizontal=True):
            st.button(
                "Play",
                type="primary",
                icon=":material/play_arrow:",
                disabled=playing or (choosing and not _picks()),
                on_click=_play_request if choosing else _play,
                args=() if choosing else (length,),
                key="shelf_play",
            )
            st.button(
                "Pause",
                icon=":material/pause:",
                disabled=not playing,
                on_click=_pause,
                key="shelf_pause",
            )
            st.button(
                "Reset",
                icon=":material/replay:",
                disabled=step_now == 0 and not playing,
                on_click=_reset_playback,
                key="shelf_reset",
            )
            st.button(
                "Step",
                icon=":material/skip_next:",
                on_click=_step_once,
                args=(length,),
                key="shelf_step_button",
            )
        if st.session_state["shelf_playing"]:
            _players()[st.session_state["shelf_speed"]](episode)
        else:
            _paused(episode)


def _play_random(picker, arena):
    """Trained robots on the warehouse's own random shelf requests."""
    algorithm = st.session_state["shelf_algorithm"]
    checkpoint = _checkpoint(algorithm)
    if checkpoint is None:
        st.info(
            f"{algorithm} has no saved 100,000-step policy, so this request cannot play.",
            icon=":material/info:",
        )
        return
    _, weights_path, policy_note = checkpoint
    episode_seed = int(st.session_state["shelf_episode_seed"])
    try:
        episode = record_episode(
            algorithm, episode_seed, str(weights_path), weights_path.stat().st_mtime_ns, "after",
        )
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        st.error(f"{algorithm} needs PyTorch in the environment that runs this app.")
        return
    with picker, st.container(border=True):
        _outcome(episode, episode_seed, policy_note)
    _arena(arena, episode)


def _draw(episode, steps=0, seconds=0.0):
    """Current frame of the delivery grid for chosen shelf IDs or the warehouse's random requests."""
    length = len(episode["frames"]) - 1
    st.slider("Replay step", min_value=0, max_value=max(length, 1), key="shelf_step")
    step = min(int(st.session_state["shelf_step"]), length)
    frame = episode["frames"][step]
    _, pickups, deliveries = _score_so_far(episode, step)
    requested = episode.get("shelves")
    if requested:
        names = ", ".join(shelf["code"] for shelf in requested)
        caption = (
            f"Requested shelves: {names}. Each robot collects its shelf, transports it to a workstation, "
            f"and returns it to storage. The run finishes when every shelf is back. "
            f"Step {step} of {length}. Pickups so far: {pickups}. Deliveries so far: {deliveries}."
        )
        title = names
    else:
        names = None
        caption = (
            "Random shelf requests. The saved policy plays, and a robot that stalls follows the open path. "
            f"Step {step} of {length}. Pickups so far: {pickups}. Deliveries so far: {deliveries}."
        )
        title = "Random requests"
    clickable = st.session_state.get("shelf_request_choice") == "Yes"
    picks = _picks() if clickable else None
    if clickable and not requested:
        which = _robot_choice()
        target = "robot 2" if which == "Robot 2" else "robot 1"
        if which == "Both":
            caption = (
                "Click a shelf in this grid to give it to robot 1. A second click removes it. "
                "Add robot 2's shelves from the list, then press Play."
            )
        else:
            caption = (
                f"Click a shelf in this grid to give it to {target}. A second click removes it. "
                "A bright line marks each chosen shelf. Press Play to run the request."
            )
        title = "Delivery arena"
    st.markdown("**Delivery arena**")
    st.caption(caption)
    drawing = render(
        episode["layout"], frame, episode["frames"][:step], steps, seconds, picks=picks,
    )
    if requested or clickable:
        drawing = f'<div style="--wv-grid-width: 42rem">{drawing}</div>'
    picture = _image_html(drawing, title)
    if clickable:
        shelf_click_grid(picture, key="shelf_grid", on_shelf_change=_toggle_shelf)
        if picks:
            st.caption(_pick_sentence(picks))
        hidden = _hidden_picks(frame, picks, episode["frames"][0])
        if hidden:
            st.caption(hidden)
    else:
        st.html(picture)
    st.caption(sensor_note(frame, episode["frames"][0]))
    st.html(_robot_status(frame))
    with st.expander("Robot actions and positions"):
        st.caption(_frame_caption(frame))
