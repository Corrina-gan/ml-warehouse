"""Ask which robots should carry which shelf IDs, then play a saved policy."""

import time

import streamlit as st

from app_pages.results_data import best_saved_policy, build_report
from app_pages.warehouse_view import (
    LEGEND,
    PLAYBACK,
    SEND_PAUSE,
    SPEEDS,
    _checkpoint,
    _count_text,
    _frame_caption,
    _image_html,
    _refresh,
    _robot_status,
    _score_so_far,
    record_episode,
    render,
)
from environment.config import MAX_STEPS, NOOP
from shared.chosen_shelf import play_shelf_plan
from shared.shelf_catalog import parse_shelf_code, read_shelves, shelf_code

CHOICES = ("Best", "Q-learning", "SARSA", "REINFORCE", "PPO")


def show_shelf_request():
    """Whether to request, which robot carries how many shelves, then playback."""
    st.session_state.setdefault("shelf_submitted", False)
    st.session_state.setdefault("shelf_step", 0)
    st.session_state.setdefault("shelf_playing", False)
    st.session_state.setdefault("shelf_request_error", "")
    st.session_state.setdefault("shelf_request_choice", "No")
    st.session_state.setdefault("shelf_assignments", None)

    catalog = _catalog()
    requesting = st.session_state["shelf_request_choice"] == "Yes"

    with st.container(border=True):
        algorithm_col, speed_col, seed_col = st.columns([4, 2, 1.5])
        with algorithm_col:
            st.segmented_control(
                "Algorithm", CHOICES, default="Best", key="shelf_algorithm",
                width="stretch", on_change=_reset_playback,
            )
        with speed_col:
            st.segmented_control(
                "Playback speed", SPEEDS, default="Normal", key="shelf_speed", width="stretch",
                help="Changes how fast the replay runs on screen.",
            )
        with seed_col:
            st.number_input(
                "Episode seed", min_value=0, max_value=99, value=0, key="shelf_episode_seed",
                on_change=_reset_playback,
                help=(
                    "Places the two robots. The shelf IDs do not change with the seed."
                    if requesting
                    else "Places the two robots and draws the random shelf requests."
                ),
            )

    st.html(LEGEND)
    picker, arena = st.columns([2, 3])
    with picker, st.container(border=True):
        st.markdown("**Target shelf request**")
        st.segmented_control(
            "Do you want to request shelves?",
            ["No", "Yes"],
            key="shelf_request_choice",
            default="No",
            width="stretch",
            on_change=_request_choice_changed,
        )
        if st.session_state["shelf_request_choice"] == "Yes":
            _request_form(catalog)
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
        with arena, st.container(border=True):
            st.markdown("**Delivery arena**")
            st.info(
                "Choose the shelf IDs, then click Request these shelves. Press Play to watch.",
                icon=":material/info:",
            )
        return

    assignments = tuple(tuple(group) for group in st.session_state["shelf_assignments"])
    episode_seed = int(st.session_state["shelf_episode_seed"])
    try:
        episode = _record(assignments, episode_seed)
    except ValueError as exc:
        st.error(str(exc))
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


def _request_form(catalog):
    """Robot, shelf count, and the pill picker, all in the request box."""
    shelf_count = len(catalog)
    which = st.segmented_control(
        "Which robot should do the transport?",
        ["Robot 1", "Robot 2", "Both"],
        default="Robot 1",
        key="shelf_which_robot",
        required=True,
        width="stretch",
        on_change=_clear_request,
    )
    if which == "Robot 2":
        st.number_input(
            "How many shelves should robot 2 carry?",
            min_value=1, max_value=shelf_count, value=1, step=1, key="shelf_count_2",
            on_change=_clear_request,
        )
        st.caption("Robot 1 stays where it is.")
        counts = (0, int(st.session_state["shelf_count_2"]))
    elif which == "Both":
        st.number_input(
            "How many shelves should robot 1 carry?",
            min_value=1, max_value=shelf_count, value=1, step=1, key="shelf_count_1",
            on_change=_clear_request,
        )
        st.number_input(
            "How many shelves should robot 2 carry?",
            min_value=1, max_value=shelf_count, value=1, step=1, key="shelf_count_2",
            on_change=_clear_request,
        )
        st.caption("Choose a different shelf ID for each robot.")
        counts = (int(st.session_state["shelf_count_1"]), int(st.session_state["shelf_count_2"]))
    else:
        st.number_input(
            "How many shelves should robot 1 carry?",
            min_value=1, max_value=shelf_count, value=1, step=1, key="shelf_count_1",
            on_change=_clear_request,
        )
        st.caption("Robot 2 stays where it is. Robot 1 can carry more than one shelf ID.")
        counts = (int(st.session_state["shelf_count_1"]), 0)
    if sum(counts) > shelf_count:
        st.error(f"The two robots together can request at most {shelf_count} different shelves.")
        return
    _shelf_pickers(catalog, counts)


def _shelf_pickers(catalog, counts):
    """The same shelf grid as before, once for every shelf a robot will carry."""
    by_code = {row["code"]: row for row in catalog}
    options = [row["code"] for row in catalog]
    valid_ids = {row["id"] for row in catalog}
    last_code = catalog[-1]["code"] if catalog else "S000"
    labels = ("Robot 1", "Robot 2")
    slot = 0
    st.caption("Select or type a shelf ID, then click Request these shelves.")
    for robot, count in enumerate(counts):
        if count == 0:
            continue
        st.markdown(f"**{labels[robot]}**")
        for index in range(count):
            text_key = f"shelf_text_{robot}_{index}"
            pill_key = f"shelf_pills_{robot}_{index}"
            if text_key not in st.session_state:
                st.session_state[text_key] = catalog[slot]["code"]
            if pill_key not in st.session_state:
                st.session_state[pill_key] = _accepted_code(st.session_state[text_key], valid_ids)
            if count > 1:
                st.caption(f"Shelf {index + 1}")
            st.pills(
                f"Pick a shelf for {labels[robot]} {index + 1}",
                options,
                key=pill_key,
                selection_mode="single",
                label_visibility="collapsed",
                on_change=_pick_slot,
                args=(robot, index),
            )
            entered = st.text_input(
                "Shelf ID",
                key=text_key,
                placeholder="S001",
                on_change=_sync_slot,
                args=(robot, index, valid_ids),
                help=f"IDs on this grid run from S001 to {last_code}. S001, s001, and 1 are the same shelf.",
            )
            selected_code = _accepted_code(entered, valid_ids)
            selected = by_code.get(selected_code)
            if selected:
                st.caption(f"{selected_code} · Column {selected['column']}, row {selected['row']}")
            slot += 1
    label = "Request this shelf" if sum(counts) == 1 else "Request these shelves"
    st.button(
        label,
        type="primary",
        icon=":material/inventory_2:",
        width="stretch",
        on_click=_submit_plan,
        args=(counts, valid_ids, last_code),
        key="shelf_submit",
    )
    error = st.session_state.get("shelf_request_error") or ""
    if error:
        st.error(error)


def _pick_slot(robot, index):
    code = st.session_state.get(f"shelf_pills_{robot}_{index}")
    if code:
        st.session_state[f"shelf_text_{robot}_{index}"] = code


def _sync_slot(robot, index, valid_ids):
    st.session_state[f"shelf_pills_{robot}_{index}"] = _accepted_code(
        st.session_state.get(f"shelf_text_{robot}_{index}", ""), valid_ids,
    )


def _submit_plan(counts, valid_ids, last_code):
    chosen = []
    for robot, count in enumerate(counts):
        group = []
        for index in range(count):
            entered = st.session_state.get(f"shelf_text_{robot}_{index}", "")
            code = _accepted_code(entered, valid_ids)
            if code is None:
                st.session_state["shelf_request_error"] = (
                    f"Enter a shelf ID from S001 to {last_code}. {entered!r} is not one of them."
                )
                return
            group.append(code)
        chosen.append(tuple(group))
    flat = [code for group in chosen for code in group]
    if len(flat) != len(set(flat)):
        st.session_state["shelf_request_error"] = "Each shelf ID can only be given to one robot."
        return
    st.session_state["shelf_request_error"] = ""
    st.session_state["shelf_assignments"] = chosen
    st.session_state["shelf_submitted"] = True
    _reset_playback()


def _accepted_code(text, valid_ids):
    number = parse_shelf_code(text)
    if number is None or number not in valid_ids:
        return None
    return shelf_code(number)


def _resolve(choice):
    if choice != "Best":
        return choice, None
    best = best_saved_policy(_evaluation())
    if best is None:
        return None, None
    return best["name"], best


def _best_caption(best):
    names = best["tied"]
    if len(names) == 1:
        sentence = (
            f"Best is {best['name']}. Its mean team return on the saved evaluation "
            f"is {best['mean_return']:.2f}, with a success rate of {best['success_rate']:.0%}."
        )
    else:
        listed = ", ".join(names)
        sentence = (
            f"{listed} share the highest mean team return of {best['mean_return']:.2f}. "
            f"The controller uses {best['name']}."
        )
    st.caption(sentence + " The saved weights are only read.")


@st.cache_data(show_spinner=False, max_entries=2)
def _evaluation():
    return build_report()


@st.cache_data(show_spinner=False, max_entries=2)
def _catalog():
    return read_shelves()


@st.cache_data(show_spinner=False, max_entries=16)
def _record(assignments, seed):
    return play_shelf_plan(lambda _observations: (NOOP, NOOP), assignments, seed)


def _outcome(episode, episode_seed):
    status = "Delivered" if episode["delivered"] else "Not delivered"
    st.markdown("**Final result for this attempt**")
    left, right = st.columns(2)
    left.metric("Shelves requested", episode["requested_count"], border=True)
    right.metric("Shelves delivered", episode["delivered_count"], border=True)
    left.metric("Result", status, border=True)
    right.metric("Steps", episode["steps"], border=True)
    left.metric("Reward", _count_text(episode["reward"]), border=True)
    st.caption(_assignment_sentence(episode))
    st.caption(
        "The saved greedy policy chooses every action. No path helper is added."
    )
    st.caption(f"Simulation runtime {_seconds(episode['seconds'])}.")
    with st.expander("Run details"):
        st.caption(f"Episode seed {episode_seed} · Step limit {MAX_STEPS}")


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


@st.fragment
def _paused(episode):
    _draw(episode)


def _arena(arena, episode):
    length = len(episode["frames"]) - 1
    st.session_state["shelf_step"] = min(int(st.session_state["shelf_step"]), length)
    playing = st.session_state["shelf_playing"]
    step_now = int(st.session_state["shelf_step"])
    with arena, st.container(border=True):
        with st.container(horizontal=True):
            st.button(
                "Play",
                type="primary",
                icon=":material/play_arrow:",
                disabled=playing,
                on_click=_play,
                args=(length,),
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
    choice = st.session_state["shelf_algorithm"]
    algorithm, best = _resolve(choice)
    if algorithm is None:
        st.info("Best needs a saved evaluation, and none was found.", icon=":material/info:")
        return
    checkpoint = _checkpoint(algorithm)
    if checkpoint is None:
        st.info(
            f"{algorithm} has no saved 100,000-step policy, so this request cannot play.",
            icon=":material/info:",
        )
        return
    training_seed, weights_path, policy_note = checkpoint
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
    if best is not None:
        with arena:
            _best_caption(best)
    reward, pickups, deliveries = _score_so_far(episode, len(episode["frames"]) - 1)
    with picker, st.container(border=True):
        st.markdown("**Random requests**")
        st.caption(
            f"{algorithm} plays the shelves the warehouse drew. "
            f"Pickups: {pickups}. Deliveries: {deliveries}. Reward: {_count_text(reward)}."
        )
        st.caption(policy_note)
        st.caption(f"Training seed {training_seed} · Episode seed {episode_seed}.")
    _arena(arena, episode)


def _draw(episode, steps=0, seconds=0.0):
    length = len(episode["frames"]) - 1
    st.slider("Replay step", min_value=0, max_value=max(length, 1), key="shelf_step")
    step = min(int(st.session_state["shelf_step"]), length)
    frame = episode["frames"][step]
    _, pickups, deliveries = _score_so_far(episode, step)
    requested = episode.get("shelves")
    if requested:
        names = ", ".join(shelf["code"] for shelf in requested)
        caption = (
            f"Requested shelves: {names}. Each robot walks to its shelf and delivers it. "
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
    st.markdown("**Delivery arena**")
    st.caption(caption)
    st.html(
        _image_html(
            render(episode["layout"], frame, episode["frames"][:step], steps, seconds),
            title,
        )
    )
    st.html(_robot_status(frame))
    with st.expander("Robot actions and positions"):
        st.caption(_frame_caption(frame))
