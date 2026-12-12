"""Train tabular Q-learning on rware-tiny-2ag-v2 and score it with the shared evaluation.

Run from the project root:

    python -m algorithms.QLEARNING.train

That trains seeds 0, 1, and 2 for 100,000 environment steps each. The greedy
policy is scored every 10,000 steps on the held-out evaluation seeds. The
number to compare with SARSA, REINFORCE, and PPO is team_return_mean.
If that delivery mean is still higher at 100,000 steps than at the previous
check, training continues to 200,000. The comparison score stays the
100,000-step score.

The files go to results/official/qlearning, the same official folder as
SARSA, REINFORCE, and PPO.

One episode follows the Q-learning control loop:

1. Reset the warehouse and read the initial observations.
2. Choose each robot's action with epsilon-greedy and execute it.
3. If the step is a true terminal, back up the reward alone and end the episode.
4. Otherwise back up reward + gamma * max over Q(next state, ·).
5. While the episode continues, choose the next action again with epsilon-greedy.
   That action is a new draw. It is not the action inside the max.
6. When the episode ends, apply the epsilon schedule.
7. Stop once the environment-step budget is spent. Otherwise reset.

is_true_terminal is false at the 500-step limit, so step 3 does not run on
this warehouse. The last step still uses step 4's backup. done only stops
the episode. It does not remove the next-state term.
"""

import argparse
import csv
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from algorithms.QLEARNING.config import EPSILON_SCHEDULES, QLearningSettings
from algorithms.QLEARNING.qlearning import QLearningAgent
from algorithms.SARSA.state import STATE_FIELDS
from environment.config import EVAL_EPISODES, N_AGENTS, SEEDS
from environment.environment import check_contract, make_warehouse
from shared.episode_debug import write_episode_debug
from shared.evaluation import evaluate, format_score
from shared.seeding import first_episode_seed, set_seed
from shared.step_budget import extension_decision, write_extension
from shared.training_utils import is_true_terminal, iterate_episode

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "official" / "qlearning"


def run_q_learning_episode(env, agent, seed, step_limit):
    """Play one episode and update the table after every step.

    Each action is chosen when it is executed. The backup does not keep
    that action for the next step, because the target uses the max over
    the next state rather than the behaviour action.
    """
    if step_limit < 1:
        raise ValueError("an episode needs at least one step")

    length = 0
    team_reward_sum = 0.0
    shaping_sum = 0.0
    abs_td = []
    epsilon = agent.epsilon
    transitions = []
    for step_index, transition in enumerate(iterate_episode(env, agent.choose_actions, seed=seed)):
        transitions.append(transition)
        reward = transition.learning_rewards
        team_reward_sum += transition.team_reward
        shaping_sum += transition.learning_reward - transition.team_reward
        length += 1
        true_terminal = is_true_terminal(step_index, transition.terminated, transition.truncated)

        # Target is r + gamma * max Q(s', ·), or r on a true terminal.
        # Unlike SARSA, the action executed next is not the action inside that target.
        if true_terminal:
            errors = agent.backup(transition.observations, transition.actions, reward)
        else:
            errors = agent.backup(
                transition.observations,
                transition.actions,
                reward,
                transition.next_observations,
            )
        abs_td.extend(abs(error) for error in errors)
        if transition.done or length >= step_limit:
            break

    # Epsilon stays fixed for every step above. The schedule moves once the episode has ended.
    agent.finish_episode()
    mean_abs_td = 0.0 if not abs_td else float(sum(abs_td) / len(abs_td))
    return {
        "length": length,
        "team_reward_sum": float(team_reward_sum),
        "epsilon": float(epsilon),
        "mean_abs_td": mean_abs_td,
        "shaping_sum": shaping_sum,
        "q_states": len(agent.q),
        "transitions": tuple(transitions),
    }


def train_seed(run_seed, settings, eval_episodes, output_dir, eval_seeds=None, debug=True):
    """Train one run id and write its logs, table, and final score.

    eval_seeds scores this run somewhere other than the official evaluation
    seeds. debug writes the per-episode trace. The hyperparameter search
    turns the trace off.
    """
    set_seed(run_seed)
    agent = QLearningAgent(settings, seed=run_seed)
    env = make_warehouse()
    directory = output_dir / f"seed_{run_seed}"
    directory.mkdir(parents=True, exist_ok=True)
    training_rows = []
    eval_rows = []
    steps = 0
    episode = 0
    seed = first_episode_seed(run_seed)
    last_eval_step = None
    score = None
    comparison_score = None
    extension_note = None
    budget = settings.total_env_steps
    started = time.perf_counter()

    try:
        while steps < budget:
            # One episode of steps. The backup and the epsilon schedule run inside it.
            remaining = budget - steps
            stats = run_q_learning_episode(env, agent, seed=seed, step_limit=remaining)
            steps += stats["length"]
            episode += 1
            if debug:
                write_episode_debug(
                    directory,
                    episode,
                    stats["transitions"],
                    keep_trace=episode == 1 or steps >= budget,
                )
            seed += 1
            row = {
                "env_steps": steps,
                "seed": run_seed,
                "episode": episode,
                "team_reward_sum": stats["team_reward_sum"],
                "shaping_sum": stats["shaping_sum"],
                "epsilon": stats["epsilon"],
                "mean_abs_td": stats["mean_abs_td"],
                "q_states": stats["q_states"],
            }
            training_rows.append(row)
            _print_episode(row, budget)

            if _due(steps, settings.eval_every_steps) and eval_episodes > 0:
                # Greedy policy on held-out seeds. This check does not change the table.
                score = _evaluate(agent, eval_episodes, eval_seeds)
                last_eval_step = steps
                eval_rows.append(_eval_row(steps, score))
                print(format_score(score), flush=True)
                # Raise the live budget toward 200k steps when deliveries are still rising.
                budget, decision = extension_decision(budget, steps, eval_rows, settings.total_env_steps)
                if decision is not None and extension_note is None:
                    # This score is the comparison number. Later steps must not replace it.
                    comparison_score = score
                    extension_note = decision
                    if decision["extended"]:
                        # Table at the original budget, separate from the extended checkpoint below.
                        agent.save(directory / "qlearning.npz")
                        print(
                            f"saved the {settings.total_env_steps}-step comparison policy",
                            flush=True,
                        )
    finally:
        env.close()
    # The clock covers the learning loop, including any eval inside it.
    # The final score below is recorded separately and is not training time.
    elapsed = time.perf_counter() - started

    extended = bool(extension_note and extension_note["extended"])
    if extended:
        # Table after the extra steps. qlearning.npz already holds the comparison policy.
        agent.save(directory / "qlearning_extended.npz")
        print(f"saved the {steps}-step policy", flush=True)
    else:
        agent.save(directory / "qlearning.npz")
    if eval_episodes > 0 and last_eval_step != steps:
        # Score the stopping step when it was not already a greedy checkpoint.
        score = _evaluate(agent, eval_episodes, eval_seeds)
        eval_rows.append(_eval_row(steps, score))
        print(format_score(score), flush=True)

    # When the run continued, report the frozen budget score rather than the later one.
    official = comparison_score if comparison_score is not None else score
    _write_csv(directory / "training_log.csv", training_rows)
    _write_csv(directory / "eval_log.csv", eval_rows)
    write_extension(directory, extension_note, steps)
    _write_protocol(
        directory / "protocol.json",
        run_seed,
        settings,
        eval_episodes,
        official,
        elapsed,
        trained_env_steps=steps,
        extended=extended,
        extended_return=None if not extended or score is None else score["team_return_mean"],
    )
    if official is not None:
        _write_final_score(directory, official)
    if extended and score is not None:
        _write_final_score(directory, score, "extended_summary.csv", "extended_episodes.csv")
    return official


def _due(steps, eval_every):
    return eval_every > 0 and steps % eval_every == 0


def _evaluate(agent, episodes, seeds=None):
    """Score the greedy table without changing the training draws.

    evaluate() reseeds the global RNGs. Action draws for epsilon-greedy
    come from the agent's own generator, which those calls do not touch.
    The global state is restored so anything else in the process stays put.
    seeds replaces the official evaluation seeds when a search is scoring
    a trial.
    """
    state = _capture_rng()
    try:
        chosen = None if seeds is None else tuple(int(seed) for seed in seeds)[:episodes]
        return evaluate(agent.act_greedy, episodes=episodes, seeds=chosen)
    finally:
        _restore_rng(state)


def _capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state()}


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def _print_episode(row, total_steps):
    print(
        f"episode {row['episode']} steps {row['env_steps']}/{total_steps} "
        f"epsilon {row['epsilon']:.3f} "
        f"td {row['mean_abs_td']:.4f} "
        f"states {row['q_states']} "
        f"team reward {row['team_reward_sum']:.0f}",
        flush=True,
    )


def _eval_row(steps, score):
    """One held-out greedy checkpoint, flattened for eval_log.csv."""
    return {
        "env_steps": steps,
        "team_return_mean": score["team_return_mean"],
        "team_return_std": score["team_return_std"],
        "success_rate": score["success_rate"],
        "deliveries_mean": score["deliveries_mean"],
        "blocked_forward_rate": score["blocked_forward_rate"],
        "length_mean": score["length_mean"],
        "robot_return_mean": " ".join(f"{value:.6f}" for value in score["robot_return_mean"]),
    }


def _write_final_score(directory, score, summary_name="final_summary.csv", episodes_name="final_episodes.csv"):
    """Write one greedy score as a metric table and a per-episode table.

    The default names are the comparison score. An extended run passes
    different names so the longer score does not overwrite that table.
    """
    summary_path = directory / summary_name
    episodes_path = directory / episodes_name
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for key in (
            "env_id",
            "episodes",
            "team_return_mean",
            "team_return_std",
            "success_rate",
            "deliveries_mean",
            "blocked_forward_rate",
            "length_mean",
            "robot_return_mean",
        ):
            value = score[key]
            if isinstance(value, tuple):
                value = " ".join(f"{item:.6f}" for item in value)
            writer.writerow([key, value])

    with episodes_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = ["episode", "seed", "team_return", "deliveries", "length"]
        header.extend(f"robot_{index}_return" for index in range(1, N_AGENTS + 1))
        writer.writerow(header)
        deliveries = score["episode_deliveries"]
        for index, seed in enumerate(score["seeds"]):
            row = [
                index,
                seed,
                score["episode_team_returns"][index],
                "" if deliveries is None else deliveries[index],
                score["episode_lengths"][index],
            ]
            row.extend(score["episode_robot_returns"][index])
            writer.writerow(row)


def _write_protocol(
    path,
    run_seed,
    settings,
    eval_episodes,
    score,
    elapsed_seconds=None,
    trained_env_steps=None,
    extended=False,
    extended_return=None,
):
    """Write protocol.json for this seed.

    final_team_return_mean is the comparison score. When training continues
    past the planned budget, extended_team_return_mean holds the later score
    and final_team_return_mean stays at the original budget.
    """
    protocol = {
        "algorithm": "Q-learning",
        "run_seed": run_seed,
        "first_episode_seed": first_episode_seed(run_seed),
        "learning_signal": (
            "each robot's warehouse reward plus its own stage bonus: +0.05 per cell "
            "closer to the shelf assigned to that robot, +0.20 for picking that shelf up, +0.05 per "
            "cell closer to a goal while carrying it, and -0.05 when a forward or a "
            "backward is blocked. A missed load toggle is not charged. Each cell farther from the "
            "current target pays -0.05 when a closer cell was open. A step around a "
            "blocked cell is not charged, and those cells are not paid back. A turn "
            "that stays at the same distance pays 0. A second action that stays on "
            "the same cell, a step back onto the cell just left, or a six-step pace "
            "inside two cells, pays -0.05. "
            "A delivery is the warehouse reward of 1, and the bonus does not add "
            "that 1 again. "
            "The logged team reward and the evaluation score are the warehouse sum only."
        ),
        "observation": (
            "71 warehouse values plus the offset to the shelf assigned to that robot. "
            "A shelf another robot is carrying is excluded. The closer empty robot "
            "keeps its nearest shelf, and the other empty robot is sent to the other "
            "request. After that shelf is picked up, the offset switches to the nearest goal. "
            "The goal offset is zero before the pickup. The last two numbers are the "
            "first step of an open path to that target, around shelves and the other robot."
        ),
        "parameter_sharing": True,
        "representation": (
            "one shared Q-table. Each robot is a compact key: "
            + ", ".join(STATE_FIELDS)
            + ". Greedy evaluation is argmax, with ties broken by the lowest action id."
        ),
        "update": (
            "On a continuing step, Q(s, a) moves toward reward + gamma * max_a' Q(s', a'). "
            "The behaviour policy then draws a fresh epsilon-greedy action for s'. "
            "That draw is not the action inside the max. On a true terminal, the target "
            "is the reward alone. is_true_terminal stays false at the 500-step limit, so "
            "the last step bootstraps and the episode then resets."
        ),
        "exploration": settings.epsilon_schedule,
        "settings": settings.as_dict(),
        "eval_episodes": eval_episodes,
        "final_team_return_mean": None if score is None else score["team_return_mean"],
        "trained_env_steps": int(settings.total_env_steps if trained_env_steps is None else trained_env_steps),
        "extended": bool(extended),
        "extended_team_return_mean": extended_return,
        "elapsed_seconds": None if elapsed_seconds is None else round(float(elapsed_seconds), 3),
    }
    path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


def _write_csv(path, rows):
    """Write a log whose columns are the keys of the first row. No rows leaves an empty file."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_comparison(path, scores):
    """One row per seed. team_return_mean is the number compared across algorithms."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "seed",
                "team_return_mean",
                "team_return_std",
                "success_rate",
                "deliveries_mean",
                "blocked_forward_rate",
            ]
        )
        for seed, score in scores:
            writer.writerow(
                [
                    seed,
                    score["team_return_mean"],
                    score["team_return_std"],
                    score["success_rate"],
                    score["deliveries_mean"],
                    score["blocked_forward_rate"],
                ]
            )


def main(argv=None):
    """Train the requested seeds and write comparison.csv.

    Omitting --seed runs every id in SEEDS. The default step budget is the
    shared protocol. A seed whose deliveries are still rising at that budget
    continues toward 200,000 steps, and comparison.csv keeps the earlier score.
    """
    parser = argparse.ArgumentParser(description="Train Q-learning on the shared warehouse.")
    parser.add_argument("--seed", type=int, default=None, help="One run id from SEEDS. Omit to run every seed.")
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Environment steps per seed. The default comparison is 100,000 and continues to 200,000 when deliveries are still rising.",
    )
    parser.add_argument("--eval-every", type=int, default=None, help="Score the greedy policy after this many steps.")
    parser.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--epsilon-schedule", choices=EPSILON_SCHEDULES, default=None)
    parser.add_argument("--alpha", type=float, default=None, help="Tabular step size.")
    parser.add_argument("--epsilon", type=float, default=None, help="Starting epsilon.")
    parser.add_argument("--epsilon-min", type=float, default=None, help="Floor used by the decaying schedule.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    # Flags replace single fields. Everything else stays on the protocol defaults.
    changes = {}
    if args.steps is not None:
        changes["total_env_steps"] = args.steps
    if args.eval_every is not None:
        changes["eval_every_steps"] = args.eval_every
    if args.epsilon_schedule is not None:
        changes["epsilon_schedule"] = args.epsilon_schedule
    if args.alpha is not None:
        changes["alpha"] = args.alpha
    if args.epsilon is not None:
        changes["epsilon_start"] = args.epsilon
    if args.epsilon_min is not None:
        changes["epsilon_min"] = args.epsilon_min
    settings = replace(QLearningSettings(), **changes)
    if args.eval_episodes < 0:
        raise ValueError("eval episodes cannot be negative")

    # Each seed is an independent run. comparison.csv pools their official scores.
    run_seeds = SEEDS if args.seed is None else (args.seed,)
    check_contract()
    args.output.mkdir(parents=True, exist_ok=True)
    scores = []
    for run_seed in run_seeds:
        print(
            f"Q-learning run seed {run_seed}, first episode seed {first_episode_seed(run_seed)}, "
            f"schedule {settings.epsilon_schedule}"
        )
        score = train_seed(run_seed, settings, args.eval_episodes, args.output)
        if score is not None:
            scores.append((run_seed, score))
    if scores:
        _write_comparison(args.output / "comparison.csv", scores)
        mean_return = float(np.mean([score["team_return_mean"] for _seed, score in scores]))
        print(f"mean team return across {len(scores)} seed(s): {mean_return:.2f}")
    return scores


if __name__ == "__main__":
    main()
