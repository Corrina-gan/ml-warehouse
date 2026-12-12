"""Train PPO on rware-tiny-2ag-v2 and score it with the shared evaluation.

Run from the project root:

    python -m algorithms.PPO.train

That trains seeds 0, 1, and 2 for 100,000 environment steps each. The greedy
policy is scored every 10,000 steps on the held-out evaluation seeds. The
number to compare with Q-learning, SARSA, and REINFORCE is team_return_mean.
If that delivery mean is still higher at 100,000 steps than at the previous
check, training continues to 200,000. The comparison score stays the
100,000-step score.

The files go to results/official/ppo, the same official folder as
Q-learning, SARSA, and REINFORCE.
"""

import argparse
import csv
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from algorithms.PPO.config import PPOSettings
from algorithms.PPO.ppo import PPOAgent
from shared.task_features import DIAMETER
from shared.training_utils import collect_steps
from environment.config import EVAL_EPISODES, N_AGENTS, SEEDS
from environment.environment import check_contract, make_warehouse
from shared.episode_debug import write_episode_debug
from shared.evaluation import evaluate, format_score
from shared.seeding import first_episode_seed, set_seed
from shared.step_budget import extension_decision, write_extension

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "official" / "ppo"


def train_seed(
    run_seed,
    settings,
    eval_episodes,
    output_dir,
    eval_seeds=None,
    debug=True,
    entropy_decay="linear",
    allow_extension=True,
):
    """Train one run id and write its logs, weights, and final score.

    eval_seeds scores this run somewhere other than the official evaluation
    seeds. debug writes the per-episode trace. The hyperparameter search
    turns the trace off.
    """
    set_seed(run_seed)
    agent = PPOAgent(settings)
    env = make_warehouse()
    directory = output_dir / f"seed_{run_seed}"
    directory.mkdir(parents=True, exist_ok=True)
    training_rows = []
    eval_rows = []
    steps = 0
    episode_index = 0
    seed = first_episode_seed(run_seed)
    observations = None
    last_eval_step = None
    score = None
    comparison_score = None
    extension_note = None
    budget = settings.total_env_steps
    started = time.perf_counter()
    decay_start = None
    validation_rows = []
    previous_validation = None
    validation_streak = 0
    validation_seeds = _validation_seeds() if entropy_decay == "validation" else ()

    try:
        # Training loop: one rollout, then one PPO update, until the step budget.
        while steps < budget:
            remaining = budget - steps
            probabilities = []

            def choose(observations, _agent=agent, _probabilities=probabilities):
                """Sample one action per robot and record the distribution for the debug trace."""
                _probabilities.append(_agent.action_probabilities(observations))
                return _agent.choose_actions(observations)

            rollout = collect_steps(
                env,
                choose,
                min(settings.rollout_steps, remaining),
                seed=seed,
                observations=observations,
            )
            if debug:
                episode_index = _write_rollout_debug(
                    directory, rollout.transitions, probabilities, episode_index, budget, steps
                )
            held = settings.total_env_steps if decay_start is None else decay_start
            metrics = agent.update(
                rollout,
                env_steps=steps,
                decay_start=0.0 if entropy_decay == "linear" else held,
            )
            steps += len(rollout.transitions)
            seed = rollout.next_seed
            observations = rollout.observations
            row = {"env_steps": steps, "seed": run_seed, **metrics}
            training_rows.append(row)
            _print_update(row, budget)

            # Periodic greedy evaluation on the held-out seeds.
            if _due(steps, settings.eval_every_steps) and eval_episodes > 0:
                score = _evaluate(agent, eval_episodes, eval_seeds)
                last_eval_step = steps
                eval_rows.append(_eval_row(steps, score))
                print(format_score(score), flush=True)
                if entropy_decay == "validation":
                    validation_streak, previous_validation, triggered = _validation_check(
                        agent,
                        validation_seeds,
                        previous_validation,
                        validation_streak,
                    )
                    if triggered["decay_started"] and decay_start is None:
                        decay_start = steps
                        print(f"validation deliveries rose twice, entropy decay starts at {steps}", flush=True)
                    validation_rows.append(
                        _eval_row(steps, triggered["score"]) | {"entropy_decaying": decay_start is not None}
                    )
                # Optional extension to 200,000 steps when the 100,000-step
                # delivery mean is still rising. Experiment runs skip this.
                # The comparison score stays the 100,000-step score.
                if not allow_extension:
                    continue
                budget, decision = extension_decision(budget, steps, eval_rows, settings.total_env_steps)
                if decision is not None and extension_note is None:
                    comparison_score = score
                    extension_note = decision
                    if decision["extended"]:
                        # Save the 100,000-step comparison checkpoint on its own.
                        # The extended run is stored later and must not replace this file.
                        agent.save(directory / "ppo.pt")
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
    # Separate file for the extended policy, so the 100,000-step checkpoint stays intact.
    if extended:
        agent.save(directory / "ppo_extended.pt")
        print(f"saved the {steps}-step policy", flush=True)
    else:
        agent.save(directory / "ppo.pt")
    if eval_episodes > 0 and last_eval_step != steps:
        score = _evaluate(agent, eval_episodes, eval_seeds)
        eval_rows.append(_eval_row(steps, score))
        print(format_score(score), flush=True)

    official = comparison_score if comparison_score is not None else score
    _write_csv(directory / "training_log.csv", training_rows)
    _write_csv(directory / "eval_log.csv", eval_rows)
    if validation_rows:
        _write_csv(directory / "validation_log.csv", validation_rows)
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
        entropy_decay=entropy_decay,
    )
    if official is not None:
        _write_final_score(directory, official)
    if extended and score is not None:
        _write_final_score(directory, score, "extended_summary.csv", "extended_episodes.csv")
    return official


def _write_rollout_debug(directory, transitions, probabilities, episode_index, total_steps, steps_before):
    """Split a rollout on episode boundaries and write one debug record each."""
    batch = []
    batch_probabilities = []
    consumed = 0
    for index, transition in enumerate(transitions):
        batch.append(transition)
        if index < len(probabilities):
            batch_probabilities.append(probabilities[index])
        consumed += 1
        if transition.done or index == len(transitions) - 1:
            episode_index += 1
            write_episode_debug(
                directory,
                episode_index,
                batch,
                batch_probabilities,
                keep_trace=episode_index == 1 or steps_before + consumed >= total_steps,
            )
            batch = []
            batch_probabilities = []
    return episode_index


def _due(steps, eval_every):
    return eval_every > 0 and steps % eval_every == 0


def _validation_seeds():
    """The five tuning seeds. Every experiment scores these, in this order."""
    from analysis.tune import VALIDATION_SEEDS

    return tuple(int(seed) for seed in VALIDATION_SEEDS)


def _validation_check(agent, seeds, previous, streak):
    """Greedy deliveries on the fixed validation seeds.

    Decay begins after two checks in a row where the mean rose. One lucky
    check is not enough, and training-rollout deliveries are not consulted.
    """
    score = _evaluate(agent, len(seeds), seeds)
    deliveries = float(score["deliveries_mean"])
    streak = streak + 1 if previous is not None and deliveries > previous else 0
    return streak, deliveries, {"score": score, "decay_started": streak >= 2}


def _evaluate(agent, episodes, seeds=None):
    """Score the greedy policy without changing the training random state.

    evaluate() seeds the action RNGs for each test episode. Training samples
    the next rollout from the run seed's generator, so that generator is
    restored afterwards. seeds replaces the official evaluation seeds when
    a search is scoring a trial.
    """
    state = _capture_rng()
    try:
        chosen = None if seeds is None else tuple(int(seed) for seed in seeds)[:episodes]
        return evaluate(agent.act_greedy, episodes=episodes, seeds=chosen)
    finally:
        _restore_rng(state)


def _capture_rng():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [generator.clone() for generator in torch.cuda.get_rng_state_all()]
    return state


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _print_update(row, total_steps):
    print(
        f"steps {row['env_steps']}/{total_steps} "
        f"policy {row['policy_loss']:.4f} "
        f"value {row['value_loss']:.4f} "
        f"entropy {row['entropy']:.3f} "
        f"coef {row['entropy_coef']:.3f} "
        f"kl {row['approx_kl']:.4f} "
        f"clip {row['clip_fraction']:.2%} "
        f"team reward {row['team_reward_sum']:.0f}",
        flush=True,
    )


def _eval_row(steps, score):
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
    """Write one greedy evaluation as a metric table and one row per episode."""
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
    entropy_decay="linear",
):
    """Write protocol.json: how this seed was trained and which score to compare."""
    protocol = {
        "algorithm": "PPO",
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
            "first step of an open path to that target, around shelves and the other robot. "
            "PPO multiplies the four "
            f"offset numbers by {settings.destination_scale:g} before the network, "
            f"so one cell of error has size {settings.destination_scale / DIAMETER:g}. "
            f"Column and row are multiplied by {settings.coordinate_scale:g}. "
            "The requested-shelf bit on the robot's own cell is multiplied by "
            f"{settings.requested_scale:g}, because those offsets are zero when "
            "the robot is standing on the shelf it should pick up. "
            "The carrying flag stays 0 or 1."
        ),
        "parameter_sharing": True,
        "actor": (
            "categorical policy over 6 actions, shared by both robots. "
            + (
                f"The FORWARD logit starts at {settings.forward_bias:g} and is lowered to 0 "
                "across the step budget. "
                if settings.forward_bias > 0.0
                else ""
            )
            + (
                f"The entropy coefficient stays at {settings.entropy_coef_start:g} until "
                "validation deliveries rise on two consecutive checks, then falls linearly to "
                f"{settings.entropy_coef_end:g}. "
                if entropy_decay == "validation"
                else (
                    f"The entropy coefficient falls linearly from {settings.entropy_coef_start:g} "
                    f"to {settings.entropy_coef_end:g} across the step budget. "
                )
            )
            + "Greedy evaluation is argmax of the masked logits. A tie keeps the lowest action id. "
            "Forward and backward are removed from the distribution when they would "
            "hit the map edge, the other robot, or a standing shelf that is not "
            "the assigned pickup. "
            "Toggle is removed unless the robot is on its requested shelf or is "
            "putting a carried shelf down on a storage cell."
        ),
        "critic": (
            "separate value network, same hidden widths as the actor, updated by the shared Adam step. "
            "Its target is that robot's learning reward, including the stage bonus. "
            "The actor and the critic both see the scaled destination offsets. "
            "The recorded team return does not include the stage bonus."
        ),
        "bootstrap": (
            "is_true_terminal stays false at the 500-step limit, so the value "
            "target bootstraps from the observation returned by step(). done "
            "stops the advantage from crossing into the next episode."
        ),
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
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_comparison(path, scores):
    """Write comparison.csv with one greedy score per seed."""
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
    """Train the shared seeds and write comparison.csv from their greedy scores.

    --experiment runs a variant and does not extend the budget to 200,000 steps.
    """
    parser = argparse.ArgumentParser(description="Train PPO on the shared warehouse.")
    parser.add_argument("--seed", type=int, default=None, help="One run id from SEEDS. Omit to run every seed.")
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Environment steps per seed. The default comparison is 100,000.",
    )
    parser.add_argument("--eval-every", type=int, default=None, help="Score the greedy policy after this many steps.")
    parser.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument(
        "--experiment",
        choices=("entropy", "forward", "both"),
        default=None,
        help="entropy holds the bonus until validation deliveries rise twice. forward adds a bias that falls to 0. both combines them. Omit this to train the baseline into results/official/ppo.",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    changes = {}
    entropy_decay = "linear"
    allow_extension = args.experiment is None
    if args.experiment in ("entropy", "both"):
        entropy_decay = "validation"
    if args.experiment in ("forward", "both"):
        changes["forward_bias"] = 2.0
    if args.steps is not None:
        changes["total_env_steps"] = args.steps
    if args.eval_every is not None:
        changes["eval_every_steps"] = args.eval_every
    settings = replace(PPOSettings(), **changes)
    if settings.total_env_steps < 1:
        raise ValueError("PPO needs at least one environment step")
    if args.eval_episodes < 0:
        raise ValueError("eval episodes cannot be negative")

    if args.output is not None:
        output = args.output
    elif args.experiment is None:
        output = DEFAULT_OUTPUT
    else:
        output = PROJECT_ROOT / "results" / "ppo_experiments" / args.experiment

    run_seeds = SEEDS if args.seed is None else (args.seed,)
    check_contract()
    output.mkdir(parents=True, exist_ok=True)
    scores = []
    for run_seed in run_seeds:
        print(f"PPO run seed {run_seed}, first episode seed {first_episode_seed(run_seed)}")
        score = train_seed(
            run_seed,
            settings,
            args.eval_episodes,
            output,
            entropy_decay=entropy_decay,
            allow_extension=allow_extension,
        )
        if score is not None:
            scores.append((run_seed, score))
    if scores:
        _write_comparison(output / "comparison.csv", scores)
        mean_return = float(np.mean([score["team_return_mean"] for _seed, score in scores]))
        print(f"mean team return across {len(scores)} seed(s): {mean_return:.2f}")
    return scores


if __name__ == "__main__":
    main()
