"""Step budgets for tuning, the comparison, and a longer run.

A tuning trial and a default comparison run both use 100,000 environment
steps. A default comparison run continues to EXTENDED_ENV_STEPS when the
greedy delivery mean is still rising at that budget. The learning update
is unchanged: exploration still finishes on the comparison budget, and
the comparison score stays the score taken there. A tuning trial does
not take that extension.
"""

import json
from pathlib import Path

from environment.config import EXTENDED_ENV_STEPS, TOTAL_ENV_STEPS


def extension_decision(budget, steps, eval_rows, comparison_steps):
    """Return the budget to keep training toward, and a note at the comparison point.

    The note is None until the run has two delivery scores and has reached
    the comparison budget. A tuning run, or any budget other than
    TOTAL_ENV_STEPS, is returned unchanged.
    """
    budget = int(budget)
    if int(comparison_steps) != int(TOTAL_ENV_STEPS) or budget != int(TOTAL_ENV_STEPS):
        return budget, None
    if int(steps) < int(TOTAL_ENV_STEPS) or len(eval_rows) < 2:
        return budget, None
    previous = float(eval_rows[-2]["deliveries_mean"])
    latest = float(eval_rows[-1]["deliveries_mean"])
    rising = latest > previous
    note = {
        "comparison_steps": int(TOTAL_ENV_STEPS),
        "deliveries_before": previous,
        "deliveries_at_comparison": latest,
        "extended": rising,
        "extended_steps": int(EXTENDED_ENV_STEPS) if rising else None,
    }
    if rising:
        print(
            f"deliveries still rising at {int(steps)} steps "
            f"({previous:.2f} to {latest:.2f}); continuing to {EXTENDED_ENV_STEPS}",
            flush=True,
        )
        return int(EXTENDED_ENV_STEPS), note
    print(
        f"deliveries no longer rising at {int(steps)} steps "
        f"({previous:.2f} to {latest:.2f}); stopping at {int(TOTAL_ENV_STEPS)}",
        flush=True,
    )
    return budget, note


def write_extension(directory, note, trained_steps):
    """Record why a comparison run stopped or continued."""
    if note is None:
        return None
    payload = dict(note)
    payload["trained_steps"] = int(trained_steps)
    path = Path(directory) / "extension.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
