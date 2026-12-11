"""Saved default and tuned validation scores."""

import json

import numpy as np
import pandas as pd

from app_pages.results_data import ALGORITHMS, RESULTS, _saved_csv
from environment.config import SEEDS


def load_validation_comparison():
    """Pair default checkpoints with selected trials on the shared validation episodes."""
    from analysis.tune import VALIDATION_SEEDS

    defaults = _saved_csv(RESULTS / "default_validation_results.csv")
    seed_columns = [f"seed_{seed}" for seed in SEEDS]
    if not {"algorithm", "validation_episode_seeds", *seed_columns}.issubset(defaults.columns):
        return []
    seed_list = " ".join(map(str, VALIDATION_SEEDS))
    matched = defaults.loc[defaults["validation_episode_seeds"].eq(seed_list)].set_index("algorithm")
    default_means = matched[seed_columns].apply(pd.to_numeric, errors="coerce").mean(axis=1, skipna=False)

    rows = []
    for item in ALGORITHMS:
        key = item["key"]
        default_mean = default_means.get(key, np.nan)
        if not np.isfinite(default_mean):
            continue
        try:
            best = json.loads((RESULTS / "tuning" / key / "best.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        tuned_mean = best.get("team_return_mean")
        if best.get("validation_seeds") != list(VALIDATION_SEEDS) or best.get("run_seeds") != list(SEEDS):
            continue
        if not isinstance(tuned_mean, (int, float)) or not np.isfinite(tuned_mean):
            continue
        rows.append({
            "Algorithm": item["name"],
            "Tuned trial": best["trial"],
            "Default": default_mean,
            "Tuned": tuned_mean,
            "Change": tuned_mean - default_mean,
        })
    return sorted(rows, key=lambda row: -row["Tuned"])
