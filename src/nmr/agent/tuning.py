"""The inner loop: hyperparameters.

A model declares what it wants searched:

    SEARCH_SPACE = {
        "n_bins": ("int", 80, 800),
        "temperature": ("log_float", 0.005, 0.5),
        "use_integration": ("bool",),
        "smoothing": ("categorical", [0, 1, 2, 4]),
    }

`tune` searches it on the validation split with Optuna when Optuna is
installed, and with plain random search when it is not, so the loop never
depends on an optional package. The frozen test set is never involved.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from ..data.schema import Record
from ..eval.evaluate import evaluate

#: Default wall-clock budget for inner-loop hyperparameter tuning (seconds).
#: Fast models still run all trials; slow models stop cleanly before starting
#: another trial projected to exceed this cap instead of burning hours.
DEFAULT_TUNING_BUDGET_S = 1200.0


# What the inner loop maximises on the validation split, and what ranks the
# leaderboard. Three things changed with scorer v2:
#
#   * top-5 is counted on 2D connectivity, because 1D 1H NMR cannot distinguish
#     enantiomers and the strict key was marking correct answers wrong;
#   * the similarity tie-break is multiplied by formula_match, because the best
#     score so far was bought by dropping formula match from 1.00 to 0.55 and
#     returning wrong-formula analogues that share fingerprint bits — the
#     formula is given, so a candidate that ignores it is not a candidate;
#   * similarity is the one measured on answered spectra, so a model that
#     answers 30% of the time at 0.8 is not beaten by one that guesses
#     everything at 0.37. Coverage still enters, as a square root, so that
#     answering one spectrum in a thousand very well does not win either.
#
# Scorer v3 added one more:
#
#   * the formula_match factor became sane_candidate_rate where the scorer
#     reports one. With the chemistry filter on, formula_match is 1.00 by
#     construction — a wrong-formula candidate is deleted before it is counted
#     — so the factor had stopped penalising anything. sane_candidate_rate is
#     the same idea one level up: the share of what a model returned that was
#     chemically possible at all. Models scored without the filter keep the
#     old factor, so their rows still rank the way they did.
#
# Calibration is reported but deliberately not optimised: expected calibration
# error is minimised by never being confident, and an abstention mechanism
# tuned against it would be tuned to say nothing.
def objective_value(metrics: dict[str, float]) -> float:
    top5 = metrics.get("top5_2d", metrics.get("top5", 0.0))
    similarity = metrics.get(
        "mean_best_of_5_tanimoto_answered",
        metrics.get("mean_best_of_5_tanimoto", 0.0),
    )
    if metrics.get("sanity_filter"):
        quality = metrics.get("sane_candidate_rate", 0.0)
    else:
        quality = metrics.get("formula_match", 0.0)
    coverage = metrics.get("coverage", 0.0)
    return top5 + 0.001 * quality * similarity * coverage ** 0.5


@dataclass
class TuningResult:
    best_params: dict[str, Any]
    best_value: float
    trials: int
    searcher: str
    best_model: Any = None
    elapsed_s: float = 0.0
    stopped_early: bool = False


def _sample(space: dict[str, tuple], rng: random.Random) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, spec in space.items():
        kind, *rest = spec
        if kind == "int":
            params[name] = rng.randint(int(rest[0]), int(rest[1]))
        elif kind == "float":
            params[name] = rng.uniform(float(rest[0]), float(rest[1]))
        elif kind == "log_float":
            low, high = float(rest[0]), float(rest[1])
            params[name] = low * (high / low) ** rng.random()
        elif kind == "bool":
            params[name] = rng.random() < 0.5
        elif kind == "categorical":
            params[name] = rng.choice(list(rest[0]))
        else:
            raise ValueError(f"unknown search space kind {kind!r} for {name!r}")
    return params


def tune(
    build: Callable[..., Any],
    train: Sequence[Record],
    validation: Sequence[Record],
    space: dict[str, tuple] | None,
    trials: int = 8,
    seed: int = 0,
    validation_limit: int = 1500,
    on_trial: Callable[[int, dict, float], None] | None = None,
    time_budget_s: float | None = None,
    sanity_filter: bool = True,
    clock: Callable[[], float] | None = None,
) -> TuningResult:
    """Fit `build(**params)` on `train` and score it on `validation`.

    Retains only the single winning fitted model in memory so the caller can
    score it directly without fitting a second time. When `time_budget_s` is
    positive, at least one trial always runs and tuning stops cleanly before
    starting another trial that is projected to exceed the budget.
    """
    now = clock or time.monotonic
    started = now()
    sample = list(validation[:validation_limit])
    if not space:
        model = build()
        model.fit(train)
        value = objective_value(
            evaluate(
                model, sample, dataset_name="val", sanity_filter=sanity_filter
            ).metrics
        )
        return TuningResult(
            {},
            value,
            1,
            "none",
            best_model=model,
            elapsed_s=max(0.0, now() - started),
            stopped_early=False,
        )

    trials = max(1, int(trials))
    budget = (
        float(time_budget_s)
        if time_budget_s is not None and time_budget_s > 0
        else None
    )

    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        searcher = "optuna"
    except ImportError:
        optuna = None
        searcher = "random"

    completed = 0
    stopped_early = False
    best_params: dict[str, Any] = {}
    best_value = float("-inf")
    best_model: Any = None

    def score(params: dict[str, Any]) -> float:
        nonlocal completed, best_params, best_value, best_model
        model = build(**params)
        model.fit(train)
        value = objective_value(
            evaluate(
                model, sample, dataset_name="val", sanity_filter=sanity_filter
            ).metrics
        )
        completed += 1
        if best_model is None or value > best_value:
            best_value = float(value)
            best_params = dict(params)
            best_model = model
        return value

    def budget_exhausted() -> bool:
        if budget is None or completed <= 0 or completed >= trials:
            return False
        elapsed = max(0.0, now() - started)
        avg_trial = elapsed / completed
        return elapsed >= budget or (elapsed + avg_trial) > budget

    if optuna is not None:
        def objective(trial):
            nonlocal stopped_early
            params: dict[str, Any] = {}
            for name, spec in space.items():
                kind, *rest = spec
                if kind == "int":
                    params[name] = trial.suggest_int(name, int(rest[0]), int(rest[1]))
                elif kind == "float":
                    params[name] = trial.suggest_float(name, float(rest[0]), float(rest[1]))
                elif kind == "log_float":
                    params[name] = trial.suggest_float(
                        name, float(rest[0]), float(rest[1]), log=True
                    )
                elif kind == "bool":
                    params[name] = trial.suggest_categorical(name, [True, False])
                elif kind == "categorical":
                    params[name] = trial.suggest_categorical(name, list(rest[0]))
                else:
                    raise ValueError(f"unknown search space kind {kind!r}")
            value = score(params)
            if on_trial:
                on_trial(trial.number, params, value)
            if budget_exhausted():
                stopped_early = True
                trial.study.stop()
            return value

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
        )
        study.optimize(objective, n_trials=trials)
        return TuningResult(
            best_params,
            best_value,
            completed,
            searcher,
            best_model=best_model,
            elapsed_s=max(0.0, now() - started),
            stopped_early=stopped_early,
        )

    rng = random.Random(seed)
    for index in range(trials):
        params = _sample(space, rng)
        value = score(params)
        if on_trial:
            on_trial(index, params, value)
        if budget_exhausted():
            stopped_early = True
            break
    return TuningResult(
        best_params,
        best_value,
        completed,
        searcher,
        best_model=best_model,
        elapsed_s=max(0.0, now() - started),
        stopped_early=stopped_early,
    )


__all__ = ["DEFAULT_TUNING_BUDGET_S", "TuningResult", "objective_value", "tune"]
