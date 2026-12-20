"""Bounded model grids and reproducible ranking. Standard library only."""
import math
import statistics

DEFAULTS = {"classification": "logistic", "regression": "ridge"}
METRICS = {"classification": ("macro_f1", "accuracy"), "regression": ("rmse", "mae")}
PARAMETERS = {"logistic": "C", "ridge": "alpha", "tree": "max_depth"}
GRIDS = {"logistic": [1.0, 0.1, 10.0], "ridge": [1.0, 0.1, 10.0], "tree": [4, 2, 8]}


ENSEMBLES = ("random_forest", "gradient_boosting", "ensemble")
EXTENDED = (*ENSEMBLES, "auto_ensemble")
for family in ENSEMBLES:
    PARAMETERS[family] = "n_estimators"
    GRIDS[family] = [24, 12, 48]


def check_tree_budget(family, count, classes):
    """Multiclass boosting fits one tree per class per stage."""
    trees = count if family in ("random_forest", "ensemble") else 0
    if family in ("gradient_boosting", "ensemble"):
        trees += count * (classes if classes > 2 else 1)
    if trees > 512:
        raise ValueError("This fit exceeds 512 trees. Reduce n_estimators via grid or choose random_forest.")


def plan(task, *, cv=3, model="default", tune=False, scoring=None, max_trials=6, grid=None):
    """Enumerate candidates by round so all families get a trial before refinement."""
    if task not in DEFAULTS:
        raise ValueError("Choose classification or regression.")
    if type(cv) is not int or not 2 <= cv <= 10:
        raise ValueError("cv must be an integer from 2 to 10.")
    if type(max_trials) is not int or not 1 <= max_trials <= 12:
        raise ValueError("max_trials must be an integer from 1 to 12.")
    if type(tune) is not bool:
        raise ValueError("tune must be True or False.")
    if scoring is None:
        scoring = METRICS[task][0]
    if scoring not in METRICS[task]:
        raise ValueError(f"Choose scoring from {METRICS[task]} for {task}.")
    linear = DEFAULTS[task]
    if model == "auto_ensemble":
        families = [linear, "tree", *ENSEMBLES]
    elif model == "auto":
        families = [linear, "tree"]
    elif model in ("default", linear, "tree", *ENSEMBLES):
        families = [linear if model == "default" else model]
    else:
        raise ValueError(f"Use default, auto, {linear}, tree or one of {EXTENDED} for {task}.")
    if max_trials < len(families):
        raise ValueError(f"Automatic model selection needs max_trials >= {len(families)}.")
    if grid is not None:
        if not isinstance(grid, dict) or not grid or not set(grid) <= set(families):
            raise ValueError(f"grid must map selected models {families} to lists of values.")
        tune = True

    values = {}
    for family in families:
        default = GRIDS[family] if tune else GRIDS[family][:1]
        choices = (grid or {}).get(family, default)
        if not isinstance(choices, list) or not 1 <= len(choices) <= 12:
            raise ValueError(f"Supply 1–12 values for {family}.")
        for value in choices:
            if family in ENSEMBLES:
                if type(value) is not int or not 1 <= value <= 64:
                    raise ValueError("Ensemble n_estimators must be an integer from 1 to 64.")
            elif family == "tree":
                if type(value) is not int or not 1 <= value <= 10:
                    raise ValueError("Tree max_depth must be an integer from 1 to 10.")
            elif type(value) not in (float, int) or not 1e-6 <= value <= 1e6:
                raise ValueError(f"{PARAMETERS[family]} must be finite and between 1e-6 and 1e6.")
        if len(set(choices)) != len(choices):
            raise ValueError(f"Remove duplicate {family} values from grid.")
        values[family] = list(choices)

    candidates = [{"model": key, "params": {PARAMETERS[key]: seq[i]}}
                  for i in range(max(map(len, values.values())))
                  for key, seq in values.items() if i < len(seq)]
    options = dict(cv=cv, model=model, tune=tune, scoring=scoring, max_trials=max_trials,
                   grid=values if tune else None)
    return options, candidates[:max_trials]


def summarize(options, candidates, scores, sizes):
    """The first candidate wins exact ties. Scores are in original metric units."""
    metric = options["scoring"]
    maximize = metric in METRICS["classification"]
    if len(scores) != len(candidates) or len(sizes) != options["cv"]:
        raise ValueError("Incomplete cross-validation results.")
    trials = []
    for candidate, fold_scores in zip(candidates, scores):
        if (len(fold_scores) != options["cv"]
                or any(type(v) not in (float, int) or not 0 <= v <= (1 if maximize else 1e200)
                       or not math.isfinite(v) for v in fold_scores)):
            raise ValueError("Invalid fold scores. Check input magnitudes and fold count.")
        trials.append({**candidate, "scores": fold_scores, "mean": statistics.mean(fold_scores),
                       "std": statistics.pstdev(fold_scores)})
    best = (max if maximize else min)(trials, key=lambda row: row["mean"])
    return dict(options=options, direction="maximize" if maximize else "minimize",
                validation_rows=sizes, cv_fits=len(trials) * options["cv"], trials=trials,
                best_model=best["model"], best_params=best["params"], best_score=best["mean"])


def verify_report(task, report, train_rows):
    options = report["options"]
    normalized, candidates = plan(task, **options)
    sizes = report["validation_rows"]
    if any(type(n) is not int or n < 1 for n in sizes) or sum(sizes) != train_rows:
        raise ValueError("Invalid fold sizes.")
    rebuilt = summarize(normalized, candidates, [t["scores"] for t in report["trials"]], sizes)
    if rebuilt != report:
        raise ValueError("Inconsistent selection results.")


UNSUPERVISED = {"clustering": "kmeans", "dimensionality_reduction": "pca",
                "anomaly_detection": "isolation_forest"}


def unsupervised_options(task, model="default", *, n_clusters=None, n_components=None, contamination=None):
    """Validate user options and persisted settings with the same rules."""
    family = UNSUPERVISED[task]
    if model not in ("default", family):
        raise ValueError(f"Use model={family!r} for task={task!r}.")
    if ((n_clusters is not None and family != "kmeans")
            or (n_components is not None and family != "pca")
            or (contamination is not None and family != "isolation_forest")):
        raise ValueError("Choose only the parameter for this task.")
    if family == "kmeans":
        k = 3 if n_clusters is None else n_clusters
        if type(k) is not int or not 2 <= k <= 64:
            raise ValueError("n_clusters must be an integer from 2 to 64.")
        return {"n_clusters": k}
    if family == "pca":
        n = 2 if n_components is None else n_components
        if type(n) is not int or not 1 <= n <= 64:
            raise ValueError("n_components must be an integer from 1 to 64.")
        return {"n_components": n}
    fraction = 0.05 if contamination is None else contamination
    if type(fraction) is not float or not 0 < fraction <= 0.5:
        raise ValueError("contamination must be a fraction in (0, 0.5].")
    return {"contamination": fraction}
