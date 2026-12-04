"""
Student dropout prediction: baseline + 3 models, on two feature sets.

Dataset: "Predict Students' Dropout and Academic Success" (UCI ML Repository, id 697,
CC BY 4.0). Task: 3-class classification (Dropout / Enrolled / Graduate).

usage (from the repo folder):
    python train_models.py                    # full run on data/data.csv (a few minutes)
    python train_models.py --quick            # tiny grids, 30s, just to check it runs
    python train_models.py path/to/other.csv  # use a different copy of the data

Everything is written to ./outputs (results table, plots, per-class reports, best models).

What it does, in order:
  1. load and sanity check the data
  2. stratified 80/20 split 
  3. for each feature set (enrolment-only, full) and each model:
       - default-parameter CV score
       - small grid search with stratified 5 fold CV (scored on macro-F1)
       - training-set metrics (the "seen data" check)
  4. only once all tuning is finished: evaluate every tuned model on the test set, once
  5. save tables, plots and the best model per feature set
"""
import argparse
import json
import re
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent  # repo folder, so the script works from any working directory
SEED = 42  # fixed so the split, CV folds and models give the same numbers every run
CLASSES = ["Dropout", "Enrolled", "Graduate"]

# These columns are integer codes (course id, qualification code, ...), not real numbers,
# so they get one-hot encoded. If I left them numeric, the models would treat code 9500
# as "bigger" than code 9003, which means nothing.
CAT_COLS = [
    "marital_status",
    "application_mode",
    "course",
    "previous_qualification",
    "nacionality",  # (sic) the dataset spells it this way
    "mother_s_qualification",
    "father_s_qualification",
    "mother_s_occupation",
    "father_s_occupation",
]

# chart colours (white surface, blue + orange for the two series)
INK, INK_SOFT = "#191919", "#666666"
BLUE, ORANGE = "#257de0", "#f47230"
BLUE_RAMP = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#0e3d7e"])


# ---------------------------------------------------------------- loading
def norm(name):
    """'Mother's qualification' -> 'mother_s_qualification' (also kills stray tabs/spaces)."""
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def load_data(path):
    # the UCI zip version is ';' separated, the API/static one is ','. Check the header to see which.
    with open(path, encoding="utf-8-sig") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    df = pd.read_csv(path, sep=sep)
    df.columns = [norm(c) for c in df.columns]
    df["target"] = df["target"].astype(str).str.strip()
    return df


# Columns I derive from existing ones (see add_engineered_features). Kept in a separate list so
# the "full" feature set stays exactly the original dataset columns.
ENGINEERED = [
    "approval_rate_1st_sem",
    "approval_rate_2nd_sem",
    "grade_change",
    "total_units_approved",
    "financial_risk",
]


def add_engineered_features(df):
    """Add a few features built from other columns in the SAME row.

    Because each new value only uses that student's own row (no averages over other students),
    computing them before the split can't leak test information into training.
    """
    df = df.copy()
    for s in ("1st", "2nd"):
        enrolled = df[f"curricular_units_{s}_sem_enrolled"]
        approved = df[f"curricular_units_{s}_sem_approved"]
        # share of enrolled units the student actually passed (0 if they enrolled in nothing)
        df[f"approval_rate_{s}_sem"] = np.where(enrolled > 0, approved / enrolled.clip(lower=1), 0.0)
    # did grades go up or down between semesters?
    df["grade_change"] = df["curricular_units_2nd_sem_grade"] - df["curricular_units_1st_sem_grade"]
    df["total_units_approved"] = (
        df["curricular_units_1st_sem_approved"] + df["curricular_units_2nd_sem_approved"]
    )
    # simple money trouble flag: owes the institution and/or fees not up to date (0, 1 or 2)
    df["financial_risk"] = df["debtor"] + (1 - df["tuition_fees_up_to_date"])
    return df


def split_data(df):
    """Stratified 80/20 split. Both train_models.py and eda.py call this, so they always see the same rows.

    Stratifying on the target keeps the Dropout/Enrolled/Graduate shares the same in both sets,
    which matters because Enrolled is a small class. Returns X_train, X_test, y_train, y_test.
    """
    X = df.drop(columns="target")
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    assert set(X_train.index).isdisjoint(X_test.index)  # no row in both sets
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------- modelling setup
def make_prep(num_cols, cat_cols, scale):
    """Build the preprocessing step: one-hot the code columns, optionally scale the numeric ones.

    num_cols / cat_cols: column names for each group.
    scale: True for logistic regression (needs scaled inputs), False for tree models.
    """
    # Scaling only matters for logistic regression, trees don't care.
    # min_frequency=20 lumps rare codes (some occupations have a handful of students)
    # into one "infrequent" bucket so I don't get hundreds of near empty columns.
    num = StandardScaler() if scale else "passthrough"
    cat = OneHotEncoder(
        handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False
    )
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])


def model_specs(quick):
    """Return {name: (estimator, needs_scaling, param_grid)} for every model I compare.

    Grid keys use the 'clf__' prefix because the estimator sits inside a Pipeline.
    quick=True shrinks the grids and forest size so a test run takes seconds.
    """
    # (estimator, needs scaling, grid). Classes are imbalanced so I used balanced class weights
    # everywhere that supports it.
    specs = {
        "Baseline (majority)": (DummyClassifier(strategy="most_frequent"), False, {}),
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced"),
            True,
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=50 if quick else 200,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=1,  # the grid search does the parallel part
            ),
            False,
            {"clf__max_depth": [8, 16, None], "clf__min_samples_leaf": [1, 3, 5]},
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
            False,
            {
                "clf__learning_rate": [0.03, 0.1],
                "clf__max_depth": [3, 6],
                "clf__max_iter": [150, 300],
            },
        ),
    }
    if quick:  # shrink every grid to a couple of combos so the run is fast
        for name, (est, scale, grid) in specs.items():
            specs[name] = (
                est,
                scale,
                {k: v[: 2 if i == 0 else 1] for i, (k, v) in enumerate(grid.items())},
            )
    return specs


# ---------------------------------------------------------------- plots
def style_axes(ax):
    """Light, minimal axes: no top/right border, soft grey left/bottom lines."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=INK_SOFT, labelsize=9)


def plot_confusion(cm, title, path):
    """Save a confusion matrix. Colour = % of each actual class (rows sum to 100%); brackets = counts."""
    pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.8), facecolor="white")
    ax.imshow(pct, cmap=BLUE_RAMP, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            colour = "white" if pct[i, j] > 0.5 else INK
            ax.text(
                j, i, f"{pct[i, j]:.0%}\n({cm[i, j]})",
                ha="center", va="center", color=colour, fontsize=10,
            )
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted", color=INK)
    ax.set_ylabel("Actual", color=INK)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.tick_params(colors=INK_SOFT)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_comparison(results, path):
    """Save grouped bars of macro-F1 (cross-validation vs test) for every model, one panel per feature set."""
    sets = list(results["feature_set"].unique())
    fig, axes = plt.subplots(1, len(sets), figsize=(5.3 * len(sets) + 0.4, 4.6), sharey=True, facecolor="white")
    axes = np.atleast_1d(axes)
    for ax, fs in zip(axes, sets):
        d = results[results["feature_set"] == fs].reset_index(drop=True)
        x = np.arange(len(d))
        w = 0.38
        b1 = ax.bar(x - w / 2 - 0.01, d["tuned_cv_f1"], w, color=BLUE, label="Cross-validation (train)")
        b2 = ax.bar(x + w / 2 + 0.01, d["test_f1"], w, color=ORANGE, label="Test set")
        for bars in (b1, b2):
            for b in bars:
                ax.text(
                    b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                    f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8, color=INK,
                )
        ax.set_xticks(x, [m.replace(" (", "\n(").replace(" Regression", "\nRegression").replace(" Boosting", "\nBoosting")
                          for m in d["model"]], fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_title(fs, color=INK, fontsize=11, loc="left")
        ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        style_axes(ax)
    axes[0].set_ylabel("Macro-F1", color=INK)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Macro-F1 by model: cross-validation vs held-out test set", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_importance(imp, title, path, top=15):
    """Save a horizontal bar chart of the `top` columns by permutation importance."""
    imp = imp.sort_values("importance_mean", ascending=False).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5), facecolor="white")
    ax.barh(imp.index, imp["importance_mean"], color=BLUE, height=0.7)
    ax.set_xlabel("Drop in macro-F1 when the column is shuffled", color=INK)
    # title goes on the figure (not the axes) so the long column names can't push it off the edge
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    """Run the whole pipeline: load -> split -> tune on train -> test once -> save."""
    ap = argparse.ArgumentParser(description="Train and compare dropout-prediction models.")
    ap.add_argument("data", nargs="?", default=str(HERE / "data" / "data.csv"),
                    help="path to the dataset csv (default: data/data.csv)")
    ap.add_argument("--quick", action="store_true", help="tiny grids, for a fast check that it runs")
    ap.add_argument("--out", default=str(HERE / "outputs"), help="folder for results (default: outputs/)")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "models").mkdir(parents=True, exist_ok=True)

    # ---- 1. load + quick checks
    df = load_data(args.data)
    print(f"rows: {len(df)}, columns: {df.shape[1]}")
    print(f"missing values: {int(df.isna().sum().sum())}, duplicate rows: {int(df.duplicated().sum())}")
    missing = [c for c in CAT_COLS if c not in df.columns]
    if missing or "target" not in df.columns:
        raise SystemExit(f"expected columns not found: {missing}\nI have: {list(df.columns)}")
    odd = sorted(set(df["target"]) - set(CLASSES))
    if odd:
        raise SystemExit(f"unexpected target labels: {odd}")
    print("class balance:\n", df["target"].value_counts().to_string(), "\n")

    base_cols = [c for c in df.columns if c != "target"]  # the 36 original columns
    df = add_engineered_features(df)

    # ---- 2. split first, before looking at anything else
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"train {len(X_train)} / test {len(X_test)}")
    print("train class share:", y_train.value_counts(normalize=True).round(3).to_dict())
    print("test  class share:", y_test.value_counts(normalize=True).round(3).to_dict(), "\n")

    # ---- feature sets
    # "enrolment only" = what the institution knows on day one.
    # "full" also has semester 1+2 results, which are much more useful but only exist later.
    # "engineered" = full + the 5 derived columns, to see if my own features add anything.
    feature_sets = {
        "Enrolment-time features only": [c for c in base_cols if not c.startswith("curricular_units")],
        "Full (adds semester 1 + 2 results)": base_cols,
        "Full + engineered features": base_cols + ENGINEERED,
    }
    tags = dict(zip(feature_sets, ["enrolment", "full", "engineered"]))

    cv = StratifiedKFold(n_splits=3 if args.quick else 5, shuffle=True, random_state=SEED)
    specs = model_specs(args.quick)

    # ---- 3. fit + tune on the training data only
    rows, fitted, grid_logs, train_reports, param_dump = [], {}, [], [], {}
    for fs_name, cols in feature_sets.items():
        cat_cols = [c for c in CAT_COLS if c in cols]
        num_cols = [c for c in cols if c not in cat_cols]
        for m_name, (est, scale, grid) in specs.items():
            t0 = time.time()
            pipe = Pipeline([("prep", make_prep(num_cols, cat_cols, scale)), ("clf", clone(est))])

            # score with the model's default settings first, so I can see what tuning adds
            default_scores = cross_val_score(
                pipe, X_train[cols], y_train, cv=cv, scoring="f1_macro", n_jobs=-1
            )

            if grid:
                gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True)
                gs.fit(X_train[cols], y_train)
                model, best = gs.best_estimator_, gs.best_params_
                tuned_cv = gs.cv_results_["mean_test_score"][gs.best_index_]
                tuned_std = gs.cv_results_["std_test_score"][gs.best_index_]
                # keep every grid combination's score so I can show how sensitive the model is
                log = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
                log.insert(0, "model", m_name)
                log.insert(0, "feature_set", fs_name)
                grid_logs.append(log)
            else:
                model = pipe.fit(X_train[cols], y_train)
                best, tuned_cv, tuned_std = {}, default_scores.mean(), default_scores.std()

            # cross validated ROC-AUC (one vs rest, macro averaged) for the tuned settings
            cv_auc = cross_val_score(
                clone(model), X_train[cols], y_train, cv=cv, scoring="roc_auc_ovr", n_jobs=-1
            ).mean()

            # how it does on data it has already seen (the training set)
            pred_tr = model.predict(X_train[cols])
            train_reports.append(f"=== {fs_name} | {m_name} ===")
            train_reports.append(classification_report(y_train, pred_tr, labels=CLASSES, zero_division=0))

            # full list of settings used (so I can see what the grid search picked, and also the defaults for the baseline)
            param_dump[f"{fs_name} | {m_name}"] = {
                "all_classifier_settings": model.named_steps["clf"].get_params(),
                "chosen_by_grid_search": {k.replace("clf__", ""): v for k, v in best.items()},
            }

            rows.append(
                {
                    "feature_set": fs_name,
                    "model": m_name,
                    "default_cv_f1": default_scores.mean(),
                    "tuned_cv_f1": tuned_cv,
                    "tuned_cv_f1_std": tuned_std,
                    "cv_roc_auc": cv_auc,
                    "train_f1": f1_score(y_train, pred_tr, average="macro"),
                    "train_acc": accuracy_score(y_train, pred_tr),
                    "tune_seconds": time.time() - t0,
                    "best_params": {k.replace("clf__", ""): v for k, v in best.items()},
                }
            )
            fitted[(fs_name, m_name)] = (model, cols)
            print(f"[{tags[fs_name]:<10}] {m_name:<20} cv {default_scores.mean():.3f} -> {tuned_cv:.3f}   ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)

    # ---- pick the winner per feature set using CV only (test set not involved)
    winners = {}
    for fs_name in feature_sets:
        d = res[(res["feature_set"] == fs_name) & (res["model"] != "Baseline (majority)")]
        winners[fs_name] = d.sort_values("tuned_cv_f1", ascending=False).iloc[0]["model"]
    print("\nbest by CV:", winners)

    # ---- 4. test set, once, now that every choice is made
    test_rows, report_lines, cms = [], [], {}
    for (fs_name, m_name), (model, cols) in fitted.items():
        assert list(model.classes_) == CLASSES  # so predict_proba columns line up with CLASSES
        pred = model.predict(X_test[cols])
        proba = model.predict_proba(X_test[cols])
        rec = recall_score(y_test, pred, average=None, labels=CLASSES, zero_division=0)
        prec = precision_score(y_test, pred, average=None, labels=CLASSES, zero_division=0)
        test_rows.append(
            {"test_f1": f1_score(y_test, pred, average="macro"),
             "test_acc": accuracy_score(y_test, pred),
             "test_roc_auc": roc_auc_score(y_test, proba, multi_class="ovr", average="macro", labels=CLASSES),
             **{f"test_precision_{c.lower()}": p for c, p in zip(CLASSES, prec)},
             **{f"test_recall_{c.lower()}": r for c, r in zip(CLASSES, rec)}}
        )
        cms[(fs_name, m_name)] = confusion_matrix(y_test, pred, labels=CLASSES)
        report_lines.append(f"=== {fs_name} | {m_name} ===")
        report_lines.append(classification_report(y_test, pred, labels=CLASSES, zero_division=0))
    res = pd.concat([res, pd.DataFrame(test_rows)], axis=1)
    res["overfit_gap"] = res["train_f1"] - res["tuned_cv_f1"]  # big gap = memorising the training set

    show = res.drop(columns=["best_params", "tune_seconds"]).round(3)
    print("\n", show.to_string(index=False), "\n")

    # ---- 5. save everything
    res.to_csv(out / "results.csv", index=False)
    (out / "classification_reports.txt").write_text("\n".join(report_lines))
    (out / "train_classification_reports.txt").write_text("\n".join(train_reports))
    pd.concat(grid_logs).to_csv(out / "grid_search_results.csv", index=False)
    (out / "model_parameters.json").write_text(json.dumps(param_dump, indent=2, default=str))
    plot_comparison(res, out / "model_comparison.png")

    for fs_name, m_name in winners.items():
        tag = tags[fs_name]
        model, cols = fitted[(fs_name, m_name)]
        joblib.dump(model, out / "models" / f"{tag}_{m_name.replace(' ', '_').lower()}.joblib")
        plot_confusion(
            cms[(fs_name, m_name)],
            f"{m_name}, {tag} features: % of each actual class\nlanded in each predicted class (test set)",
            out / f"confusion_{tag}.png",
        )

    # permutation importance for the best model on the full and engineered sets. Done after all the
    # decisions above, so it can't influence which model or settings I picked.
    for fs_name in list(feature_sets)[1:]:
        model, cols = fitted[(fs_name, winners[fs_name])]
        pi = permutation_importance(
            model, X_test[cols], y_test, scoring="f1_macro",
            n_repeats=2 if args.quick else 8, random_state=SEED, n_jobs=-1,
        )
        imp = pd.DataFrame({"importance_mean": pi.importances_mean, "importance_std": pi.importances_std}, index=cols)
        tag = tags[fs_name]
        imp.sort_values("importance_mean", ascending=False).to_csv(
            out / ("permutation_importance.csv" if tag == "full" else f"permutation_importance_{tag}.csv")
        )
        plot_importance(imp, f"{winners[fs_name]} ({tag} features): which columns matter most (test set)", out / f"importance_{tag}.png")

    print(f"saved to {out}")


if __name__ == "__main__":
    main()
