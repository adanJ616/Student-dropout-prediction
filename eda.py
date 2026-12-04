
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import chi2_contingency, kruskal

from train_models import CAT_COLS, CLASSES, HERE, INK, INK_SOFT, load_data, split_data, style_axes

# one fixed colour per class, used in every chart (colour follows the class, never its rank)
CLASS_COL = {"Dropout": "#f47230", "Enrolled": "#00b894", "Graduate": "#257de0"}
DIVERGING = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])

# course codes -> names (from the dataset's variable table on UCI)
COURSES = {
    33: "Biofuel Production Tech.", 171: "Animation & Multimedia Design", 8014: "Social Service (evening)",
    9003: "Agronomy", 9070: "Communication Design", 9085: "Veterinary Nursing",
    9119: "Informatics Engineering", 9130: "Equinculture", 9147: "Management",
    9238: "Social Service", 9254: "Tourism", 9500: "Nursing", 9556: "Oral Hygiene",
    9670: "Advertising & Marketing Mgmt", 9773: "Journalism & Communication",
    9853: "Basic Education", 9991: "Management (evening)",
}

DESCRIPTIONS = {
    "marital_status": "Student's marital status (single, married, widower, divorced, facto union, legally separated)",
    "application_mode": "How the student applied (e.g. general contingent, over 23 years old, transfer, international)",
    "application_order": "Order of choice for this course, 0 = first choice ... 9 = last choice",
    "course": "Degree programme enrolled on (17 programmes)",
    "daytime_evening_attendance": "1 = daytime classes, 0 = evening classes",
    "previous_qualification": "Highest qualification held before enrolling",
    "previous_qualification_grade": "Grade of that previous qualification (0-200)",
    "nacionality": "Student's nationality (spelling as in the dataset)",
    "mother_s_qualification": "Mother's education level",
    "father_s_qualification": "Father's education level",
    "mother_s_occupation": "Mother's occupation category",
    "father_s_occupation": "Father's occupation category",
    "admission_grade": "Grade used for admission (0-200)",
    "displaced": "1 = student lives away from home (displaced)",
    "educational_special_needs": "1 = student has special educational needs",
    "debtor": "1 = student owes money to the institution",
    "tuition_fees_up_to_date": "1 = tuition fees paid up to date",
    "gender": "1 = male, 0 = female",
    "scholarship_holder": "1 = holds a scholarship",
    "age_at_enrollment": "Age (years) when the student enrolled",
    "international": "1 = international student",
    "unemployment_rate": "National unemployment rate (%) at the time",
    "inflation_rate": "National inflation rate (%) at the time",
    "gdp": "National GDP figure at the time",
    "target": "Outcome at the end of the normal course duration: Dropout, Enrolled or Graduate",
}
for _s, _n in (("1st", "1"), ("2nd", "2")):
    DESCRIPTIONS.update({
        f"curricular_units_{_s}_sem_credited": f"Semester {_n}: units credited (recognised from earlier study)",
        f"curricular_units_{_s}_sem_enrolled": f"Semester {_n}: units the student enrolled in",
        f"curricular_units_{_s}_sem_evaluations": f"Semester {_n}: number of evaluations (exams/assessments) taken",
        f"curricular_units_{_s}_sem_approved": f"Semester {_n}: units passed",
        f"curricular_units_{_s}_sem_grade": f"Semester {_n}: average grade (0-20)",
        f"curricular_units_{_s}_sem_without_evaluations": f"Semester {_n}: units with no evaluation taken",
    })

# readable labels for the 0/1 columns (coding as documented on the UCI page)
BINARY_LABELS = {
    "tuition_fees_up_to_date": ("No", "Yes"),
    "debtor": ("No", "Yes"),
    "scholarship_holder": ("No", "Yes"),
    "gender": ("Female", "Male"),
    "displaced": ("No", "Yes"),
    "daytime_evening_attendance": ("Evening", "Daytime"),
    "international": ("No", "Yes"),
    "educational_special_needs": ("No", "Yes"),
}


def kind_of(col, s):
    """Classify a column as categorical / binary / ordinal / numerical, for the data dictionary."""
    if col == "target":
        return "categorical (target)"
    if col in CAT_COLS:
        return "categorical (nominal code)"
    if col == "application_order":
        return "ordinal"
    if s.nunique() == 2:
        return "binary"
    if "grade" in col or col in ("unemployment_rate", "inflation_rate", "gdp"):
        return "numerical (continuous)"
    return "numerical (count / discrete)"


def data_dictionary(train):
    """One row per column: type, description, number of distinct values and range (training rows)."""
    rows = []
    for c in train.columns:
        s = train[c]
        numeric = pd.api.types.is_numeric_dtype(s)
        rows.append({
            "column": c,
            "kind": kind_of(c, s),
            "description": DESCRIPTIONS.get(c, ""),
            "n_unique": s.nunique(),
            "min": s.min() if numeric else "",
            "max": s.max() if numeric else "",
            "mean": round(s.mean(), 3) if numeric else "",
        })
    return pd.DataFrame(rows)


def quality_checks(train, num_cols):
    """Look for nulls, duplicates, constant columns, outliers and impossible values."""
    rows = []

    def add(check, count, note=""):
        rows.append({"check": check, "count": int(count), "share_of_rows": round(count / len(train), 4), "note": note})

    add("missing values (all cells)", train.isna().sum().sum())
    add("duplicate rows", train.duplicated().sum())
    add("constant columns", sum(train[c].nunique() <= 1 for c in train.columns))

    # impossible / suspicious combinations in the semester columns
    for s in ("1st", "2nd"):
        p = f"curricular_units_{s}_sem_"
        add(f"{s} sem: approved > enrolled", (train[p + "approved"] > train[p + "enrolled"]).sum(),
            "passed more units than enrolled in (could be credited units)")
        add(f"{s} sem: approved > 0 but 0 evaluations", ((train[p + "approved"] > 0) & (train[p + "evaluations"] == 0)).sum(),
            "passed units without any recorded evaluation")
        add(f"{s} sem: grade > 0 but 0 approved", ((train[p + "grade"] > 0) & (train[p + "approved"] == 0)).sum())
        add(f"{s} sem: enrolled in 0 units", (train[p + "enrolled"] == 0).sum(),
            "no academic record for the semester (often students who left immediately)")
        add(f"{s} sem: grade outside 0-20", ((train[p + "grade"] < 0) | (train[p + "grade"] > 20)).sum())
    add("enrolled in 0 units in BOTH semesters",
        ((train["curricular_units_1st_sem_enrolled"] == 0) & (train["curricular_units_2nd_sem_enrolled"] == 0)).sum())
    add("admission grade outside 0-200", ((train["admission_grade"] < 0) | (train["admission_grade"] > 200)).sum())
    add("previous qualification grade outside 0-200",
        ((train["previous_qualification_grade"] < 0) | (train["previous_qualification_grade"] > 200)).sum())
    add("age at enrolment > 50", (train["age_at_enrollment"] > 50).sum(), "rare but plausible mature students")

    # 1.5 x IQR outlier rule for the genuinely numeric (non-binary) columns
    for c in num_cols:
        q1, q3 = train[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = ((train[c] < q1 - 1.5 * iqr) | (train[c] > q3 + 1.5 * iqr)).sum() if iqr > 0 else 0
        add(f"IQR outliers: {c}", n_out, "outside 1.5 x IQR; kept (real values, not errors)" if n_out else "")
    return pd.DataFrame(rows)


def plot_class_balance(train, path):
    """Bar chart of how many training students are in each class (Q1)."""
    counts = train["target"].value_counts().reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(5.6, 4), facecolor="white")
    bars = ax.bar(CLASSES, counts.values, color=[CLASS_COL[c] for c in CLASSES], width=0.6)
    for b, n in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, n + 25, f"{n}\n({n / counts.sum():.0%})",
                ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_ylabel("Students (training set)", color=INK)
    ax.set_title("Graduates are about half the data; Enrolled is the smallest class", color=INK, fontsize=11, loc="left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_numeric_boxes(train, cols, path):
    """Box plots of key numeric features split by class (Q3, Q6)."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), facecolor="white")
    for ax, c in zip(axes.ravel(), cols):
        data = [train.loc[train["target"] == k, c] for k in CLASSES]
        bp = ax.boxplot(data, tick_labels=CLASSES, patch_artist=True, widths=0.6,
                        flierprops=dict(marker="o", markersize=2.5, markerfacecolor="#999999", markeredgecolor="none"),
                        medianprops=dict(color=INK, linewidth=1.5))
        for patch, k in zip(bp["boxes"], CLASSES):
            patch.set_facecolor(CLASS_COL[k])
            patch.set_edgecolor("white")
        ax.set_title(c.replace("curricular_units_", "").replace("_", " "), color=INK, fontsize=10, loc="left")
        ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        style_axes(ax)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Academic results separate the classes far more than admission grades or age",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_stacked_shares(train, path):
    """100% stacked bars of the class mix for each category of the 0/1 columns (Q5, Q6)."""
    cols = list(BINARY_LABELS)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), sharey=True, facecolor="white")
    chi_rows = []
    for ax, c in zip(axes.ravel(), cols):
        ct = pd.crosstab(train[c], train["target"]).reindex(columns=CLASSES, fill_value=0).sort_index()
        chi2, p, dof, _ = chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))  # Cramer's V = effect size 0..1
        chi_rows.append({"variable": c, "chi2": chi2, "dof": dof, "p_value": p, "cramers_v": v})
        share = ct.div(ct.sum(axis=1), axis=0)
        bottom = np.zeros(len(ct))
        for k in CLASSES:  # Dropout sits on the baseline so its height is easy to compare across bars
            ax.bar(range(len(ct)), share[k], bottom=bottom, color=CLASS_COL[k], width=0.6,
                   edgecolor="white", linewidth=1.2)
            if k == "Dropout":
                for i, val in enumerate(share[k]):
                    ax.text(i, val / 2, f"{val:.0%}", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
            bottom += share[k].values
        names = BINARY_LABELS[c]
        ax.set_xticks(range(len(ct)), [f"{names[int(i)]}\n(n={n})" for i, n in zip(ct.index, ct.sum(axis=1))], fontsize=8)
        ax.set_title(f"{c.replace('_', ' ')}\nCramér's V = {v:.2f}", color=INK, fontsize=10, loc="left")
        style_axes(ax)
    axes[0, 0].set_ylabel("Share of students", color=INK)
    axes[1, 0].set_ylabel("Share of students", color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COL[k]) for k in CLASSES]
    fig.legend(handles, CLASSES, loc="upper right", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Unpaid fees and no scholarship go with much higher dropout; labelled % = Dropout share",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return pd.DataFrame(chi_rows).sort_values("cramers_v", ascending=False)


def plot_course_outcomes(train, path):
    """Class mix per course, sorted by dropout rate (Q6)."""
    ct = pd.crosstab(train["course"], train["target"]).reindex(columns=CLASSES, fill_value=0)
    share = ct.div(ct.sum(axis=1), axis=0).sort_values("Dropout")
    n = ct.sum(axis=1)
    labels = [f"{COURSES.get(int(c), c)} (n={n[c]})" for c in share.index]
    fig, ax = plt.subplots(figsize=(9, 6.5), facecolor="white")
    left = np.zeros(len(share))
    for k in CLASSES:
        ax.barh(labels, share[k], left=left, color=CLASS_COL[k], edgecolor="white", linewidth=1.2, height=0.7, label=k)
        left += share[k].values
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of students in the course", color=INK)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
    fig.suptitle("Dropout varies hugely by course (sorted by dropout share)", color=INK, fontsize=12, x=0.01, ha="left")
    style_axes(ax)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_zero_units(train, path):
    """Share of students per class who passed zero units in each semester (Q4)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4), facecolor="white")
    x = np.arange(2)
    w = 0.26
    for i, k in enumerate(CLASSES):
        d = train[train["target"] == k]
        vals = [(d["curricular_units_1st_sem_approved"] == 0).mean(), (d["curricular_units_2nd_sem_approved"] == 0).mean()]
        bars = ax.bar(x + (i - 1) * (w + 0.02), vals, w, color=CLASS_COL[k], label=k)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.0%}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, ["Semester 1", "Semester 2"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share with 0 approved units", color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Many dropouts pass nothing, especially by semester 2", color=INK, fontsize=11, loc="left")
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_corr_heatmap(corr, path):
    """Correlation matrix of the numeric columns (Q7). Blue = negative, red = positive."""
    fig, ax = plt.subplots(figsize=(10, 8.6), facecolor="white")
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    names = [c.replace("curricular_units_", "cu_").replace("_sem", "").replace("_", " ") for c in corr.columns]
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Pearson correlation", color=INK)
    ax.set_title("Semester 1 and 2 columns are strongly correlated with each other", color=INK, fontsize=12, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_target_corr(tc, path, top=12):
    """Bar chart: correlation of each numeric feature with 'is a dropout' (Q8)."""
    d = tc.reindex(tc["dropout"].abs().sort_values(ascending=False).head(top).index).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5), facecolor="white")
    ax.barh([c.replace("curricular_units_", "cu_") for c in d.index], d["dropout"],
            color=[CLASS_COL["Dropout"] if v > 0 else "#257de0" for v in d["dropout"]], height=0.7)
    ax.axvline(0, color="#999999", linewidth=0.8)
    ax.set_xlabel("Correlation with being a Dropout (1 = dropout, 0 = otherwise)", color=INK)
    ax.set_title("Strongest numeric links to dropping out", color=INK, fontsize=11, loc="left")
    ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    """Run every EDA step on the training split and save tables + charts."""
    ap = argparse.ArgumentParser(description="EDA on the training split only.")
    ap.add_argument("data", nargs="?", default=str(HERE / "data" / "data.csv"))
    ap.add_argument("--out", default=str(HERE / "outputs" / "eda"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    # split first, then only ever look at the training rows
    train_X, _test_X, train_y, _test_y = split_data(load_data(args.data))
    train = train_X.copy()
    train["target"] = train_y
    print(f"EDA on {len(train)} training rows (test rows are never touched)\n")

    # columns that are real numbers (not code columns, not 0/1 flags, not the target)
    num_cols = [c for c in train.columns
                if c not in CAT_COLS and c != "target" and train[c].nunique() > 2]

    # ---- data dictionary (template 1.1)
    dd = data_dictionary(train)
    dd.to_csv(out / "data_dictionary.csv", index=False)
    print("DATA DICTIONARY\n", dd[["column", "kind", "n_unique", "min", "max"]].to_string(index=False), "\n")

    # ---- Q1 class balance
    plot_class_balance(train, out / "class_balance.png")
    print("Q1 class counts:\n", train["target"].value_counts().to_string(), "\n")

    # ---- Q2 quality checks
    qc = quality_checks(train, num_cols)
    qc.to_csv(out / "quality_checks.csv", index=False)
    print("Q2 QUALITY CHECKS (non-zero rows)\n", qc[qc["count"] > 0].to_string(index=False), "\n")

    # ---- Q3 academic results by class: summary table + Kruskal-Wallis test
    rows = []
    for c in num_cols:
        groups = [train.loc[train["target"] == k, c] for k in CLASSES]
        h, p = kruskal(*groups)  # non-parametric: are the 3 groups drawn from the same distribution?
        rows.append({"feature": c,
                     **{f"mean_{k.lower()}": g.mean() for k, g in zip(CLASSES, groups)},
                     **{f"median_{k.lower()}": g.median() for k, g in zip(CLASSES, groups)},
                     "kruskal_H": h, "p_value": p})
    summ = pd.DataFrame(rows).sort_values("kruskal_H", ascending=False)
    summ.to_csv(out / "numeric_summary_by_class.csv", index=False)
    print("Q3 NUMERIC FEATURES BY CLASS (sorted by how strongly they separate the classes)\n",
          summ[["feature", "mean_dropout", "mean_enrolled", "mean_graduate", "kruskal_H", "p_value"]].round(3).head(12).to_string(index=False), "\n")
    box_cols = ["curricular_units_1st_sem_approved", "curricular_units_2nd_sem_approved",
                "curricular_units_1st_sem_grade", "curricular_units_2nd_sem_grade",
                "admission_grade", "previous_qualification_grade", "age_at_enrollment", "unemployment_rate"]
    plot_numeric_boxes(train, box_cols, out / "numeric_by_class.png")

    # ---- Q4 zero approved units
    plot_zero_units(train, out / "zero_approved_units.png")
    for s in ("1st", "2nd"):
        z = train.groupby("target")[f"curricular_units_{s}_sem_approved"].apply(lambda x: (x == 0).mean()).round(3)
        print(f"Q4 share with 0 approved units, {s} semester:", z.to_dict())
    print()

    # ---- Q5 / Q6 categorical vs outcome
    chi = plot_stacked_shares(train, out / "categorical_vs_outcome.png")
    chi.to_csv(out / "chi_square_categorical.csv", index=False)
    print("Q5/Q6 CHI-SQUARE (0/1 columns vs target)\n", chi.round(4).to_string(index=False), "\n")
    plot_course_outcomes(train, out / "course_outcomes.png")
    cr = pd.crosstab(train["course"], train["target"], normalize="index")["Dropout"].sort_values(ascending=False)
    print("Dropout share by course (top/bottom):\n", cr.rename(index=lambda c: COURSES.get(int(c), c)).round(3).iloc[[0, 1, 2, -3, -2, -1]].to_string(), "\n")

    # ---- Q7 correlations between numeric features
    corr = train[num_cols].corr()
    plot_corr_heatmap(corr, out / "correlation_heatmap.png")
    pairs = (corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
             .rename("pearson_r").reset_index().rename(columns={"level_0": "feature_a", "level_1": "feature_b"}))
    pairs = pairs[pairs["pearson_r"].abs() >= 0.7].sort_values("pearson_r", key=abs, ascending=False)
    pairs.to_csv(out / "high_correlation_pairs.csv", index=False)
    print("Q7 PAIRS WITH |r| >= 0.7\n", pairs.round(3).to_string(index=False), "\n")

    # ---- Q8 correlation of each numeric / binary feature with each class indicator
    ind = pd.get_dummies(train["target"]).astype(float)
    feat = train.drop(columns=CAT_COLS + ["target"])
    tc = pd.DataFrame({k.lower(): feat.corrwith(ind[k]) for k in CLASSES})
    tc.sort_values("dropout", key=abs, ascending=False).to_csv(out / "feature_target_correlations.csv")
    plot_target_corr(tc, out / "correlation_with_dropout.png")
    print("Q8 TOP CORRELATIONS WITH DROPOUT\n", tc["dropout"].sort_values(key=abs, ascending=False).head(8).round(3).to_string(), "\n")

    print(f"saved to {out}")


if __name__ == "__main__":
    main()
