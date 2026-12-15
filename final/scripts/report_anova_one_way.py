"""One-way ANOVA of ln(power) across memory type groups (section 4.3, question Q3).

The response is the log of the rated maximum power, as planned in section 2.2;
the factor is ``memory_type_group`` without the mixed "Other" group. Besides the
classic F-test the script runs the checks and cross-checks of the method plan
(Levene, residual Q-Q plot, Welch ANOVA, Kruskal-Wallis, Games-Howell with
Tukey HSD as a cross-check) and one
screening number: how much of ln(power) memory type still explains once
bandwidth and segment are known.

Usage (from final/, with PYTHONPATH=src):
    python scripts/report_anova_one_way.py

Outputs:
    generated/anova_one_numbers.tex   numbers quoted in the text, as macros
    generated/anova_one_groups.tex    rows of the per-group table
    generated/anova_one_tukey.tex     rows of the Games-Howell table
    figures/anova_one_residual_qq.pdf normal Q-Q plot of the ANOVA residuals
"""

import itertools
import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.oneway import anova_oneway

from gpu_power_final import paths
from gpu_power_final.preprocess import OTHER, load_analysis

mpl.use("Agg")
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 9,
    }
)

logger = logging.getLogger("report_anova_one_way")

GENERATED = paths.ROOT / "generated"
FIGURES = paths.ROOT / "figures"
NUMBERS_OUTPUT = GENERATED / "anova_one_numbers.tex"
GROUPS_OUTPUT = GENERATED / "anova_one_groups.tex"
TUKEY_OUTPUT = GENERATED / "anova_one_tukey.tex"
QQ_OUTPUT = FIGURES / "anova_one_residual_qq.pdf"

GROUP_ORDER = ["DDR2", "DDR3", "GDDR3", "GDDR5", "GDDR5X"]
# Macro names cannot contain digits.
GROUP_MACRO = {
    "DDR2": "DdrTwo",
    "DDR3": "DdrThree",
    "GDDR3": "GddrThree",
    "GDDR5": "GddrFive",
    "GDDR5X": "GddrFiveX",
}
ALPHA = 0.05


def decimal(value: float, digits: int = 1) -> str:
    """Number with a fixed number of decimals and a decimal comma."""
    return f"{value:.{digits}f}".replace(".", ",")


def math_decimal(value: float, digits: int = 2) -> str:
    """Decimal comma that keeps its spacing inside LaTeX math mode."""
    return decimal(value, digits).replace(",", "{,}")


def table_decimal(value: float, digits: int = 2) -> str:
    """Decimal for a table cell, with a true minus sign for negative values."""
    return "$" + math_decimal(value, digits) + "$"


def p_bound(value: float) -> str:
    """P-value for the text: a bound below 0.001, otherwise three decimals."""
    return "$< 0{,}001$" if value < 0.001 else f"$= {math_decimal(value, 3)}$"


def p_cell(value: float) -> str:
    """P-value for a table cell."""
    return "$<0{,}001$" if value < 0.001 else table_decimal(value, 3)


def load() -> tuple[pd.DataFrame, int]:
    """Cards of the five named memory groups with ln(power); also the Other count."""
    data = load_analysis()
    other = int(data["memory_type_group"].eq(OTHER).sum())
    data = data[data["memory_type_group"].isin(GROUP_ORDER)].copy()
    data["group"] = pd.Categorical(
        data["memory_type_group"].astype(str), categories=GROUP_ORDER
    )
    data["log_power"] = np.log(data["max_power_w"].astype("float64"))
    data["log_bandwidth"] = np.log(data["memory_bandwidth_gb_s"].astype("float64"))
    data["laptop"] = data["segment"].eq("Laptop").astype(int)
    data["arch"] = data["architecture"].astype(str)
    return data, other


def group_rows(data: pd.DataFrame) -> tuple[str, dict[str, str]]:
    """Per-group table rows and the per-group numbers quoted in the text."""
    rows, numbers = [], {}
    for group in GROUP_ORDER:
        cell = data[data["group"] == group]
        log_power = cell["log_power"]
        name = GROUP_MACRO[group]
        numbers[f"N{name}"] = str(len(cell))
        numbers[f"Gmean{name}"] = decimal(np.exp(log_power.mean()), 0)
        numbers[f"Chips{name}"] = str(cell["arch"].nunique())
        rows.append(
            " & ".join(
                [
                    group,
                    str(len(cell)),
                    str(cell["arch"].nunique()),
                    table_decimal(log_power.mean()),
                    table_decimal(log_power.std()),
                    decimal(np.exp(log_power.mean()), 0),
                    decimal(100 * cell["laptop"].mean(), 1),
                ]
            )
            + r" \\"
        )
    return "\n".join(rows) + "\n", numbers


def games_howell(data: pd.DataFrame) -> pd.DataFrame:
    """Games-Howell pairwise comparisons, which do not assume equal variances.

    For groups i and j the statistic is the studentized range
    q = |d| / sqrt((s_i^2/n_i + s_j^2/n_j) / 2) with Welch degrees of freedom;
    the difference d is the later group in GROUP_ORDER minus the earlier one.
    """
    summary = data.groupby("group", observed=True)["log_power"].agg(
        ["mean", "var", "size"]
    )
    k = len(GROUP_ORDER)
    rows = []
    for first, second in itertools.combinations(GROUP_ORDER, 2):
        a, b = summary.loc[first], summary.loc[second]
        diff = b["mean"] - a["mean"]
        va, vb = a["var"] / a["size"], b["var"] / b["size"]
        se = np.sqrt((va + vb) / 2)
        df = (va + vb) ** 2 / (va**2 / (a["size"] - 1) + vb**2 / (b["size"] - 1))
        q_crit = stats.studentized_range.ppf(1 - ALPHA, k, df)
        rows.append(
            {
                "first": first,
                "second": second,
                "diff": diff,
                "low": diff - q_crit * se,
                "high": diff + q_crit * se,
                "p": float(stats.studentized_range.sf(abs(diff) / se, k, df)),
            }
        )
    return pd.DataFrame(rows)


def tukey_reject(data: pd.DataFrame) -> dict[frozenset[str], bool]:
    """Whether Tukey HSD separates each pair, keyed by the pair of groups."""
    tukey = pairwise_tukeyhsd(data["log_power"], data["group"].astype(str), ALPHA)
    table = pd.DataFrame(tukey.summary().data[1:], columns=tukey.summary().data[0])
    return {
        frozenset((a, b)): str(r) == "True"
        for a, b, r in zip(
            table["group1"], table["group2"], table["reject"], strict=True
        )
    }


def comparison_rows(data: pd.DataFrame) -> tuple[str, dict[str, str]]:
    """Games-Howell table rows and the counts quoted in the text."""
    howell = games_howell(data)
    tukey = tukey_reject(data)
    rows = []
    for row in howell.itertuples():
        rows.append(
            " & ".join(
                [
                    f"{row.second} -- {row.first}",
                    table_decimal(row.diff),
                    f"[{math_decimal(row.low)};\\ {math_decimal(row.high)}]".join("$$"),
                    decimal(100 * (np.exp(row.diff) - 1), 0),
                    p_cell(row.p),
                ]
            )
            + r" \\"
        )
    howell_reject = howell["p"] < ALPHA
    agree = sum(
        bool(rej) == tukey[frozenset((f, s))]
        for f, s, rej in zip(
            howell["first"], howell["second"], howell_reject, strict=True
        )
    )
    not_sig = [
        f"{f}--{s}"
        for f, s, rej in zip(
            howell["first"], howell["second"], howell_reject, strict=True
        )
        if not rej
    ]
    return "\n".join(rows) + "\n", {
        "PostPairs": str(len(howell)),
        "PostSignificant": str(int(howell_reject.sum())),
        "PostNonSigList": ", ".join(not_sig) or "--",
        "TukeySignificant": str(sum(tukey.values())),
        "TukeyAgree": str(agree),
    }


def test_numbers(data: pd.DataFrame) -> dict[str, str]:
    """F-test, assumption checks, cross-checks, effect size and screening share."""
    groups = [data.loc[data["group"] == g, "log_power"] for g in GROUP_ORDER]
    model = smf.ols("log_power ~ C(group)", data).fit()
    f_stat, f_p = stats.f_oneway(*groups)
    ss_between = model.ess
    ss_total = model.ess + model.ssr
    eta = ss_between / ss_total
    omega = (ss_between - (len(groups) - 1) * model.mse_resid) / (
        ss_total + model.mse_resid
    )
    levene = stats.levene(*groups, center="median")
    welch = anova_oneway(groups, use_var="unequal")
    kruskal = stats.kruskal(*groups)
    residuals = model.resid
    sds = [g.std() for g in groups]

    # Screening: share of ln(power) memory type adds once bandwidth and segment
    # are in, as a partial eta squared of the extra term.
    base = smf.ols("log_power ~ log_bandwidth + laptop", data).fit()
    full = smf.ols("log_power ~ log_bandwidth + laptop + C(group)", data).fit()
    partial = (base.ssr - full.ssr) / base.ssr
    added = full.compare_f_test(base)
    clustered = smf.ols("log_power ~ log_bandwidth + laptop + C(group)", data).fit(
        cov_type="cluster", cov_kwds={"groups": data["arch"]}
    )
    names = [name for name in clustered.params.index if name.startswith("C(group)")]
    wald = clustered.wald_test(
        np.eye(len(clustered.params))[
            [list(clustered.params.index).index(n) for n in names]
        ],
        scalar=True,
    )
    return {
        "N": str(len(data)),
        "Groups": str(len(groups)),
        "DfBetween": str(len(groups) - 1),
        "DfWithin": str(len(data) - len(groups)),
        "F": math_decimal(f_stat, 1),
        "P": p_bound(f_p),
        "EtaSq": math_decimal(eta, 2),
        "EtaPct": decimal(100 * eta, 0),
        "OmegaSq": math_decimal(omega, 2),
        "LeveneW": math_decimal(levene.statistic, 1),
        "LeveneP": p_bound(levene.pvalue),
        "SdMin": math_decimal(min(sds), 2),
        "SdMax": math_decimal(max(sds), 2),
        "SdRatio": math_decimal(max(sds) / min(sds), 1),
        "WelchF": math_decimal(welch.statistic, 1),
        "WelchP": p_bound(welch.pvalue),
        "KruskalH": math_decimal(kruskal.statistic, 1),
        "KruskalP": p_bound(kruskal.pvalue),
        "ResidSkew": math_decimal(stats.skew(residuals), 2),
        "ResidKurt": math_decimal(stats.kurtosis(residuals), 2),
        "ShapiroP": p_bound(stats.shapiro(residuals).pvalue),
        "Chips": str(data["arch"].nunique()),
        "BaseRsq": math_decimal(base.rsquared, 3),
        "FullRsq": math_decimal(full.rsquared, 3),
        "PartialEtaPct": decimal(100 * partial, 1),
        "AddedRsqPoints": decimal(100 * (full.rsquared - base.rsquared), 1),
        "AddedF": math_decimal(float(added[0]), 1),
        "AddedP": p_bound(float(added[1])),
        "AddedClusterP": p_bound(float(wald.pvalue)),
    }


def plot_residual_qq(data: pd.DataFrame, path: Path) -> None:
    """Normal Q-Q plot of the one-way ANOVA residuals."""
    residuals = smf.ols("log_power ~ C(group)", data).fit().resid
    figure, axis = plt.subplots(figsize=(3.4, 2.8))
    (theory, sample), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
    axis.scatter(theory, sample, s=5, alpha=0.5, color="#3b6ea5", linewidths=0)
    axis.plot(theory, slope * theory + intercept, color="#c0392b", linewidth=1)
    axis.set_xlabel("Phân vị chuẩn lý thuyết")
    axis.set_ylabel("Phần dư (ln P)")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def write_macros(numbers: dict[str, str], path: Path) -> None:
    """Write each number as a LaTeX macro named AnovaOne plus its key."""
    lines = [
        f"\\newcommand{{\\AnovaOne{key}}}{{{value}}}" for key, value in numbers.items()
    ]
    header = "% Generated by final/scripts/report_anova_one_way.py; do not edit.\n"
    path.write_text(header + "\n".join(lines) + "\n")


def main() -> None:
    """Compute the one-way ANOVA outputs and write them."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data, other = load()
    groups_tex, numbers = group_rows(data)
    tukey_tex, tukey_numbers = comparison_rows(data)
    numbers |= tukey_numbers | test_numbers(data)
    numbers["OtherN"] = str(other)
    GENERATED.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    write_macros(numbers, NUMBERS_OUTPUT)
    GROUPS_OUTPUT.write_text(groups_tex)
    TUKEY_OUTPUT.write_text(tukey_tex)
    plot_residual_qq(data, QQ_OUTPUT)
    logger.info("Wrote %d macros, 2 tables and 1 figure", len(numbers))


if __name__ == "__main__":
    main()
