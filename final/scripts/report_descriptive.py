"""Descriptive statistics for section 4.1 of the revised report.

Every number quoted in the text is written as a LaTeX macro, and the figures are
saved as PDF, so the section is regenerated with the data instead of typed by hand.
Only the output and the candidate explanatory variables of section 1.4 are described.

Usage (from the repository root):
    .venv/bin/python final/scripts/report_descriptive.py

Outputs:
    final/generated/descriptive_numbers.tex      numbers quoted in the text
    final/generated/descriptive_summary_rows.tex body of the summary table
    final/figures/desc_power_distribution.pdf    P and ln P histograms with Q-Q plots
    final/figures/desc_power_by_group.pdf        ln P by segment, maker, memory type
    final/figures/desc_power_vs_specs.pdf        ln P against the numeric candidates
"""

import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from gpu_power_final import paths
from gpu_power_final.preprocess import load_analysis

mpl.use("Agg")
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 9,
    }
)

logger = logging.getLogger("report_descriptive")

FINAL = paths.ROOT
GENERATED = FINAL / "generated"
FIGURES = FINAL / "figures"

AUX_POWER_LIMIT_W = 75.0
# Cards below this rating form the long left tail of ln P.
LOW_POWER_W = 20.0
MAKER_ORDER = ["Nvidia", "AMD", "ATI"]
SEGMENT_ORDER = ["Desktop", "Laptop"]
MEMORY_ORDER = ["DDR2", "DDR3", "GDDR3", "GDDR5", "GDDR5X", "Other"]
# LaTeX command names cannot contain digits.
MEMORY_MACRO_NAMES = {
    "DDR2": "DdrTwo",
    "DDR3": "DdrThree",
    "GDDR3": "GddrThree",
    "GDDR5": "GddrFive",
    "GDDR5X": "GddrFiveX",
    "Other": "Other",
}

# Numeric candidates: column, label in the summary table, unit, log scale in the model.
NUMERIC = [
    ("max_power_w", r"Công suất tối đa $P$", "W", True),
    ("memory_bandwidth_gb_s", r"Băng thông bộ nhớ $B$", "GB/s", True),
    ("process_nm", r"Tiến trình $L$", "nm", False),
    ("memory_gb", r"Dung lượng bộ nhớ $M$", "GB", True),
]


def decimal(value: float, digits: int = 1) -> str:
    """Number with a fixed number of decimals and a decimal comma."""
    return f"{value:.{digits}f}".replace(".", ",")


def table_decimal(value: float, digits: int = 2) -> str:
    """Decimal for a table cell, with a true minus sign for negative values."""
    return "$" + f"{value:.{digits}f}".replace(".", "{,}") + "$"


def math_decimal(value: float, digits: int = 2) -> str:
    """Decimal comma that keeps its spacing inside LaTeX math mode."""
    return decimal(value, digits).replace(",", "{,}")


def percent(part: float, whole: float) -> str:
    """Percentage of a whole, one decimal, decimal comma."""
    return decimal(100 * part / whole, 1)


def load() -> pd.DataFrame:
    """Analysis dataset with memory in GB and the log of power added."""
    data = load_analysis()
    data["memory_gb"] = data["memory_mb"] / 1024
    data["log_power"] = np.log(data["max_power_w"].astype(float))
    return data


def summary_rows(data: pd.DataFrame) -> str:
    """LaTeX rows: n, mean, SD, quartiles, range and skewness, raw and log scale."""
    lines = []
    for column, label, unit, uses_log in NUMERIC:
        values = data[column].astype(float)
        q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
        log_skew = table_decimal(stats.skew(np.log(values))) if uses_log else "--"
        cells = [
            f"{label} ({unit})",
            decimal(values.mean(), 1),
            decimal(values.std(), 1),
            decimal(values.min(), 1),
            decimal(q1, 1),
            decimal(median, 1),
            decimal(q3, 1),
            decimal(values.max(), 1),
            table_decimal(stats.skew(values)),
            log_skew,
        ]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def group_numbers(data: pd.DataFrame) -> dict[str, str]:
    """Median power and spread of ln P by segment, maker and memory type."""
    numbers: dict[str, str] = {}
    for segment in SEGMENT_ORDER:
        rows = data[data["segment"] == segment]
        numbers[f"Median{segment}"] = decimal(rows["max_power_w"].median(), 0)
        numbers[f"N{segment}"] = str(len(rows))
        numbers[f"LogSd{segment}"] = math_decimal(rows["log_power"].std())
        numbers[f"Sd{segment}"] = decimal(rows["max_power_w"].std(), 1)
    desktop_sd = data.loc[data["segment"] == "Desktop", "max_power_w"].std()
    laptop_sd = data.loc[data["segment"] == "Laptop", "max_power_w"].std()
    numbers["SdRatio"] = math_decimal(desktop_sd / laptop_sd, 1)
    for maker in MAKER_ORDER:
        rows = data[data["manufacturer"] == maker]
        numbers[f"Median{maker}"] = decimal(rows["max_power_w"].median(), 0)
        numbers[f"N{maker}"] = str(len(rows))
        desktop = rows[rows["segment"] == "Desktop"]
        numbers[f"MedianDesktop{maker}"] = decimal(desktop["max_power_w"].median(), 0)
    for maker in ["Nvidia", "AMD"]:
        laptop = data[(data["manufacturer"] == maker) & (data["segment"] == "Laptop")]
        numbers[f"MedianLaptop{maker}"] = decimal(laptop["max_power_w"].median(), 0)
    for memory in MEMORY_ORDER:
        rows = data[data["memory_type_group"] == memory]
        key = MEMORY_MACRO_NAMES[memory]
        numbers[f"Median{key}"] = decimal(rows["max_power_w"].median(), 0)
        numbers[f"N{key}"] = str(len(rows))
        numbers[f"MeanYear{key}"] = decimal(
            rows["release_year"].astype(float).mean(), 0
        )
        laptop_rows = (rows["segment"] == "Laptop").sum()
        numbers[f"LaptopPct{key}"] = percent(laptop_rows, len(rows))
        bandwidth = rows["memory_bandwidth_gb_s"].median()
        numbers[f"MedianBandwidth{key}"] = decimal(bandwidth, 0)
    nvidia_amd = []
    for segment in SEGMENT_ORDER:
        rows = data[data["segment"] == segment]
        medians = rows.groupby("manufacturer", observed=True)["max_power_w"].median()
        nvidia_amd.append(100 * (medians["Nvidia"] / medians["AMD"] - 1))
    for segment, gap in zip(SEGMENT_ORDER, nvidia_amd, strict=True):
        numbers[f"NvidiaOverAmd{segment}"] = decimal(gap, 0)
    # Every "ATI" row is a 2016 Radeon RX 400 board (AMD Polaris); the source
    # keeps the old brand name, and the report keeps the label as recorded.
    ati = data[data["manufacturer"] == "ATI"]
    numbers["AtiYearMin"] = str(int(ati["release_year"].min()))
    numbers["AtiYearMax"] = str(int(ati["release_year"].max()))
    numbers["AtiChips"] = str(ati["architecture"].nunique())
    numbers["LaptopPctAll"] = percent((data["segment"] == "Laptop").sum(), len(data))
    numbers["MedianBandwidthAll"] = decimal(data["memory_bandwidth_gb_s"].median(), 0)
    return numbers


def correlation_numbers(data: pd.DataFrame) -> dict[str, str]:
    """Pearson correlations on the scale each variable enters the model."""
    model_scale = pd.DataFrame(
        {
            "LogPower": data["log_power"],
            "LogBandwidth": np.log(data["memory_bandwidth_gb_s"].astype(float)),
            "Process": data["process_nm"].astype(float),
            "LogMemory": np.log(data["memory_gb"].astype(float)),
            "Year": data["release_year"].astype(float),
        }
    )
    corr = model_scale.corr()
    pairs = [
        ("LogPower", "LogBandwidth"),
        ("LogPower", "Process"),
        ("LogPower", "LogMemory"),
        ("LogBandwidth", "Process"),
        ("LogBandwidth", "LogMemory"),
        ("Process", "LogMemory"),
        ("Process", "Year"),
    ]
    numbers = {f"Corr{a}{b}": math_decimal(corr.loc[a, b]) for a, b in pairs}
    raw_power = data["max_power_w"].astype(float)
    raw_bandwidth = data["memory_bandwidth_gb_s"].astype(float)
    numbers["CorrRawPowerBandwidth"] = math_decimal(raw_power.corr(raw_bandwidth))
    predictors = model_scale[["LogBandwidth", "Process", "LogMemory"]]
    inverse = np.linalg.inv(predictors.corr().to_numpy())
    numbers["MaxVifPreview"] = math_decimal(float(np.diag(inverse).max()), 1)
    return numbers


def headline_numbers(data: pd.DataFrame) -> dict[str, str]:
    """Overall size, centre, skewness and the share above the PCIe slot limit."""
    power = data["max_power_w"].astype(float)
    log_power = data["log_power"]
    above = int((power > AUX_POWER_LIMIT_W).sum())
    laptop = data["segment"] == "Laptop"
    return {
        "N": str(len(data)),
        "PowerMean": decimal(power.mean(), 1),
        "PowerMedian": decimal(power.median(), 0),
        "PowerMin": decimal(power.min(), 0),
        "PowerMax": decimal(power.max(), 0),
        "PowerSkew": math_decimal(stats.skew(power)),
        "LogPowerSkew": math_decimal(stats.skew(log_power)),
        "BelowTwenty": str(int((power < LOW_POWER_W).sum())),
        "BelowTwentyLaptop": str(int(((power < LOW_POWER_W) & laptop).sum())),
        "OverSixtyFiveNm": str(int((data["process_nm"] > 65).sum())),
        "TopTwoProcessPct": percent(data["process_nm"].isin([28, 40]).sum(), len(data)),
        "AboveAux": str(above),
        "AboveAuxPct": percent(above, len(data)),
        "LaptopAboveAux": str(int(((power > AUX_POWER_LIMIT_W) & laptop).sum())),
    }


def one_sample_numbers(data: pd.DataFrame) -> dict[str, str]:
    """One-sided t test of mean power against the 75 W slot limit, with checks.

    The plain t interval treats every card as independent; the cluster-robust
    interval (clusters = architecture) shows how much wider it gets when cards
    sharing a chip are allowed to be alike.
    """
    power = data["max_power_w"].astype(float).to_numpy()
    test = stats.ttest_1samp(power, AUX_POWER_LIMIT_W, alternative="greater")
    low, high = stats.t.interval(
        0.95, len(power) - 1, loc=power.mean(), scale=stats.sem(power)
    )
    wilcoxon = stats.wilcoxon(power - AUX_POWER_LIMIT_W, alternative="greater")
    clusters = data["architecture"].astype(str).to_numpy()
    fit = sm.OLS(power, np.ones(len(power))).fit(
        cov_type="cluster", cov_kwds={"groups": clusters}
    )
    cluster_low, cluster_high = fit.conf_int()[0]
    plain_width = high - low
    cluster_width = cluster_high - cluster_low
    return {
        "OneSampleT": math_decimal(test.statistic, 1),
        "OneSampleP": p_bound(test.pvalue),
        "OneSampleDf": str(int(test.df)),
        "OneSampleCiLow": math_decimal(low, 1),
        "OneSampleCiHigh": math_decimal(high, 1),
        "OneSampleExcessLow": decimal(low - AUX_POWER_LIMIT_W, 0),
        "OneSampleExcessHigh": decimal(high - AUX_POWER_LIMIT_W, 0),
        "OneSampleWilcoxonP": p_bound(wilcoxon.pvalue),
        "OneSampleClusterCiLow": math_decimal(cluster_low, 1),
        "OneSampleClusterCiHigh": math_decimal(cluster_high, 1),
        "OneSampleClusters": str(len(set(clusters))),
        "OneSampleWidthRatio": math_decimal(cluster_width / plain_width, 1),
    }


def p_bound(value: float) -> str:
    """P-value for the text: a bound below 0.001, otherwise three decimals."""
    return "$< 0{,}001$" if value < 0.001 else f"${math_decimal(value, 3)}$"


def write_macros(numbers: dict[str, str], path: Path) -> None:
    """Write each number as a LaTeX macro named Desc plus its key."""
    lines = [
        f"\\newcommand{{\\Desc{key}}}{{{value}}}" for key, value in numbers.items()
    ]
    path.write_text(
        "% Generated by final/scripts/report_descriptive.py; do not edit.\n"
        + "\n".join(lines)
        + "\n"
    )


def plot_distribution(data: pd.DataFrame, path: Path) -> None:
    """Histograms and normal Q-Q plots of P and ln P."""
    power = data["max_power_w"].astype(float)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    axes[0, 0].hist(power, bins=40, color="#4C72B0", edgecolor="white")
    axes[0, 0].axvline(AUX_POWER_LIMIT_W, color="#C44E52", linestyle="--", linewidth=1)
    axes[0, 0].text(
        AUX_POWER_LIMIT_W + 5, axes[0, 0].get_ylim()[1] * 0.9, "75 W", color="#C44E52"
    )
    axes[0, 0].set(title="(a) P (W)", xlabel="Max_Power (W)", ylabel="Số card")
    axes[0, 1].hist(data["log_power"], bins=40, color="#55A868", edgecolor="white")
    axes[0, 1].set(title="(b) ln P", xlabel="ln(Max_Power)", ylabel="Số card")
    for ax, values, title in [
        (axes[1, 0], power, "(c) Q-Q của P"),
        (axes[1, 1], data["log_power"], "(d) Q-Q của ln P"),
    ]:
        (theoretical, ordered), (slope, intercept, _) = stats.probplot(
            values, dist="norm"
        )
        ax.scatter(theoretical, ordered, s=4, alpha=0.5, color="#4C72B0")
        ax.plot(
            theoretical, slope * theoretical + intercept, color="#C44E52", linewidth=1
        )
        ax.set(title=title, xlabel="Phân vị chuẩn lý thuyết", ylabel="Phân vị mẫu")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def grouped_boxplot(
    ax: plt.Axes, data: pd.DataFrame, column: str, order: list[str], title: str
) -> None:
    """Boxplot of ln P by the levels of one grouping column."""
    groups = [data.loc[data[column] == level, "log_power"] for level in order]
    labels = [f"{level}\n(n={len(g)})" for level, g in zip(order, groups, strict=True)]
    ax.boxplot(groups, tick_labels=labels, widths=0.6, flierprops={"markersize": 2})
    ax.axhline(np.log(AUX_POWER_LIMIT_W), color="#C44E52", linestyle="--", linewidth=1)
    ax.set(title=title, ylabel="ln P")
    ax.tick_params(axis="x", labelsize=7)


def plot_groups(data: pd.DataFrame, path: Path) -> None:
    """Boxplots of ln P by segment, manufacturer and memory type."""
    fig, axes = plt.subplots(
        1, 3, figsize=(7.4, 3.0), sharey=True, gridspec_kw={"width_ratios": [2, 3, 6]}
    )
    grouped_boxplot(axes[0], data, "segment", SEGMENT_ORDER, "(a) Phân khúc")
    grouped_boxplot(axes[1], data, "manufacturer", MAKER_ORDER, "(b) Hãng")
    grouped_boxplot(axes[2], data, "memory_type_group", MEMORY_ORDER, "(c) Loại bộ nhớ")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_specs(data: pd.DataFrame, path: Path) -> None:
    """Scatter plots of ln P against the numeric candidates, by segment."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    colors = data["segment"].map({"Desktop": "#4C72B0", "Laptop": "#DD8452"})
    panels = [
        (np.log(data["memory_bandwidth_gb_s"].astype(float)), "(a) ln B (GB/s)"),
        (data["process_nm"].astype(float), "(b) L (nm)"),
        (np.log(data["memory_gb"].astype(float)), "(c) ln M (GB)"),
    ]
    for ax, (x, title) in zip(axes, panels, strict=True):
        ax.scatter(x, data["log_power"], s=4, alpha=0.4, c=colors)
        ax.set(title=title, xlabel=title.split(") ")[1])
    axes[0].set_ylabel("ln P")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=c, label=name)
        for name, c in [("Desktop", "#4C72B0"), ("Laptop", "#DD8452")]
    ]
    axes[2].legend(handles=handles, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    """Compute the numbers and figures for section 4.1."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    GENERATED.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    data = load()
    numbers = (
        headline_numbers(data)
        | group_numbers(data)
        | correlation_numbers(data)
        | one_sample_numbers(data)
    )
    write_macros(numbers, GENERATED / "descriptive_numbers.tex")
    (GENERATED / "descriptive_summary_rows.tex").write_text(summary_rows(data))
    plot_distribution(data, FIGURES / "desc_power_distribution.pdf")
    plot_groups(data, FIGURES / "desc_power_by_group.pdf")
    plot_specs(data, FIGURES / "desc_power_vs_specs.pdf")
    logger.info("Wrote %d macros and 3 figures", len(numbers))


if __name__ == "__main__":
    main()
