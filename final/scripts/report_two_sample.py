"""Welch two-sample test of rated power, desktop vs laptop (section 4.2, Q2).

The test is on the raw scale in watts, as planned in section 2.2, so the gap
reads directly in W. Besides the Welch t-test the script runs the checks and
cross-checks of the method plan (Mann-Whitney U, a confidence interval that
treats cards on the same chip as one cluster) and one screening number: how much
of ln(power) the segment still explains once bandwidth is known.

Usage (from final/, with PYTHONPATH=src):
    python scripts/report_two_sample.py

Outputs:
    generated/two_sample_numbers.tex   numbers quoted in the text, as macros
    generated/two_sample_groups.tex    rows of the per-segment table
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from gpu_power_final import paths
from gpu_power_final.preprocess import PCIE_SLOT_POWER_W, load_analysis

logger = logging.getLogger("report_two_sample")

GENERATED = paths.ROOT / "generated"
NUMBERS_OUTPUT = GENERATED / "two_sample_numbers.tex"
GROUPS_OUTPUT = GENERATED / "two_sample_groups.tex"
SEGMENTS = ["Desktop", "Laptop"]
CONFIDENCE = 0.95


def decimal(value: float, digits: int = 1) -> str:
    """Number with a fixed number of decimals and a decimal comma."""
    return f"{value:.{digits}f}".replace(".", ",")


def math_decimal(value: float, digits: int = 2) -> str:
    """Decimal comma that keeps its spacing inside LaTeX math mode."""
    return decimal(value, digits).replace(",", "{,}")


def p_bound(value: float) -> str:
    """P-value for the text: a bound below 0.001, otherwise three decimals."""
    return "$< 0{,}001$" if value < 0.001 else f"$= {math_decimal(value, 3)}$"


def load() -> pd.DataFrame:
    """Analysis dataset with the variables the test and the screening use."""
    data = load_analysis()
    data["power"] = data["max_power_w"].astype("float64")
    data["log_power"] = np.log(data["power"])
    data["log_bandwidth"] = np.log(data["memory_bandwidth_gb_s"].astype("float64"))
    data["laptop"] = data["segment"].eq("Laptop").astype(int)
    data["arch"] = data["architecture"].astype(str)
    return data


def group_rows(data: pd.DataFrame) -> tuple[str, dict[str, str]]:
    """Per-segment table rows and per-segment numbers."""
    rows, numbers = [], {}
    for segment in SEGMENTS:
        power = data.loc[data["segment"] == segment, "power"]
        above = (power > PCIE_SLOT_POWER_W).mean()
        numbers[f"N{segment}"] = str(len(power))
        numbers[f"Mean{segment}"] = decimal(power.mean())
        numbers[f"Sd{segment}"] = decimal(power.std())
        numbers[f"Chips{segment}"] = str(data.loc[power.index, "arch"].nunique())
        numbers[f"AbovePct{segment}"] = decimal(100 * above)
        rows.append(
            " & ".join(
                [
                    segment,
                    str(len(power)),
                    str(data.loc[power.index, "arch"].nunique()),
                    decimal(power.mean()),
                    decimal(power.std()),
                    decimal(power.median(), 0),
                    decimal(100 * above),
                ]
            )
            + r" \\"
        )
    return "\n".join(rows) + "\n", numbers


def test_numbers(data: pd.DataFrame) -> dict[str, str]:
    """Welch test, effect size, cross-checks and the screening share."""
    desktop = data.loc[data["segment"] == "Desktop", "power"]
    laptop = data.loc[data["segment"] == "Laptop", "power"]
    welch = stats.ttest_ind(desktop, laptop, equal_var=False)
    low, high = welch.confidence_interval(CONFIDENCE)
    diff = desktop.mean() - laptop.mean()
    pooled = np.sqrt(
        ((len(desktop) - 1) * desktop.var() + (len(laptop) - 1) * laptop.var())
        / (len(desktop) + len(laptop) - 2)
    )
    mann = stats.mannwhitneyu(desktop, laptop, alternative="two-sided")
    # Probability that a random desktop card is rated above a random laptop card.
    superiority = mann.statistic / (len(desktop) * len(laptop))

    # Same gap with cards on one chip treated as a cluster.
    cluster = smf.ols("power ~ laptop", data).fit(
        cov_type="cluster", cov_kwds={"groups": data["arch"]}
    )
    c_low, c_high = -cluster.conf_int(1 - CONFIDENCE).loc["laptop"]
    c_width = (c_low - c_high) / (high - low)

    # Screening: does the segment still matter once bandwidth is known?
    base = smf.ols("log_power ~ log_bandwidth", data).fit()
    full = smf.ols("log_power ~ log_bandwidth + laptop", data).fit(
        cov_type="cluster", cov_kwds={"groups": data["arch"]}
    )
    full_plain = smf.ols("log_power ~ log_bandwidth + laptop", data).fit()
    coef = full.params["laptop"]
    coef_low, coef_high = full.conf_int(1 - CONFIDENCE).loc["laptop"]
    return {
        "Diff": decimal(diff),
        "CiLow": math_decimal(low, 1),
        "CiHigh": math_decimal(high, 1),
        "T": math_decimal(welch.statistic, 1),
        "Df": decimal(welch.df, 0),
        "P": p_bound(welch.pvalue),
        "Ratio": decimal(desktop.mean() / laptop.mean(), 1),
        "SdRatio": decimal(desktop.std() / laptop.std(), 1),
        "CohenD": math_decimal(diff / pooled, 1),
        "MannU": str(round(mann.statistic)),
        "MannP": p_bound(mann.pvalue),
        "SuperiorityPct": decimal(100 * superiority, 0),
        "ClusterCiLow": math_decimal(c_high, 1),
        "ClusterCiHigh": math_decimal(c_low, 1),
        "ClusterWidthRatio": math_decimal(c_width, 1),
        "Clusters": str(data["arch"].nunique()),
        "BaseRsq": math_decimal(base.rsquared, 3),
        "FullRsq": math_decimal(full_plain.rsquared, 3),
        "AddedRsqPoints": decimal(100 * (full_plain.rsquared - base.rsquared), 1),
        # Ratio of geometric means, before and after bandwidth is held fixed.
        "GeoRatio": decimal(
            np.exp(
                data.loc[data["laptop"] == 0, "log_power"].mean()
                - data.loc[data["laptop"] == 1, "log_power"].mean()
            ),
            1,
        ),
        "AdjustedRatio": decimal(np.exp(-coef), 1),
        # Share of the log gap that bandwidth accounts for.
        "BandwidthSharePct": decimal(
            100
            * (
                1
                - coef
                / (
                    data.loc[data["laptop"] == 1, "log_power"].mean()
                    - data.loc[data["laptop"] == 0, "log_power"].mean()
                )
            ),
            0,
        ),
        # Laptop cards are rated lower; quoted as a positive "lower by" share.
        "LaptopLowerPct": decimal(100 * (1 - np.exp(coef)), 0),
        "LaptopLowerPctLow": decimal(100 * (1 - np.exp(coef_high)), 0),
        "LaptopLowerPctHigh": decimal(100 * (1 - np.exp(coef_low)), 0),
        "LaptopClusterP": p_bound(full.pvalues["laptop"]),
    }


def write_macros(numbers: dict[str, str], path: Path) -> None:
    """Write each number as a LaTeX macro named TwoSample plus its key."""
    lines = [
        f"\\newcommand{{\\TwoSample{key}}}{{{value}}}" for key, value in numbers.items()
    ]
    header = "% Generated by final/scripts/report_two_sample.py; do not edit.\n"
    path.write_text(header + "\n".join(lines) + "\n")


def main() -> None:
    """Compute the two-sample outputs and write them."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data = load()
    groups_tex, numbers = group_rows(data)
    numbers |= test_numbers(data)
    GENERATED.mkdir(exist_ok=True)
    write_macros(numbers, NUMBERS_OUTPUT)
    GROUPS_OUTPUT.write_text(groups_tex)
    logger.info("Wrote %d macros and 1 table", len(numbers))


if __name__ == "__main__":
    main()
