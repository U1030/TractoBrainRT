"""
audit_dvh_consistency.py
------------------------

Audit the consistency between DVH results computed in native CT space
and those computed in warped atlas space.

The script compares max dose values per structure, saves the differences
in an Excel sheet, and generates two plots:
- Absolute dose difference per structure
- Side-by-side bar chart: native vs warped max dose

Typical use case
----------------
This is used to check if the DVH results computed after warping remain close
to the native results, and to identify possible outliers.

Dependencies
------------
- pandas
- matplotlib
- utils.logger
"""

import pandas as pd
import matplotlib.pyplot as plt
import os
from utils.logger import setup_logger

logger = setup_logger(__name__)


def audit_dvh_consistency(
    dvh_native_path: str,
    dvh_warped_path: str,
    output_excel_path: str,
    diff_plot_path: str,
    compare_plot_path: str
):
    """
    Compare DVH values from native and warped space, and generate plots + Excel audit.

    Parameters
    ----------
    dvh_native_path : str
        Path to the Excel file containing DVH results in native space.
    dvh_warped_path : str
        Path to the Excel file containing DVH results in warped space.
    output_excel_path : str
        Output Excel file summarizing absolute and relative differences.
    diff_plot_path : str
        Output path for the absolute difference bar plot (PNG).
    compare_plot_path : str
        Output path for the native vs warped comparison plot (PNG).
    """
    # Check both files exist
    if not os.path.exists(dvh_native_path) or not os.path.exists(dvh_warped_path):
        logger.warning("[DVH-AUDIT] One or both DVH input files are missing.")
        return

    # Load both Excel files
    native_df = pd.read_excel(dvh_native_path)
    warped_df = pd.read_excel(dvh_warped_path)

    # Merge on structure name
    df = pd.merge(native_df, warped_df, on="Structure", suffixes=("_native", "_warped"))

    # Compute absolute and relative differences on MaxDose
    df["AbsDiff"] = (df["MaxDose_native"] - df["MaxDose_warped"]).abs()
    df["RelDiff_%"] = (df["AbsDiff"] / df["MaxDose_native"]) * 100
    df.sort_values("AbsDiff", ascending=False, inplace=True)

    # Save merged dataframe to Excel
    os.makedirs(os.path.dirname(output_excel_path), exist_ok=True)
    df.to_excel(output_excel_path, index=False)
    logger.info(f"[DVH-AUDIT] DVH comparison saved to {output_excel_path}")

    # ---------- Plot 1: Absolute differences ----------
    plt.figure(figsize=(10, 6))
    bars = plt.bar(df["Structure"], df["AbsDiff"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Absolute difference (Gy)")
    plt.title("DVH absolute dose difference per structure")
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    # Add relative % above each bar
    for bar, rel in zip(bars, df["RelDiff_%"]):
        plt.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.05,
                 f"{rel:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(diff_plot_path, dpi=300)
    plt.close()
    logger.info(f"[DVH-AUDIT] Plot saved to {diff_plot_path}")

    # ---------- Plot 2: Native vs Warped -------------
    x = range(len(df))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar([i - width/2 for i in x], df["MaxDose_native"], width, label="Native", color="steelblue")
    plt.bar([i + width/2 for i in x], df["MaxDose_warped"], width, label="Warped", color="orange")
    plt.xticks(x, df["Structure"], rotation=45, ha="right")
    plt.ylabel("Max Dose (Gy)")
    plt.title("DVH — Native vs Warped max dose per structure")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(compare_plot_path, dpi=300)
    plt.close()
    logger.info(f"[DVH-AUDIT] Comparison plot saved to {compare_plot_path}")
