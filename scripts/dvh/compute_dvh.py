"""
compute_dvh.py
--------------

Compute DVH (Dose-Volume Histogram) metrics and optional DVH curves
for a set of binary NIfTI masks using a provided dose map.

Metrics calculated
------------------
- Dx    : % of structure receiving at least x Gy
- Dx_cc : Volume (in cc) receiving at least x Gy
- Vx    : % volume receiving at least x% of max dose

Also optionally saves a DVH plot (PNG) showing cumulative dose distribution.

Dependencies
------------
- nibabel
- numpy
- pandas
- matplotlib
- tqdm
- utils.logger
"""

import os
import nibabel as nib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from utils.logger import setup_logger

logger = setup_logger(__name__)


def compute_dvh_metrics(
    dose_path: str,
    mask_dir: str,
    output_path: str,
    d_values: list[int],
    d_cc_values: list[float],
    v_values: list[int],
    overwrite: bool = True,
    mask_names: list[str] = None,
    save_plot: bool = True
) -> str:
    """
    Compute DVH metrics and optionally generate a PNG DVH plot for a set of masks.

    Parameters
    ----------
    dose_path : str
        Path to the NIfTI dose map (in atlas space).
    mask_dir : str
        Directory containing binary NIfTI masks to analyze.
    output_path : str
        Path to the Excel file where DVH metrics will be saved.
    d_values : list of int
        List of Dx thresholds (in Gy).
    d_cc_values : list of float
        List of Dx thresholds in cubic centimeters (cc).
    v_values : list of int
        List of Vx thresholds (percentage of max dose).
    overwrite : bool, optional
        If False, skips processing if Excel file already exists.
    mask_names : list of str or None, optional
        Explicit list of masks to load (names without extension).
        If None, all .nii.gz files in mask_dir will be used.
    save_plot : bool, optional
        Whether to generate a PNG image of all DVH curves.

    Returns
    -------
    str
        Path to the saved Excel file containing all DVH metrics.
    """
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        logger.info(f"[SKIP] DVH file already exists: {output_path}")
        return str(output_path)

    # Load dose image and compute voxel volume
    dose_img = nib.load(dose_path)
    dose_data = dose_img.get_fdata()
    voxel_volume_mm3 = np.prod(dose_img.header.get_zooms())
    voxel_volume_cc = voxel_volume_mm3 / 1000.0

    logger.info(f"[DVH] Voxel size: {voxel_volume_mm3:.2f} mm³ ({voxel_volume_cc:.4f} cc)")
    logger.info(f"[DVH] Computing metrics for masks in {mask_dir}")

    def clean_name(name: str) -> str:
        name = name.replace("_minusPTV", "")
        name = name.replace(".nii.gz", "").replace(".nii", "")
        name = name.replace("_mask", "")
        return name

    # Load mask paths
    if mask_names is None:
        mask_paths = sorted(Path(mask_dir).glob("*.nii.gz"))
    else:
        mask_paths = [Path(mask_dir) / f"{name}_minusPTV.nii.gz" for name in mask_names]

    results = []
    dvh_curves = {}

    for mask_path in mask_paths:
        if not mask_path.exists():
            name = clean_name(mask_path.stem)

            def should_warn_missing_mask(name: str) -> bool:
                if name.startswith("ptv"):
                    return False
                if name in {"hippocampus_L", "hippocampus_R"}:
                    # Ne rien dire sauf si les deux sont absents
                    other = "hippocampus_R" if name == "hippocampus_L" else "hippocampus_L"
                    return other in [clean_name(p.stem) for p in mask_paths if p.exists()]
                return True

            if should_warn_missing_mask(name):
                logger.warning(f"[DVH] Missing mask: {mask_path.name}")
            continue

        name = clean_name(mask_path.stem)
        mask_data = nib.load(mask_path).get_fdata()
        mask = (mask_data > 0.5).astype(np.uint8)

        masked_dose = dose_data[mask > 0]
        if masked_dose.size == 0:
            logger.warning(f"[DVH] Empty mask: {name}")
            continue

        # Base metrics
        total_voxels = masked_dose.size
        total_volume_cc = total_voxels * voxel_volume_cc
        max_dose = masked_dose.max()

        row = {
            "Structure": name,
            "Voxels": total_voxels,
            "Volume_cc": total_volume_cc,
            "MaxDose": max_dose
        }

        # Dx metrics (% volume above x Gy)
        for d in d_values:
            row[f"D{d}"] = np.sum(masked_dose >= d) / total_voxels * 100

        # Dx_cc metrics (volume in cc receiving ≥ x Gy)
        for d in d_cc_values:
            row[f"D{d}_cc"] = np.sum(masked_dose >= d) * voxel_volume_cc

        # Vx metrics (% volume receiving ≥ x% of max dose)
        for v in v_values:
            threshold = max_dose * v / 100
            row[f"V{v}"] = np.sum(masked_dose >= threshold) / total_voxels * 100

        results.append(row)

        # Save DVH curve for plotting
        if save_plot:
            sorted_dose = np.sort(masked_dose)[::-1]
            volume = np.arange(1, len(sorted_dose) + 1) / len(sorted_dose) * 100
            dvh_curves[name] = (sorted_dose, volume)

    # Save Excel
    df = pd.DataFrame(results)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(output_path, index=False)
    logger.info(f"[DVH] DVH metrics saved to {output_path}")

    # Save PNG plot
    if save_plot and dvh_curves:
        fig, ax = plt.subplots(figsize=(8, 6))
        for name, (dose, volume) in dvh_curves.items():
            ax.plot(dose, volume, label=name)
        ax.set_xlabel("Dose (Gy)")
        ax.set_ylabel("Volume (%)")
        ax.set_title("DVH curves")
        ax.grid(True)
        ax.legend(loc="best")
        png_path = output_path.with_suffix(".png")
        fig.savefig(png_path, dpi=300)
        plt.close(fig)
        logger.info(f"[DVH] DVH plot saved to {png_path}")

    return str(output_path)