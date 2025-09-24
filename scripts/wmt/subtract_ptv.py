"""
subtract_ptv.py
---------------

Subtract the total PTV mask from each WMT structure to produce clean
WMT_minusPTV volumes in the same space.

This is used to remove treatment volumes from white matter tracts in
atlas space, so that dose analysis focuses on spared regions only.

Use case
--------
Input:
- A binary total PTV mask (e.g., brain minus all ptv*.nii.gz)
- A folder of WMT masks (binarized)
- An optional list of WMT names to select a subset

Output:
- One NIfTI file per WMT mask with PTV voxels subtracted

Example output files:
  SLF_L_minusPTV.nii.gz
  SLF_R_minusPTV.nii.gz
  ...

Dependencies
------------
- nibabel
- numpy
- tqdm
- utils.logger
"""

import os
import nibabel as nib
import numpy as np
from pathlib import Path
from tqdm import tqdm
from utils.logger import setup_logger

logger = setup_logger(__name__)


def subtract_ptv(
    wmt_dir: str,
    ptv_total_path: str,
    output_dir: str,
    overwrite: bool = True,
    wmt_names: list[str] = None
) -> list[str]:
    """
    Subtract the binary total PTV mask from all selected WMT masks.

    Parameters
    ----------
    wmt_dir : str
        Path to directory containing the WMT binary masks (.nii.gz).
    ptv_total_path : str
        Path to the binary NIfTI mask representing the total PTV volume.
    output_dir : str
        Folder where resulting WMT_minusPTV files will be saved.
    overwrite : bool, optional
        Whether to overwrite existing output files (default: True).
    wmt_names : list of str or None, optional
        Names (without extension) of WMT masks to subtract from.
        If None, all NIfTI files in wmt_dir will be used.

    Returns
    -------
    list of str
        Paths to all successfully saved output files.
    """
    wmt_dir = Path(wmt_dir)
    ptv_total_path = Path(ptv_total_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check PTV exists
    if not ptv_total_path.exists():
        logger.error(f"[WMT-PTV] Missing ptv_total.nii.gz at: {ptv_total_path}")
        return []

    # Load and binarize PTV
    ptv_img = nib.load(str(ptv_total_path))
    ptv_total = (ptv_img.get_fdata() > 0.5).astype(np.uint8)

    # Determine which WMT files to process
    if wmt_names is None:
        wmt_files = sorted(wmt_dir.glob("*.nii.gz"))
    else:
        wmt_files = [wmt_dir / f"{name}.nii.gz" for name in wmt_names]

    saved_files = []
    progress = tqdm(wmt_files, desc="[INFO] Subtracting PTV from WMT", ncols=100)

    for wmt_file in progress:
        if not wmt_file.exists():
            continue

        base_name = wmt_file.name.replace(".nii.gz", "")
        output_path = output_dir / f"{base_name}_minusPTV.nii.gz"

        if output_path.exists() and not overwrite:
            saved_files.append(str(output_path))
            continue

        # Load and binarize WMT
        wmt_img = nib.load(str(wmt_file))
        wmt_bin = (wmt_img.get_fdata() > 0.5).astype(np.uint8)

        # Check shape compatibility
        if wmt_bin.shape != ptv_total.shape:
            logger.warning(f"[WMT-PTV] Shape mismatch: {wmt_file.name} vs PTV total.")
            continue

        # Subtract PTV from WMT
        result = wmt_bin * (1 - ptv_total)

        # Save result
        nib.save(nib.Nifti1Image(result, wmt_img.affine, wmt_img.header), str(output_path))
        progress.set_postfix_str(wmt_file.name)
        saved_files.append(str(output_path))

    logger.info(f"[WMT-PTV] Subtraction complete and saved to {output_dir}")
    return saved_files