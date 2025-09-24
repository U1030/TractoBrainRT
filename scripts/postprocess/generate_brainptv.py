"""
generate_brainptv.py
--------------------

Generate two derived binary masks from a warped RTSTRUCT folder:

1. ptv_total.nii.gz   : union of all ptv*.nii.gz masks
2. brain-ptv.nii.gz   : brain mask with PTV voxels removed

This is typically used to exclude treatment volumes from brain-wide dose analyses.

Input folder must contain:
- brain.nii.gz
- ptv*.nii.gz (any number of PTV masks)

Dependencies
------------
- nibabel
- numpy
- utils.logger
"""

import os
import nibabel as nib
import numpy as np
from typing import Optional
from utils.logger import setup_logger

logger = setup_logger(__name__)


def generate_brainptv(rtstruct_dir: str) -> Optional[dict]:
    """
    Generate ptv_total and brain-ptv masks from a warped RTSTRUCT directory.

    Parameters
    ----------
    rtstruct_dir : str
        Path to the folder containing RTSTRUCT masks in NIfTI format.

    Returns
    -------
    dict or None
        Dictionary with paths to:
        - "ptv_total" : path to ptv_total.nii.gz
        - "brain_ptv" : path to brain-ptv.nii.gz
        If required inputs are missing, returns None.
    """
    # List all PTV masks
    ptv_files = sorted(
        [f for f in os.listdir(rtstruct_dir)
         if f.lower().startswith("ptv") and f.endswith(".nii.gz")]
    )
    if not ptv_files:
        logger.warning(f"[brain-ptv] No PTV found in {rtstruct_dir}, brain-ptv not created.")
        return None

    # Compute binary union of all ptv*.nii.gz
    ptv_total = None
    for fname in ptv_files:
        path = os.path.join(rtstruct_dir, fname)
        data = nib.load(path).get_fdata()
        bin_data = (data > 0.5).astype(np.uint8)
        ptv_total = bin_data if ptv_total is None else np.logical_or(ptv_total, bin_data).astype(np.uint8)

    # Save ptv_total
    ref_img = nib.load(os.path.join(rtstruct_dir, ptv_files[0]))
    ptv_total_path = os.path.join(rtstruct_dir, "ptv_total.nii.gz")
    nib.save(nib.Nifti1Image(ptv_total, ref_img.affine, ref_img.header), ptv_total_path)
    logger.info(f"[brain-ptv] Saved ptv_total to {ptv_total_path}")

    # Check if brain.nii.gz exists
    brain_path = os.path.join(rtstruct_dir, "brain.nii.gz")
    if not os.path.exists(brain_path):
        logger.warning(f"[brain-ptv] brain.nii.gz not found in {rtstruct_dir}, brain-ptv not created.")
        return None

    # Subtract ptv_total from brain mask
    brain_data = nib.load(brain_path).get_fdata()
    brain_bin = (brain_data > 0.5).astype(np.uint8)
    brain_minus_ptv = brain_bin * (1 - ptv_total)

    # Save brain-ptv
    brain_img = nib.load(brain_path)
    brain_ptv_path = os.path.join(rtstruct_dir, "brain-ptv.nii.gz")
    nib.save(nib.Nifti1Image(brain_minus_ptv, brain_img.affine, brain_img.header), brain_ptv_path)
    logger.info(f"[brain-ptv] Saved brain-ptv to {brain_ptv_path}")

    return {
        "ptv_total": ptv_total_path,
        "brain_ptv": brain_ptv_path
    }