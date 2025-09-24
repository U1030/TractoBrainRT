"""
wmt_to_dicom.py
---------------

Convert warped white matter tract (WMT) masks from NIfTI format into a DICOM RTSTRUCT
file aligned to the patient's CT DICOM series.

This module uses `SimpleITK` to read masks and `platipy`'s `convert_nifti` function
to generate a standard RTSTRUCT DICOM file.

Expected use case
-----------------
- CT DICOM folder (as reference geometry)
- Folder of warped NIfTI masks in patient space (after inverse warping)
- List of structure names to include in the RTSTRUCT

Dependencies
------------
- SimpleITK
- platipy
- utils.logger
"""

import os
from pathlib import Path
from typing import Union, List
import SimpleITK as sitk
from platipy.dicom.io.nifti_to_rtstruct import convert_nifti
from utils.logger import setup_logger

logger = setup_logger(__name__)


def convert_wmt_to_rtstruct(
    ct_dicom_dir: Union[str, Path],
    wmt_nifti_dir: Union[str, Path],
    output_rtstruct_path: Union[str, Path],
    structure_names: List[str],
    overwrite: bool = True
) -> str:
    """
    Convert WMT NIfTI masks to a DICOM RTSTRUCT aligned with the CT DICOM series.

    Parameters
    ----------
    ct_dicom_dir : str or Path
        Directory containing the reference CT DICOM series.
    wmt_nifti_dir : str or Path
        Directory containing the warped WMT binary masks (.nii.gz).
    output_rtstruct_path : str or Path
        Destination path for the generated RTSTRUCT file (.dcm).
    structure_names : list of str
        Ordered list of structure names to include in the RTSTRUCT.
    overwrite : bool, optional
        If True, overwrite existing RTSTRUCT file (default: True).

    Returns
    -------
    str
        Path to the generated RTSTRUCT file, or empty string if conversion failed.
    """
    ct_dicom_dir = Path(ct_dicom_dir)
    wmt_nifti_dir = Path(wmt_nifti_dir)
    output_rtstruct_path = Path(output_rtstruct_path)

    if output_rtstruct_path.exists() and not overwrite:
        logger.info(f"[RTSTRUCT-WMT] Skipped (already exists): {output_rtstruct_path}")
        return str(output_rtstruct_path)

    logger.info(f"[RTSTRUCT-WMT] Creating DICOM RTSTRUCT from: {wmt_nifti_dir}")

    # Collect all masks to include in the RTSTRUCT
    roi_dict = {}
    for name in structure_names:
        mask_path = wmt_nifti_dir / f"{name}.nii.gz"
        if not mask_path.exists():
            logger.warning(f"[RTSTRUCT-WMT] Skipped missing: {mask_path.name}")
            continue
        roi_dict[name] = sitk.ReadImage(str(mask_path))

    # Abort if no valid masks found
    if not roi_dict:
        logger.error("[RTSTRUCT-WMT] No WMT mask found → aborting conversion.")
        return ""

    output_rtstruct_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert using platipy
    convert_nifti(
        str(ct_dicom_dir),
        roi_dict,
        str(output_rtstruct_path)
    )

    logger.info(f"[CONVERT] RTSTRUCT-WMT saved → {output_rtstruct_path}")
    return str(output_rtstruct_path)