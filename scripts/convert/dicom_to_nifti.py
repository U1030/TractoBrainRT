"""
dicom_to_nifti.py
-----------------

This module handles the conversion of DICOM images to NIfTI format using the
`dcm2niix` command-line tool. It provides utilities for:

1. Converting CT series to NIfTI
2. Converting RTDOSE series to NIfTI (with correct scaling via DoseGridScaling)

Typical usage occurs during the DICOM → NIfTI preprocessing step of the pipeline.

Functions
---------
- convert_ct_to_nifti()         : Convert CT DICOM series to NIfTI format.
- convert_dose_to_nifti()       : Convert RTDOSE DICOM series to NIfTI, applying scaling.
- _run_dcm2niix()               : Internal utility to call the `dcm2niix` binary.

Dependencies
------------
- dcm2niix (CLI tool)
- pydicom, nibabel, numpy, tqdm
- utils.logger.setup_logger     (for consistent logging across the pipeline)

Expected Folder Structure (Example)
-----------------------------------
sorted_dir/
    └── CT/ or RTDOSE/
output_dir/
    ├── CT.nii.gz
    └── RTDOSE/
         ├── DCM_HFS/
         ├── NII_unscaled/
         └── NII_rescaled/RTDOSE.nii.gz
"""

import os
import subprocess
import glob
import pydicom
import nibabel as nib
import numpy as np
from tqdm import tqdm
from utils.logger import setup_logger

logger = setup_logger(__name__)

# --------------------------------------------------------------------------
# Convert CT DICOM to NIfTI
# --------------------------------------------------------------------------

def convert_ct_to_nifti(
    patient_id: str,
    sorted_dir: str,
    output_dir: str,
    dcm2niix_exe: str
) -> None:
    """
    Converts sorted CT DICOM files to NIfTI format using dcm2niix.

    Parameters
    ----------
    patient_id : str
        Unique patient identifier (for logs only).
    sorted_dir : str
        Path to the CT DICOM folder (sorted by modality).
    output_dir : str
        Output folder where CT.nii.gz will be saved.
    dcm2niix_exe : str
        Path to the `dcm2niix` executable.

    Notes
    -----
    - Removes existing NIfTI files in the output directory before conversion.
    - Conversion logs progress via tqdm and logger.
    """
    
    if not os.path.isdir(sorted_dir):
        logger.warning(f"[CT] Sorted CT folder not found: {sorted_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    for old in os.listdir(output_dir):
        if old.endswith(".nii") or old.endswith(".nii.gz"):
            os.remove(os.path.join(output_dir, old))

    logger.info(f"[CT] Converting CT for patient {patient_id}")

    with tqdm(total=1, desc="Convert CT", ncols=70) as pbar:
        _run_dcm2niix(
            input_folder=sorted_dir,
            output_folder=output_dir,
            dcm2niix_exe=dcm2niix_exe,
            label="CT"
        )
        pbar.update(1)

    logger.info(f"[CT] Converted CT saved : {output_dir}/CT.nii.gz")

# --------------------------------------------------------------------------
# Convert RTDOSE DICOM to NIfTI
# --------------------------------------------------------------------------

def convert_dose_to_nifti(
    patient_id: str,
    sorted_dir: str,
    output_base_dir: str,
    dcm2niix_exe: str
) -> None:
    """
    Converts RTDOSE DICOM files to NIfTI format and applies DoseGridScaling.

    Parameters
    ----------
    patient_id : str
        Unique patient identifier (for logs only).
    sorted_dir : str
        Path to the RTDOSE DICOM folder.
    output_base_dir : str
        Root output folder where subfolders will be created:
            - DCM_HFS/: recoded HFS DICOMs
            - NII_unscaled/: raw NIfTI
            - NII_rescaled/: scaled NIfTI
    dcm2niix_exe : str
        Path to the `dcm2niix` executable.

    Notes
    -----
    - Reads DoseGridScaling from the DICOM metadata.
    - Applies scaling factor to the NIfTI image after conversion.
    """
    out_dcm_hfs = os.path.join(output_base_dir, "DCM_HFS")
    out_nii_unscaled = os.path.join(output_base_dir, "NII_unscaled")
    out_nii_final = os.path.join(output_base_dir, "NII_rescaled")

    for d in [out_dcm_hfs, out_nii_unscaled, out_nii_final]:
        os.makedirs(d, exist_ok=True)

    dose_files = os.listdir(sorted_dir) if os.path.isdir(sorted_dir) else []
    if not dose_files:
        logger.warning(f"[RTDOSE] No DICOM files in {sorted_dir}")
        return

    scale = 1.0
    for f in dose_files:
        src = os.path.join(sorted_dir, f)
        ds = pydicom.dcmread(src)
        if hasattr(ds, "DoseGridScaling"):
            scale = float(ds.DoseGridScaling)
        ds.save_as(os.path.join(out_dcm_hfs, f))

    with tqdm(total=1, desc="Convert RTDOSE", ncols=70) as pbar:
        _run_dcm2niix(
            input_folder=out_dcm_hfs,
            output_folder=out_nii_unscaled,
            dcm2niix_exe=dcm2niix_exe,
            label="RTDOSE"
        )
        pbar.update(1)

    nii_files = [f for f in os.listdir(out_nii_unscaled) if f.endswith(".nii.gz")]
    if not nii_files:
        logger.warning("[RTDOSE] No NIfTI file produced.")
        return

    img = nib.load(os.path.join(out_nii_unscaled, nii_files[0]))
    scaled = nib.Nifti1Image(img.get_fdata() * scale, img.affine, img.header)
    nib.save(scaled, os.path.join(out_nii_final, "RTDOSE.nii.gz"))

    logger.info(f"[RTDOSE] Scaled NIfTI saved: {out_nii_final}/RTDOSE.nii.gz")

# --------------------------------------------------------------------------
# Helper: Run dcm2niix
# --------------------------------------------------------------------------

def _run_dcm2niix(
    input_folder: str,
    output_folder: str,
    dcm2niix_exe: str,
    label: str
) -> None:
    """
    Helper function to execute dcm2niix for a specific modality.

    Parameters
    ----------
    input_folder : str
        Path to the input DICOM folder.
    output_folder : str
        Output folder for the resulting NIfTI file.
    dcm2niix_exe : str
        Path to the `dcm2niix` binary.
    label : str
        Used as the prefix in the output filename.

    Notes
    -----
    - Silently removes existing files in the output folder.
    - Raises an exception if the command fails or binary is not found.
    """
    
    os.makedirs(output_folder, exist_ok=True)

    for old_file in glob.glob(os.path.join(output_folder, "*")):
        try:
            os.remove(old_file)
        except Exception:
            pass  # silence total ici pour pas casser le flow

    cmd = [
        dcm2niix_exe,
        "-o", output_folder,
        "-f", f"{label}_%s",
        "-z", "y",
        input_folder
    ]

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as e:
        logger.error(f"[dcm2niix] Failed for {label}: {e}")
        raise
    except FileNotFoundError:
        logger.error(f"[dcm2niix] Not found: '{dcm2niix_exe}'")
        raise
