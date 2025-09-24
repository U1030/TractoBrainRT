"""
sort_dicom.py
--------------

This module sorts raw DICOM files from a given patient folder into separate subfolders
by imaging modality (e.g., CT, RTDOSE, RTSTRUCT). It optionally removes misclassified
RTSTRUCT files that may have been placed inside the CT folder.

Usage
-----
This function is typically called once per patient during the pipeline.

Functions
---------
- sort_dicom_files(patient_id, input_root, output_root, modalities=('CT', 'RTDOSE', 'RTSTRUCT'), remove_rtstruct_from_ct=True)

Parameters
----------
- patient_id : str
    Unique identifier for the patient.
- input_root : str
    Path to the directory containing unsorted DICOM files (one folder per patient).
- output_root : str
    Path to the output directory where sorted files will be stored.
- modalities : tuple of str
    Modalities to look for in filenames (default: CT, RTDOSE, RTSTRUCT).
- remove_rtstruct_from_ct : bool
    If True, removes RTSTRUCT files from the CT directory after sorting.

Outputs
-------
- Creates a folder per modality in the output directory.
- Cleans RTSTRUCT files wrongly copied into CT (based on filename).
- Logs summary statistics per modality.

Dependencies
------------
- tqdm : for progress bars
- shutil, os : for file operations
- utils.logger.setup_logger : for consistent logging

Typical Output Structure
------------------------
output_root/
└── patient_id/
    ├── CT/
    ├── RTDOSE/
    └── RTSTRUCT/
"""

import os
import shutil
from tqdm import tqdm
from utils.logger import setup_logger


def sort_dicom_files(
    patient_id: str,
    input_root: str,
    output_root: str,
    modalities: tuple = ('CT', 'RTDOSE', 'RTSTRUCT'),
    remove_rtstruct_from_ct: bool = True,
) -> None:
    """
    Sorts DICOM files by modality and optionally removes misclassified RTSTRUCT files from CT.

    Parameters
    ----------
    patient_id : str
        Unique identifier for the patient.
    input_root : str
        Directory containing raw, unsorted DICOM files.
    output_root : str
        Destination root directory where sorted files will be stored.
    modalities : tuple of str, optional
        List of modality substrings to use for classification.
    remove_rtstruct_from_ct : bool, optional
        Whether to remove RTSTRUCT files mistakenly copied into the CT folder.
    """
    logger = setup_logger(__name__)

    input_dir = os.path.join(input_root, patient_id)
    output_dir = os.path.join(output_root, patient_id)
    os.makedirs(output_dir, exist_ok=True)

    files = os.listdir(input_dir)

    for modality in modalities:
        matched = 0
        for filename in tqdm(files, desc=f"[INFO] Sorting {modality}", ncols=100):
            fullpath = os.path.join(input_dir, filename)
            if not os.path.isfile(fullpath):
                continue
            if modality.upper() in filename.upper():
                out_dir = os.path.join(output_dir, modality)
                os.makedirs(out_dir, exist_ok=True)
                shutil.copy(fullpath, os.path.join(out_dir, filename))
                matched += 1

        logger.info(f"[{modality}] {matched} file(s) copied.")

    # Remove any misclassified RTSTRUCTs from the CT folder
    if remove_rtstruct_from_ct:
        ct_dir = os.path.join(output_dir, 'CT')
        removed = 0
        if os.path.isdir(ct_dir):
            for filename in os.listdir(ct_dir):
                if 'RTSTRU' in filename.upper():
                    os.remove(os.path.join(ct_dir, filename))
                    removed += 1
            if removed:
                logger.info(f"[CLEANUP] {removed} RTSTRUCT file(s) removed from CT folder.")

    logger.info("[SORT] DICOM sorting complete\n")
