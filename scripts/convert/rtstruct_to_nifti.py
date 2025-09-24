"""
rtstruct_to_nifti.py
---------------------

This script converts DICOM RTSTRUCT files into 3D binary NIfTI masks for each annotated structure.
The masks are aligned to the patient’s CT scan by using the spatial information from the original DICOM series.

Typical use case: extracting regions of interest from radiotherapy contours (e.g., brain, optic nerve, cochlea)
and converting them into standard voxel-based masks for further analysis or transformation.

Functions
---------
- extract_structures : Parses ROI and contour data from the RTSTRUCT DICOM.
- poly2mask          : Converts a 2D polygon into a binary slice mask.
- structure_to_mask  : Builds a 3D mask for a given structure using the CT geometry.
- convert_rtstruct   : Main interface to convert a full RTSTRUCT to NIfTI masks.

Dependencies
------------
- pydicom
- SimpleITK
- numpy
- skimage
- tqdm
- utils.logger

"""

import os
import sys
import numpy as np
import pydicom
import SimpleITK as sitk
from skimage import draw
from typing import Optional, List
from utils.logger import setup_logger
from tqdm import tqdm

logger = setup_logger(__name__)


def extract_structures(rtstruct_path: str):
    """
    Extract structure names and 3D contours from a DICOM RTSTRUCT file.

    Parameters
    ----------
    rtstruct_path : str
        Path to the RTSTRUCT DICOM file.

    Returns
    -------
    List[dict]
        A list of structures with:
            - 'name' : structure label
            - 'contours' : list of contour slices with type and 3D coordinates
    """
    ds = pydicom.dcmread(rtstruct_path)
    structure_names = {
        roi.ROINumber: roi.ROIName for roi in ds.StructureSetROISequence
    }

    structures = []
    for roi_contour in ds.ROIContourSequence:
        roi_number = roi_contour.ReferencedROINumber
        name = structure_names.get(roi_number, f"ROI_{roi_number}")
        if not hasattr(roi_contour, "ContourSequence"):
            continue
        contours = []
        for contour in roi_contour.ContourSequence:
            coords = np.array(contour.ContourData).reshape((-1, 3))
            contours.append({
                "type": contour.ContourGeometricType,
                "points": coords
            })
        structures.append({"name": name, "contours": contours})
    return structures


def poly2mask(x, y, shape):
    """
    Rasterize a 2D polygon defined by (x, y) into a binary mask.

    Parameters
    ----------
    x, y : np.ndarray
        Coordinates of the polygon vertices.
    shape : tuple
        Shape of the output mask (rows, columns).

    Returns
    -------
    np.ndarray
        2D binary mask (0/1).
    """
    rr, cc = draw.polygon(y, x, shape)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[rr, cc] = 1
    return mask


def structure_to_mask(structure: dict, reference_image: sitk.Image) -> sitk.Image:
    """
    Converts a structure's 3D contour list into a binary NIfTI mask aligned to a CT volume.

    Parameters
    ----------
    structure : dict
        Structure dictionary with 'name' and 'contours'.
    reference_image : sitk.Image
        The CT image used as spatial reference.

    Returns
    -------
    sitk.Image
        The binary mask as a SimpleITK image aligned with the CT geometry.
    """
    shape = reference_image.GetSize()  # (x, y, z)
    mask_array = np.zeros((shape[2], shape[1], shape[0]), dtype=np.uint8)

    for contour in structure["contours"]:
        if contour["type"].upper() != "CLOSED_PLANAR":
            continue

        # Convert physical coordinates to voxel indices
        indices = [
            reference_image.TransformPhysicalPointToIndex(tuple(pt))
            for pt in contour["points"]
        ]
        indices = np.array(indices)
        z = indices[0][2]  # Assumes all points in the slice have same Z

        if 0 <= z < mask_array.shape[0]:
            try:
                mask_slice = poly2mask(indices[:, 0], indices[:, 1], (shape[1], shape[0]))
                mask_array[z] = np.maximum(mask_array[z], mask_slice)
            except Exception:
                continue

    mask_image = sitk.GetImageFromArray(mask_array)
    mask_image.CopyInformation(reference_image)
    return mask_image


def convert_rtstruct(
    rtstruct_dir: str,
    ct_dicom_dir: str,
    output_dir: str,
    structures: Optional[List[str]] = None
):
    """
    Converts an RTSTRUCT file and its associated CT series into a set of NIfTI masks.

    Parameters
    ----------
    rtstruct_dir : str
        Path to the folder containing the RTSTRUCT DICOM file.
    ct_dicom_dir : str
        Path to the CT DICOM series (used as spatial reference).
    output_dir : str
        Path to the output directory where NIfTI masks will be saved.
    structures : list of str, optional
        Names of structures to extract. If None, all available structures will be processed.

    Raises
    ------
    FileNotFoundError
        If no unique RTSTRUCT file is found in the directory.
    """
    rtstruct_files = [f for f in os.listdir(rtstruct_dir) if f.startswith("RTSTRUCT") and f.endswith(".dcm")]
    if len(rtstruct_files) != 1:
        raise FileNotFoundError(f"[RTSTRUCT] No unique RTSTRUCT file found in {rtstruct_dir}")
    rtstruct_path = os.path.join(rtstruct_dir, rtstruct_files[0])

    os.makedirs(output_dir, exist_ok=True)

    # Load CT DICOM series
    reader = sitk.ImageSeriesReader()
    dicom_files = reader.GetGDCMSeriesFileNames(ct_dicom_dir)
    reader.SetFileNames(dicom_files)
    ct_image = reader.Execute()

    # Parse RTSTRUCT
    all_structures = extract_structures(rtstruct_path)
    to_process = [s for s in all_structures if not structures or s["name"] in structures]

    progress = tqdm(to_process, desc="[INFO] Converting RTSTRUCT", ncols=70)

    for s in progress:
        safe_name = s["name"].replace(" ", "_").replace("/", "-")
        out_path = os.path.join(output_dir, f"{safe_name}.nii.gz")

        try:
            mask_img = structure_to_mask(s, ct_image)
            sitk.WriteImage(mask_img, out_path)
        except Exception:
            continue

    logger.info(f"[RTSTRUCT] Saved {len(to_process)} NIfTI mask(s) to {output_dir}")