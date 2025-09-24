"""
warp_dose.py
------------

Warp a radiotherapy dose map (in patient space) to the standard atlas space
using a provided set of ANTs transforms (affine + non-linear SyN).

Typical use case
----------------
Dose map:      data/nifti/{patient}/RTDOSE.nii.gz  
Atlas image:   data/atlas/ss_ICBM.nii  
Transforms:    [warp.nii.gz, syn_affine.mat] (in patient → atlas order)  
Output:        data/intermediate/{patient}/wDOSE/dose_atlas.nii.gz

Notes
-----
- The interpolation used can be configured (default = 'bSpline').
- Will skip execution if output already exists and `overwrite` is False.

Dependencies
------------
- antspyx
- numpy
- tqdm
- utils.logger
"""

import os
import ants
from pathlib import Path
from typing import List
from tqdm import tqdm
import numpy as np
from utils.logger import setup_logger

logger = setup_logger(__name__)


class WarpDose:
    """
    Warp a patient-space dose map to atlas space using ANTs transformations.

    Parameters
    ----------
    patient_id : str
        Identifier used for logging and output organization.
    dose_nii_path : str
        Path to the input dose NIfTI image in patient space.
    atlas_path : str
        Path to the reference atlas image (fixed image for registration).
    transforms : list of str
        List of transform paths (e.g. warp field, affine .mat) in patient → atlas order.
    output_path : str
        Final path to save the warped dose image.
    interpolator : str, optional
        Interpolation method to use during warping (default: "bSpline").
    overwrite : bool, optional
        If True, will overwrite existing output file.
    """

    def __init__(
        self,
        patient_id: str,
        dose_nii_path: str,
        atlas_path: str,
        transforms: List[str],
        output_path: str,
        interpolator: str = "bSpline",
        overwrite: bool = False
    ):
        self.patient_id = patient_id
        self.dose_nii_path = Path(dose_nii_path)
        self.atlas_path = Path(atlas_path)
        self.transforms = transforms
        self.output_path = Path(output_path)
        self.interpolator = interpolator
        self.overwrite = overwrite

        # Create output directory if needed
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def run(self) -> None:
        """
        Apply the provided transforms to warp the dose map to atlas space.
        """
        # Input checks
        if not self.dose_nii_path.exists():
            logger.error(f"[WarpDose] Missing dose file: {self.dose_nii_path}")
            return
        if not self.atlas_path.exists():
            logger.error(f"[WarpDose] Missing atlas: {self.atlas_path}")
            return
        if self.output_path.exists() and not self.overwrite:
            logger.info(f"[WarpDose] SKIP, output already exists: {self.output_path}")
            return

        # Read fixed (atlas) and moving (dose) images
        fixed = ants.image_read(str(self.atlas_path))
        moving = ants.image_read(str(self.dose_nii_path))

        # Apply transforms
        with tqdm(total=1, desc="Warping dose to atlas", ncols=80) as pbar:
            warped_dose = ants.apply_transforms(
                fixed=fixed,
                moving=moving,
                transformlist=self.transforms,
                interpolator=self.interpolator
            )
            ants.image_write(warped_dose, str(self.output_path))
            pbar.update(1)

        logger.info(f"[WarpDose] Dose successfully warped and saved to {self.output_path}")