"""
warp_rtstruct.py
----------------

Warp RTSTRUCT binary masks (NIfTI format) from patient space to atlas space
using ANTs transforms (affine + warp).

Use case
--------
- Input: folder of renamed RTSTRUCT masks (.nii.gz)
- Output: warped masks aligned to the atlas (same names, same format)

Supports optional filtering:
- If `include_masks` is None → warp all NIfTI files in the folder
- If `include_masks` is a list → warp only matching filenames (without extension)

Interpolation is label-safe by default (`genericLabel`).

Dependencies
------------
- antspyx
- tqdm
- utils.logger
"""

import os
import ants
from tqdm import tqdm
from utils.logger import setup_logger

logger = setup_logger(__name__)


class WarpRTSS:
    """
    Warp all (or selected) RTSTRUCT masks from patient space to atlas space.

    Parameters
    ----------
    patient_id : str
        Patient identifier (for logs only).
    rtstruct_nifti_dir : str
        Directory containing the renamed RTSTRUCT masks (.nii.gz).
    atlas_path : str
        Path to the skull-stripped reference atlas (used as fixed image).
    transforms : list of str
        List of ANTs transforms (warp + affine) in patient → atlas order.
    output_dir : str
        Destination directory for warped masks.
    interpolator : str, default "genericLabel"
        Interpolation method used (must be label-safe).
    include_masks : list of str or None, optional
        If None, warp all masks. If list, warp only those whose basename (no ext) is in the list.
    overwrite : bool, default False
        If False, skip masks that already exist in output_dir.
    """

    def __init__(
        self,
        patient_id: str,
        rtstruct_nifti_dir: str,
        atlas_path: str,
        transforms: list[str],
        output_dir: str,
        interpolator: str = "genericLabel",
        include_masks: list[str] | None = None,
        overwrite: bool = False,
    ):
        self.patient_id = patient_id
        self.rtstruct_dir = rtstruct_nifti_dir
        self.atlas_path = atlas_path
        self.transforms = transforms
        self.output_dir = output_dir
        self.interpolator = interpolator
        self.include_masks = [m.lower() for m in include_masks] if include_masks else None
        self.overwrite = overwrite

        os.makedirs(self.output_dir, exist_ok=True)

    def run(self):
        """
        Apply transforms to all selected masks and save warped versions to output_dir.
        """
        # Load atlas image (fixed space)
        fixed = ants.image_read(self.atlas_path)

        # List candidate mask files
        all_files = [f for f in os.listdir(self.rtstruct_dir) if f.endswith(".nii.gz")]

        # Filter by include_masks if specified
        if self.include_masks is not None:
            all_files = [
                f for f in all_files
                if os.path.splitext(os.path.splitext(f)[0])[0].lower() in self.include_masks
            ]

        if not all_files:
            logger.warning(f"[WARP RTSTRUCT] No mask selected for {self.patient_id}")
            return

        # Progress bar over selected masks
        progress = tqdm(all_files, desc=f"Warping RTSTRUCT", ncols=90)

        for fname in progress:
            src = os.path.join(self.rtstruct_dir, fname)
            dst = os.path.join(self.output_dir, fname)

            if os.path.exists(dst) and not self.overwrite:
                continue  # Skip if already warped

            # Load original patient-space mask
            moving = ants.image_read(src)

            # Apply transforms to warp it into atlas space
            warped = ants.apply_transforms(
                fixed=fixed,
                moving=moving,
                transformlist=self.transforms,
                interpolator=self.interpolator,
            )

            # Save warped mask
            ants.image_write(warped, dst)

            # Update progress with current mask name
            progress.set_postfix_str(fname)

        logger.info(f"[WARP RTSTRUCT] RTSTRUCTs successfully and saved to {self.output_dir}.")