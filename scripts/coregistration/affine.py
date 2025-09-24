"""
affine.py
---------

Affine coregistration of patient CT nifit file for alignment to a standard anatomical atlas

Steps performed
---------------
1. Reorient CT and mask to RAI orientation (optional)
2. Resample CT and mask to a given voxel spacing (optional)
3. Apply N4 bias field correction to CT (optional)
4. Skull strip CT using a smoothed brain mask
5. Affine-register the skull-stripped CT to a skull-stripped reference atlas

Outputs saved to output_dir:
- SS_CT.nii.gz                  : Skull-stripped CT in patient space
- Brain_smoothed.nii.gz        : Smoothed binary brain mask
- CT_affine_masked_atlas.nii.gz: CT registered to the atlas
- affine.mat                   : Affine transform matrix (ANTs format)

Dependencies
------------
- antspyx
- nibabel
- numpy
- scipy
- tqdm
- utils.logger
"""

import os
import shutil
from pathlib import Path

import ants
import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

from utils.logger import setup_logger

logger = setup_logger(__name__)


def ensure_dir(path: str) -> None:
    """
    Create directory if it doesn't exist.

    Parameters
    ----------
    path : str
        Path to the directory to create.
    """
    os.makedirs(path, exist_ok=True)


def save_nifti(data: np.ndarray, reference_path: str, output_path: str) -> None:
    """
    Save a NumPy array as a NIfTI file using the affine and header of a reference image.

    Parameters
    ----------
    data : np.ndarray
        Image data to save.
    reference_path : str
        Path to reference NIfTI file (for geometry).
    output_path : str
        Destination file path.
    """
    ref = nib.load(reference_path)
    img = nib.Nifti1Image(data.astype(np.float32), ref.affine, ref.header)
    nib.save(img, output_path)


def zscore_normalization(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Apply z-score normalization inside a binary mask.

    Parameters
    ----------
    data : np.ndarray
        Input image data.
    mask : np.ndarray
        Binary mask to restrict normalization.

    Returns
    -------
    np.ndarray
        Normalized image data.
    """
    values = data[mask > 0]
    mean = np.mean(values)
    std = np.std(values) if np.std(values) > 1e-6 else 1.0
    return (data - mean) / std


class AffinePreprocessor:
    """
    Skull-strip a CT scan and affine-register it to a skull-stripped atlas.

    Parameters
    ----------
    patient_id : str
        Patient identifier (for logging).
    input_ct_path : str
        Path to CT file or folder containing the CT.
    brain_mask_path : str
        Path to binary brain mask.
    skullstrip_atlas_path : str
        Path to skull-stripped atlas image.
    output_dir : str
        Directory where outputs will be saved.
    reorient : bool, optional
        Reorient images to RAI orientation.
    resample_spacing : list, optional
        Target voxel spacing [x, y, z].
    resample_interpolation : int, optional
        Interpolation method for CT resampling.
    bias_correction : bool, optional
        Apply N4 bias field correction to CT.
    zscore : bool, optional
        Reserved for future use.
    type_of_transform : str, optional
        ANTs transform type (e.g. 'Affine').
    apply_interpolator : str, optional
        Interpolator used during registration.
    overwrite : bool, optional
        Overwrite existing files if True.
    """

    def __init__(
        self,
        patient_id: str,
        input_ct_path: str,
        brain_mask_path: str,
        skullstrip_atlas_path: str,
        output_dir: str,
        reorient: bool = True,
        resample_spacing: list = None,
        resample_interpolation: int = 1,
        bias_correction: bool = False,
        zscore: bool = True,
        type_of_transform: str = "Affine",
        apply_interpolator: str = "linear",
        overwrite: bool = True
    ):
        self.patient_id = patient_id
        self.input_ct_path = input_ct_path
        self.brain_mask_path = brain_mask_path
        self.skullstrip_atlas_path = skullstrip_atlas_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.reorient = reorient
        self.resample_spacing = resample_spacing
        self.resample_interpolation = resample_interpolation
        self.bias_correction = bias_correction
        self.zscore = zscore
        self.type_of_transform = type_of_transform
        self.apply_interpolator = apply_interpolator
        self.overwrite = overwrite

        self.paths = {
            "ss_ct": self.output_dir / "SS_CT.nii.gz",
            "mask_brain_smoothed": self.output_dir / "Brain_smoothed.nii.gz",
            "ct_affine_atlas": self.output_dir / "CT_affine_masked_atlas.nii.gz",
            "affine_mat": self.output_dir / "affine.mat"
        }

    def run(self):
        """
        Execute all preprocessing steps.
        """
        ct_path = self._locate_ct_file(self.input_ct_path)
        
        # juste après: ct_path = self._locate_ct_file(self.input_ct_path)
        missing = []
        if not ct_path:
            missing.append(f"CT not found. Searched in: {self.input_ct_path} "
                   "(expects a .nii/.nii.gz file with 'ct' in the filename if a folder is given)")
        if not os.path.exists(os.path.expanduser(self.brain_mask_path)):
            missing.append(f"Brain mask not found: {self.brain_mask_path}")
        if not os.path.exists(os.path.expanduser(self.skullstrip_atlas_path)):
            missing.append(f"Skull-stripped atlas not found: {self.skullstrip_atlas_path}")

        if missing:
            for m in missing:
                logger.error("[Affine] " + m)
            return
####################################################################"

        if not ct_path or not os.path.exists(self.brain_mask_path) or not os.path.exists(self.skullstrip_atlas_path):
            logger.error("[Affine] Missing required files")
            return

        ct_img = ants.image_read(ct_path)
        brain_mask = ants.image_read(self.brain_mask_path)

        steps = 4 + int(self.bias_correction)
        progress = tqdm(total=steps, desc="[INFO] Running affine coregistration", ncols=100)

        # Step 1 – Reorient images
        progress.set_postfix_str("Reorienting images")
        if self.reorient:
            ct_img = ants.reorient_image2(ct_img, orientation="RAI")
            brain_mask = ants.reorient_image2(brain_mask, orientation="RAI")
        progress.update(1)

        # Step 2 – Resample CT and mask
        progress.set_postfix_str("Resampling CT & mask")
        if self.resample_spacing:
            ct_img = ants.resample_image(ct_img, self.resample_spacing, use_voxels=False, interp_type=self.resample_interpolation)
            brain_mask = ants.resample_image(brain_mask, self.resample_spacing, use_voxels=False, interp_type=0)
        progress.update(1)

        # Step 3 – Bias correction (optional)
        if self.bias_correction:
            progress.set_postfix_str("Bias field correction")
            ct_img = ants.n4_bias_field_correction(ct_img, mask=ct_img > 0)
            progress.update(1)

        # Step 4 – Skull stripping
        progress.set_postfix_str("Skull stripping CT")
        mask_array = gaussian_filter(brain_mask.numpy().astype(float), sigma=1)
        mask_bin = (mask_array > 0.5).astype(np.uint8)
        ct_array = ct_img.numpy() * mask_bin
        ss_ct = ct_img.new_image_like(ct_array)
        ants.image_write(ss_ct, str(self.paths["ss_ct"]))
        save_nifti(mask_bin, str(self.paths["ss_ct"]), str(self.paths["mask_brain_smoothed"]))
        progress.update(1)

        # Step 5 – Affine registration
        progress.set_postfix_str("Affine registration to atlas")
        atlas = ants.image_read(self.skullstrip_atlas_path)
        reg = ants.registration(
            fixed=atlas,
            moving=ss_ct,
            type_of_transform=self.type_of_transform,
            center_of_mass_initialization=True,
            interpolator=self.apply_interpolator
        )
        ants.image_write(reg["warpedmovout"], str(self.paths["ct_affine_atlas"]))
        for t in reg["fwdtransforms"]:
            if t.endswith(".mat"):
                shutil.copy(t, self.paths["affine_mat"])
                break
        progress.update(1)

        progress.set_postfix_str("Done")
        progress.close()
        logger.info(f"[Affine] CT coregistered and saved to {self.paths['ct_affine_atlas']}")

    def _locate_ct_file(self, path_str: str) -> str:
        """
        Find the CT file in the provided path (file or folder).

        Parameters
        ----------
        path_str : str
            File path or folder path.

        Returns
        -------
        str
            Path to CT file or empty string if not found.
        """
        p = Path(path_str)
        if p.is_file():
            return str(p)
        elif p.is_dir():
            cands = sorted([f for f in p.glob("*.nii*") if "ct" in f.name.lower()])
            if cands:
                return str(cands[0])
        return ""
