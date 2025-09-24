"""
warp_wmt_inverse.py
-------------------

Inverse-warp white matter tract (WMT) binary masks from atlas space back into
patient space using a chain of ANTs transforms.

Transforms used (in order):
---------------------------
1. CT1InverseWarp.nii.gz        ← non-linear SyN (inverse)
2. CT0GenericAffine.mat         ← SyN affine (inverse)
3. affine.mat                   ← original affine (inverse)

Inversion flags:
----------------
    [False, True, True]

Each WMT atlas-space mask is projected back to the CT original space with the correct order and inversion flags.

Dependencies
------------
- antspyx
- tqdm
- utils.logger
"""

import os
import ants
from pathlib import Path
from typing import List
from tqdm import tqdm
from utils.logger import setup_logger

logger = setup_logger(__name__)


class WarpWMTInverse:
    """
    Apply inverse transformations to map WMT binary masks from atlas space
    back to the original CT patient space.

    Parameters
    ----------
    patient_id : str
        Patient identifier (used in logs).
    wmt_dir : str
        Directory containing WMT masks in atlas space (.nii.gz).
    wmt_names : list of str
        List of WMT structure names (without extension).
    transforms : list of str
        List of ANTs transforms in atlas→patient order.
        Expected order: [inverse_warp, syn_affine, affine]
    reference_ct_path : str
        Either path to CT file or to a folder containing it.
    output_dir : str
        Directory where warped WMTs will be saved.
    interpolator : str, default "genericLabel"
        Interpolation method to use (label-safe).
    overwrite : bool, default True
        Whether to overwrite existing outputs.
    """

    def __init__(
        self,
        patient_id: str,
        wmt_dir: str,
        wmt_names: List[str],
        transforms: List[str],
        reference_ct_path: str,
        output_dir: str,
        interpolator: str = "genericLabel",
        overwrite: bool = True
    ):
        self.patient_id = patient_id
        self.wmt_dir = Path(wmt_dir)
        self.wmt_names = wmt_names
        self.transforms = transforms
        self.reference_ct_path = Path(reference_ct_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.interpolator = interpolator
        self.overwrite = overwrite

        # Infer which transforms need to be inverted
        self.inversion_flags = self._compute_inversion_flags()

    def _compute_inversion_flags(self) -> List[bool]:
        """
        Determine which transforms need to be inverted based on filename.

        Returns
        -------
        List[bool]
            A list of flags (True = invert) corresponding to self.transforms
        """
        flags = []
        for t in self.transforms:
            t_path = Path(t)
            if "Inverse" in t_path.name or "inverse" in t_path.name:
                flags.append(False)
            elif t_path.suffix == ".mat":
                flags.append(True)
            else:
                logger.warning(f"[WMT-Inverse] Transform type unclear: {t_path.name}")
                flags.append(False)
        return flags

    def _find_reference_ct(self) -> Path | None:
        """
        Locate the reference CT file (to be used as fixed image).

        Returns
        -------
        Path or None
            Path to CT file, or None if not found.
        """
        if self.reference_ct_path.is_file():
            return self.reference_ct_path
        elif self.reference_ct_path.is_dir():
            candidates = sorted([
                f for f in self.reference_ct_path.glob("*.nii*")
                if "ct" in f.stem.lower()
            ])
            if candidates:
                return candidates[0]
        logger.error(f"[WMT-Inverse] No CT found in: {self.reference_ct_path}")
        return None

    def run(self) -> None:
        """
        Apply inverse transforms to all specified WMTs and write results to disk.
        """
        ref_ct_file = self._find_reference_ct()
        if not ref_ct_file:
            return

        # Load fixed reference image (CT)
        ref_img = ants.image_read(str(ref_ct_file))
        progress = tqdm(self.wmt_names, desc="[INFO] Running Inverse Warping on WMTs masks", ncols=100)

        for name in progress:
            input_path = self.wmt_dir / f"{name}.nii.gz"
            output_path = self.output_dir / f"{name}.nii.gz"

            if not input_path.exists():
                continue
            if output_path.exists() and not self.overwrite:
                continue

            # Read WMT atlas-space mask
            wmt_img = ants.image_read(str(input_path))
            progress.set_postfix_str(f"{name}.nii.gz")

            # Apply inverse transforms
            warped = ants.apply_transforms(
                fixed=ref_img,
                moving=wmt_img,
                transformlist=self.transforms,
                whichtoinvert=self.inversion_flags,
                interpolator=self.interpolator
            )

            # Save result
            ants.image_write(warped, str(output_path))

        logger.info(f"[WMT-Inverse] All WMTs successfully warped and saved to {self.output_dir}")