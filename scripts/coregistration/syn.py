"""
syn.py
------

Performs a non-linear SyN (Symmetric Normalization) registration of a patient CT
(already affine-registered and skull-stripped) to a skull-stripped anatomical atlas.

Outputs saved to output_dir:
- CT_syn.nii.gz              : CT aligned to atlas space (non-linear)
- CT0GenericAffine.mat       : recomputed affine matrix
- CT1Warp.nii.gz             : forward SyN deformation field
- CT1InverseWarp.nii.gz      : inverse SyN deformation field

Also saves a copy of CT_syn.nii.gz to:
results/{patient_id}/CT_in_atlas_{patient_id}.nii.gz

Dependencies
------------
- antspyx
- tqdm
- shutil
- utils.logger
"""

import os
import shutil
import ants
from pathlib import Path
from tqdm import tqdm
from utils.logger import setup_logger

logger = setup_logger(__name__)


class SynRegistration:
    """
    Performs SyN registration of a patient CT to a skull-stripped reference atlas.

    This assumes that the CT input is already affine-aligned and skull-stripped.

    Parameters
    ----------
    patient_id : str
        Patient identifier (used for logs and result folder naming).
    ct_affine_input_path : str
        Path to the affine-registered skull-stripped CT.
    atlas_path : str
        Path to the skull-stripped reference atlas.
    output_dir : str
        Directory where all SyN outputs will be saved.
    type_of_transform : str, default "SyN"
        ANTs registration method (usually "SyN").
    overwrite : bool, default False
        Whether to overwrite existing CT_syn result.

    Outputs
    -------
    output_dir/
        ├── CT_syn.nii.gz
        ├── CT0GenericAffine.mat
        ├── CT1Warp.nii.gz
        └── CT1InverseWarp.nii.gz
    """

    def __init__(
        self,
        patient_id: str,
        ct_affine_input_path: str,
        atlas_path: str,
        output_dir: str,
        type_of_transform: str = "SyN",
        overwrite: bool = False
    ):
        self.patient_id = patient_id
        self.ct_affine_input_path = Path(ct_affine_input_path)
        self.atlas_path = Path(atlas_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.type_of_transform = type_of_transform
        self.overwrite = overwrite

        # Output file paths
        self.paths = {
            "ct_syn": self.output_dir / "CT_syn.nii.gz"
        }

    def run(self) -> None:
        """
        Run the SyN registration and export all result files.
        """
        # Check required inputs
        if not self.ct_affine_input_path.exists():
            logger.error(f"[SyN] Missing affine CT: {self.ct_affine_input_path}")
            return
        if not self.atlas_path.exists():
            logger.error(f"[SyN] Missing atlas: {self.atlas_path}")
            return
        if self.paths["ct_syn"].exists() and not self.overwrite:
            logger.info(f"[SyN] CT_syn already exists: {self.paths['ct_syn']}")
            return

        # Load fixed (atlas) and moving (CT) images
        fixed = ants.image_read(str(self.atlas_path))
        moving = ants.image_read(str(self.ct_affine_input_path))

        # Run non-linear SyN registration
        with tqdm(total=1, desc="[INFO] Running SyN coregistration", ncols=100) as pbar:
            reg = ants.registration(
                fixed=fixed,
                moving=moving,
                type_of_transform=self.type_of_transform,
                outprefix=str(self.output_dir / "CT")
            )
            pbar.update(1)

        # Save warped CT (in atlas space)
        ants.image_write(reg["warpedmovout"], str(self.paths["ct_syn"]))

        logger.info(f"[SyN] Transforms generated:")
        for t in reg["fwdtransforms"]:
            logger.info(f" ├── {t}")

        # Also copy the final CT result to the global results folder
        final_ct_result_path = Path("results") / self.patient_id / f"CT_in_atlas_{self.patient_id}.nii.gz"
        final_ct_result_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.paths["ct_syn"], final_ct_result_path)

        logger.info(f"[SyN] CT coregistered and saved to {final_ct_result_path}")