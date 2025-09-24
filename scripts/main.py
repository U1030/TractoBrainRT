"""
main.py
-------

TractoBrainRT Pipeline
-----

Main script for running the full TractoBrainRT pipeline for white matter tract
(WMT) analysis, developed with Dr. Sophie Bockel.

This pipeline processes raw DICOM data for each patient to compute dose statistics
on brain structures and tracts, using registration to a common atlas space.

This script orchestrates the full patient‐by‐patient workflow:
  1. Sorts DICOMs by modality
  2. Converts CT, Dose, and RTSTRUCT DICOM to NIfTI
  3. Standardises and filters RTSTRUCT masks
  4. Coregisters CT to atlas (Affine + SyN)
  5. Warps dose and structures to atlas space
  6. Subtracts PTV volumes from structures (native & warped)
  7. Computes DVH metrics for native, warped and WMT masks
  8. Inverse‐warps WMTs back to patient CT space and exports RTSTRUCT
  9. Logs execution per patient and saves an Excel summary

Usage
-----
    python main.py

Configuration
-------------
All behaviour is controlled via `config/config.yaml`.  
Adjust pipelines steps, interpolation methods, file naming, and DVH settings there.

Dependencies
------------
- Python 3.8+
- nibabel, numpy, pandas, matplotlib
- tqdm
- SimpleITK
- antspyx
- platipy
- pyyaml
- custom modules under scripts/ and utils/

Authors
-------
Pipeline structured and optimized by Yanis Emeriau (Freelance AI/ML Engineer), based on Dr. Sophie Bockel's scripts.
"""

import os
import sys
import shutil
from datetime import datetime
from tqdm import tqdm
import nibabel as nib
import numpy as np

# Ensure we run from project root
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT_DIR)
sys.path.insert(0, ROOT_DIR)

# Terminal progress and banners
from utils.print import setup_progress_bar, log_step, print_ascii

# Fun ASCII intro while waiting for pipeline to run
print_ascii()

# Logging
from utils.logger import setup_logger
# Configuration loader
from utils.config import load_config
# Execution tracker
from utils.execution_tracker import ExecutionTracker

# Pipeline stages
from scripts.sorting.sort_dicom import sort_dicom_files
from scripts.sorting.standardize_rtstruct import standardise_rtstruct
from scripts.sorting.select_rtstruct import select_rtstruct_masks
from scripts.convert.dicom_to_nifti import convert_ct_to_nifti, convert_dose_to_nifti
from scripts.convert.rtstruct_to_nifti import convert_rtstruct
from scripts.convert.wmt_to_dicom import convert_wmt_to_rtstruct
from scripts.coregistration.affine import AffinePreprocessor
from scripts.coregistration.syn import SynRegistration
from scripts.warping.warp_dose import WarpDose
from scripts.warping.warp_rtstruct import WarpRTSS
from scripts.warping.warp_wmt_inverse import WarpWMTInverse
from scripts.wmt.subtract_ptv import subtract_ptv
from scripts.dvh.compute_dvh import compute_dvh_metrics
from scripts.postprocess.generate_brainptv import generate_brainptv
from scripts.postprocess.audit_dvh_consistency import audit_dvh_consistency

# Load YAML config and set up logger & tracker
config = load_config()
logger = setup_logger("main")
tracker = ExecutionTracker()


def main():
    """
    Execute the full pipeline for every patient found under raw_dicom.
    Logs successes and errors per patient to an Excel file.
    """

    print("\n\033[96m" + "═" * 100)
    print("— TractoBrainRT Pipeline Launched —".center(100))
    print("═" * 100 + "\033[0m\n")

    # Discover patients
    raw_dir = config["paths"]["raw_dicom"]
    patient_ids = sorted(os.listdir(raw_dir))
    print(f"[INFO] Number of patients detected: {len(patient_ids)}\n")

    # Loop over each patient
    for pid in patient_ids:
        print("\033[95m" + "-" * 100)
        print(f"Running pipeline for patient → {pid}".center(100))
        print("-" * 100 + "\033[0m")

        steps_done: list[str] = []
        error_msg = ""

        try:
            # Pre‐format filenames from config
            filenames = {k: v.format(pid=pid) for k, v in config["filenames"].items()}

            # 1. Sort DICOM by modality
            if config["pipeline"].get("do_sort", True):
                log_step("Sort DICOM files")
                sort_dicom_files(
                    patient_id=pid,
                    input_root=config["paths"]["raw_dicom"],
                    output_root=config["paths"]["sorted_dicom"]
                )
                steps_done.append("Sort DICOM")

            # 2. Convert CT DICOM → NIfTI
            if config["pipeline"].get("do_convert_ct", True):
                log_step("Convert CTs from DICOM to NIFTI")
                convert_ct_to_nifti(
                    patient_id=pid,
                    sorted_dir=os.path.join(config["paths"]["sorted_dicom"], pid, "CT"),
                    output_dir=os.path.join(config["paths"]["nifti"], pid, "CT"),
                    dcm2niix_exe=config["paths"]["dcm2niix"]
                )
                steps_done.append("Convert CT")

            # 3. Convert RTDOSE DICOM → NIfTI
            if config["pipeline"].get("do_convert_dose", True):
                log_step("Convert Dose from DICOM to NIFTI")
                convert_dose_to_nifti(
                    patient_id=pid,
                    sorted_dir=os.path.join(config["paths"]["sorted_dicom"], pid, "RTDOSE"),
                    output_base_dir=os.path.join(config["paths"]["nifti"], pid, "RTDOSE"),
                    dcm2niix_exe=config["paths"]["dcm2niix"]
                )
                steps_done.append("Convert Dose")

            # 4. Convert RTSTRUCT DICOM → NIfTI
            if config["pipeline"].get("do_convert_rtstruct", True):
                log_step("Convert RT Structures from DICOM to NIfTI")
                rtout = os.path.join(config["paths"]["nifti"], pid, "RTSTRUCT")
                if os.path.exists(rtout):
                    shutil.rmtree(rtout)
                os.makedirs(rtout, exist_ok=True)
                convert_rtstruct(
                    rtstruct_dir=os.path.join(config["paths"]["sorted_dicom"], pid, "RTSTRUCT"),
                    ct_dicom_dir=os.path.join(config["paths"]["sorted_dicom"], pid, "CT"),
                    output_dir=rtout
                )
                steps_done.append("Convert RTSTRUCT")

            # 5. Standardise / rename RTSTRUCT masks
            if config["pipeline"].get("rename_rtstruct", False):
                log_step("Rename / standardise RTSTRUCT masks")
                standardise_rtstruct(
                    directory=os.path.join(config["paths"]["nifti"], pid, "RTSTRUCT"),
                    mapping_yaml="config/rtstruct_mapping.yaml",
                    log_dir=config["paths"].get("logs", "logs")
                )
                steps_done.append("Rename RTSTRUCT")

            # 6. Select RTSTRUCT masks to keep
            selected_masks = None
            if config["pipeline"].get("filter_rtstruct", True):
                log_step("Select RTSTRUCT masks")
                selected_masks = select_rtstruct_masks(
                    directory=os.path.join(config["paths"]["nifti"], pid, "RTSTRUCT"),
                    keep_list=config["rtstruct"]["selected_structures"]
                )
                steps_done.append("Select RTSTRUCT")

            # 7. Affine Preprocessing (CT → Atlas)
            if config["pipeline"].get("do_affine_preprocessing", True):
                log_step("Affine Preprocessing (CT → Atlas)")
                params = config["preprocessing"]
                interp_map = {"linear": 1, "nearest": 0, "bspline": 3}
                AffinePreprocessor(
                    patient_id=pid,
                    input_ct_path=os.path.join(config["paths"]["nifti"], pid, "CT"),
                    brain_mask_path=os.path.join(config["paths"]["nifti"], pid, "RTSTRUCT", "brain.nii.gz"),
                    skullstrip_atlas_path=config["paths"]["ss_atlas"],
                    output_dir=os.path.join(config["paths"]["intermediate"], pid, "coregistration", "affine"),
                    reorient=params.get("reorient", True),
                    resample_spacing=params.get("resample_spacing"),
                    resample_interpolation=interp_map.get(params.get("resample_interpolation", "linear"), 1),
                    bias_correction="CT" in params.get("bias_correction_modalities", []),
                    zscore="CT" in params.get("zscore_modalities", []),
                    type_of_transform=params.get("type_of_transform_affine", "Affine"),
                    apply_interpolator=config["interpolation"]["ct"],
                    overwrite=params.get("overwrite", True)
                ).run()
                steps_done.append("Affine")

            # 8. SyN Registration (non-linear)
            if config["pipeline"].get("do_syn_forward", True):
                log_step("SyN Registration (non-linear)")
                ct_affine_path = os.path.join(
                    config["paths"]["intermediate"], pid, "coregistration", "affine", "CT_affine_masked_atlas.nii.gz"
                )
                syn_out = os.path.join(config["paths"]["intermediate"], pid, "coregistration", "syn")
                SynRegistration(
                    patient_id=pid,
                    ct_affine_input_path=ct_affine_path,
                    atlas_path=config["paths"]["ss_atlas"],
                    output_dir=syn_out,
                    type_of_transform=config["syn_registration"].get("type_of_transform", "SyN"),
                    overwrite=config["syn_registration"].get("overwrite", True)
                ).run()
                steps_done.append("SyN")

                # Gather transforms for subsequent warping
                transforms = []
                for key in ["syn_warp", "syn_affine", "affine_mat"]:
                    suffix = config["suffixes"][key]
                    folder = "syn" if "syn" in key else "affine"
                    path = os.path.join(
                        config["paths"]["intermediate"], pid, "coregistration", folder, suffix
                    )
                    if os.path.exists(path):
                        transforms.append(path)

                # 9. Warp Dose to Atlas
                if config["pipeline"].get("do_warp_dose", True):
                    log_step("Warp Dose to Atlas")
                    WarpDose(
                        patient_id=pid,
                        dose_nii_path=os.path.join(config["paths"]["nifti"], pid, "RTDOSE", "NII_rescaled", "RTDOSE.nii.gz"),
                        atlas_path=config["paths"]["atlas_image"],
                        transforms=transforms,
                        output_path=os.path.join(config["paths"]["results"], pid, filenames["dose"]),
                        interpolator=config["interpolation"]["dose"],
                        overwrite=True
                    ).run()
                    steps_done.append("Warp Dose")

                # 10. Warp RTSTRUCT to Atlas
                if config["pipeline"].get("do_warp_rtss", True):
                    log_step("Warp RTSTRUCT to Atlas")
                    warped_rt = os.path.join(config["paths"]["results"], pid, "RTSTRUCT_WARPED")
                    if os.path.exists(warped_rt):
                        shutil.rmtree(warped_rt)
                    os.makedirs(warped_rt, exist_ok=True)
                    WarpRTSS(
                        patient_id=pid,
                        rtstruct_nifti_dir=os.path.join(config["paths"]["nifti"], pid, "RTSTRUCT"),
                        atlas_path=config["paths"]["atlas_image"],
                        transforms=transforms,
                        output_dir=warped_rt,
                        interpolator=config["interpolation"]["rtstruct"],
                        include_masks=selected_masks,
                        overwrite=True
                    ).run()
                    steps_done.append("Warp RTSTRUCT")
                    # Generate ptv_total & brain-ptv in warped folder
                    generate_brainptv(warped_rt)

            # 11. Subtract PTV from WMT masks
            if config["pipeline"].get("do_wmt_subtraction", True):
                log_step("Compute WMT minus PTV")
                subtract_ptv(
                    wmt_dir=config["wmt_processing"]["wmt_dir"],
                    ptv_total_path=os.path.join(
                        config["paths"]["results"], pid, "RTSTRUCT_WARPED", "ptv_total.nii.gz"
                    ),
                    output_dir=os.path.join(config["paths"]["results"], pid, "WMT_minus_PTV"),
                    overwrite=config["wmt_processing"].get("overwrite", True),
                    wmt_names=config["wmt_processing"]["wmt_names"]
                )
                steps_done.append("Subtract PTV")

            # 12. Compute DVH analyses
            if config["pipeline"].get("do_dvh_analysis", True):
                log_step("Compute DVH")
                # Native RTSTRUCT + Dose DVH
                if config["dvh"].get("do_dvh_rtstruct", True):
                    log_step("DVH — native RTSTRUCT + native dose")
                    # Generate ptv_total in native RTSTRUCT
                    rt_dir = os.path.join(config["paths"]["nifti"], pid, "RTSTRUCT")
                    ptv_list = sorted(f for f in os.listdir(rt_dir) if f.lower().startswith("ptv") and f.endswith(".nii.gz"))
                    if ptv_list:
                        # union of native ptvs
                        total = None
                        for fname in ptv_list:
                            arr = nib.load(os.path.join(rt_dir, fname)).get_fdata() > 0.5
                            total = arr if total is None else np.logical_or(total, arr)
                        ref = nib.load(os.path.join(rt_dir, ptv_list[0]))
                        out_ptv = os.path.join(rt_dir, "ptv_total.nii.gz")
                        nib.save(nib.Nifti1Image(total.astype(np.uint8), ref.affine, ref.header), out_ptv)
                        logger.info(f"[RTSTRUCT] ptv_total.nii.gz saved to: {out_ptv}")
                    else:
                        logger.warning(f"[RTSTRUCT] No PTV in {rt_dir}, skipping native ptv_total.")

                    # Subtract and compute DVH
                    subtract_ptv(
                        wmt_dir=rt_dir,
                        ptv_total_path=os.path.join(rt_dir, "ptv_total.nii.gz"),
                        output_dir=os.path.join(rt_dir, "RTSTRUCT_MINUS_PTV"),
                        overwrite=config["wmt_processing"].get("overwrite", True),
                        wmt_names=config["rtstruct"]["selected_structures"]
                    )
                    compute_dvh_metrics(
                        dose_path=os.path.join(config["paths"]["nifti"], pid, "RTDOSE", "NII_rescaled", "RTDOSE.nii.gz"),
                        mask_dir=os.path.join(rt_dir, "RTSTRUCT_MINUS_PTV"),
                        output_path=os.path.join(config["paths"]["results"], pid, "DVH", f"DVH_RTSTRUCT_patient_{pid}.xlsx"),
                        d_values=config["dvh"]["d_values"],
                        d_cc_values=config["dvh"]["d_cc_values"],
                        v_values=config["dvh"]["v_values"],
                        overwrite=config["dvh"].get("overwrite", True),
                        mask_names=config["rtstruct"]["selected_structures"],
                        save_plot=config["dvh"].get("save_plot", True)
                    )
                    steps_done.append("DVH RTSTRUCT")

                # Warped RTSTRUCT + warped Dose DVH
                if config["dvh"].get("do_dvh_rtstruct_warped", True):
                    log_step("DVH — warped RTSTRUCT + warped dose")
                    subtract_ptv(
                        wmt_dir=os.path.join(config["paths"]["results"], pid, "RTSTRUCT_WARPED"),
                        ptv_total_path=os.path.join(
                            config["paths"]["results"], pid, "RTSTRUCT_WARPED", "ptv_total.nii.gz"
                        ),
                        output_dir=os.path.join(config["paths"]["results"], pid, "RTSTRUCT_WARPED_MINUS_PTV"),
                        overwrite=config["wmt_processing"].get("overwrite", True),
                        wmt_names=config["rtstruct"]["selected_structures"]
                    )
                    compute_dvh_metrics(
                        dose_path=os.path.join(config["paths"]["results"], pid, filenames["dose"]),
                        mask_dir=os.path.join(config["paths"]["results"], pid, "RTSTRUCT_WARPED_MINUS_PTV"),
                        output_path=os.path.join(config["paths"]["results"], pid, "DVH", f"DVH_RTSTRUCT_warped_{pid}.xlsx"),
                        d_values=config["dvh"]["d_values"],
                        d_cc_values=config["dvh"]["d_cc_values"],
                        v_values=config["dvh"]["v_values"],
                        overwrite=config["dvh"].get("overwrite", True),
                        mask_names=config["rtstruct"]["selected_structures"],
                        save_plot=config["dvh"].get("save_plot", True)
                    )
                    steps_done.append("DVH RTSTRUCT warped")

                # WMT DVH
                if config["dvh"].get("do_dvh_wmt", True):
                    log_step("DVH — warped WMT minus PTV")
                    compute_dvh_metrics(
                        dose_path=os.path.join(config["paths"]["results"], pid, filenames["dose"]),
                        mask_dir=os.path.join(config["paths"]["results"], pid, "WMT_minus_PTV"),
                        output_path=os.path.join(config["paths"]["results"], pid, "DVH", filenames["dvh_excel"]),
                        d_values=config["dvh"]["d_values"],
                        d_cc_values=config["dvh"]["d_cc_values"],
                        v_values=config["dvh"]["v_values"],
                        overwrite=config["dvh"].get("overwrite", True),
                        mask_names=config["wmt_processing"]["wmt_names"],
                        save_plot=config["dvh"].get("save_plot", True)
                    )
                    steps_done.append("DVH WMT")

                # DVH audit between native & warped RTSTRUCT
                if config["dvh"].get("do_dvh_rtstruct", True) and config["dvh"].get("do_dvh_rtstruct_warped", True):
                    log_step("Audit DVH difference — warped vs native RTSTRUCT")
                    audit_dvh_consistency(
                        dvh_native_path=os.path.join(config["paths"]["results"], pid, "DVH", f"DVH_RTSTRUCT_patient_{pid}.xlsx"),
                        dvh_warped_path=os.path.join(config["paths"]["results"], pid, "DVH", f"DVH_RTSTRUCT_warped_{pid}.xlsx"),
                        output_excel_path=os.path.join(config["paths"]["results"], pid, "DVH", f"DVH_diff_check_{pid}.xlsx"),
                        diff_plot_path=os.path.join(config["paths"]["results"], pid, "DVH", f"DVH_diff_check_{pid}.png"),
                        compare_plot_path=os.path.join(config["paths"]["results"], pid, "DVH", f"DVH_comparison_{pid}.png")
                    )

            # 13. Inverse‐warp WMT atlas → patient & export RTSTRUCT
            if config["pipeline"].get("do_syn_inverse", False):
                log_step("Inverse registration: WMT atlas → patient")
                WarpWMTInverse(
                    patient_id=pid,
                    wmt_dir=config["wmt_processing"]["wmt_dir"],
                    wmt_names=config["wmt_processing"]["wmt_names"],
                    transforms=[
                        os.path.join(config["paths"]["intermediate"], pid, "coregistration", "syn", config["suffixes"]["syn_invwarp"]),
                        os.path.join(config["paths"]["intermediate"], pid, "coregistration", "syn", config["suffixes"]["syn_affine"]),
                        os.path.join(config["paths"]["intermediate"], pid, "coregistration", "affine", config["suffixes"]["affine_mat"])
                    ],
                    reference_ct_path=os.path.join(config["paths"]["nifti"], pid, "CT"),
                    output_dir=os.path.join(config["paths"]["intermediate"], pid, "inverse_wmt"),
                    interpolator=config["interpolation"]["wmt"],
                    overwrite=config["wmt_processing"].get("overwrite", True)
                ).run()

                convert_wmt_to_rtstruct(
                    ct_dicom_dir=os.path.join(config["paths"]["sorted_dicom"], pid, "CT"),
                    wmt_nifti_dir=os.path.join(config["paths"]["intermediate"], pid, "inverse_wmt"),
                    output_rtstruct_path=os.path.join(config["paths"]["results"], pid, filenames["wmt"]),
                    structure_names=config["wmt_processing"]["wmt_names"],
                    overwrite=True
                )
                steps_done.append("Inverse WMT")

            # Final logging for this patient
            tracker.log_patient(pid, status="success", steps=steps_done)

        except Exception:
            import traceback
            tb = traceback.format_exc()
            logger.error(f"[FATAL] Pipeline failed for patient {pid}:\n{tb}")
            tracker.log_patient(pid, status="error", steps=steps_done, error=tb)

    # Save tracker log Excel
    final_log = tracker.save()
    print("\n\033[92m" + "═" * 100)
    print("Pipeline execution completed — log saved to:".center(100))
    print(str(final_log).center(100))
    print("═" * 100 + "\033[0m\n")


if __name__ == "__main__":
    main()
