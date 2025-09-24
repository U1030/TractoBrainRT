"""
select_rtstruct.py
------------------

Utility for selecting a subset of RTSTRUCT masks from a directory based on configurable rules.

This function is typically used to filter which structures should be retained
for further processing (e.g., DVH analysis, registration, export).

Selection Logic:
----------------
- Uses an explicit keep_list defined in configuration (e.g., from YAML)
- Special rule for hippocampus: keep L/R only if both are present
- Special rule for PTV: allows wildcard matching (ptv, ptv1, ptv2...)

Parameters:
-----------
- directory : str
    Path to a folder containing .nii.gz masks
- keep_list : Iterable[str]
    List of structure names to retain (without extensions)

Returns:
--------
- List[str]
    Sorted list of base filenames (no extension) to retain

Example Output:
---------------
["brain", "ptv1", "ptv2", "opticnerve_L"]
"""

import os
import re
from typing import Iterable, List, Set

def select_rtstruct_masks(directory: str,
                          keep_list: Iterable[str]) -> List[str]:
    """
    Filters the available NIfTI masks in a directory using multiple criteria.

    Parameters
    ----------
    directory : str
        Folder containing the RTSTRUCT .nii.gz mask files
    keep_list : Iterable[str]
        Structure names to retain (case-insensitive, no extension)

    Returns
    -------
    List[str]
        List of mask names (without extension) to keep
    """
    # Get all available mask names in the folder (basename, lowercase)
    present = {os.path.splitext(os.path.splitext(f)[0])[0].lower()
               for f in os.listdir(directory) if f.lower().endswith(".nii.gz")}

    keep_set: Set[str] = {k.lower() for k in keep_list}

    # -----------------------------------------------------------------
    # Rule: Keep both hippocampus_L and hippocampus_R only if both are present
    hippo_L, hippo_R = "hippocampus_l", "hippocampus_r"
    if hippo_L in keep_set or hippo_R in keep_set:
        if not ({hippo_L, hippo_R} <= present):
            keep_set.discard(hippo_L)
            keep_set.discard(hippo_R)

    # -----------------------------------------------------------------
    # Rule: Allow wildcard PTV family (ptv, ptv1, ptv2, ...)
    out: set[str] = set()
    for name in present:
        if name in keep_set:
            out.add(name)
        elif "ptv" in keep_set and re.fullmatch(r'ptv\d*', name):
            out.add(name)

    # Log how many structures were selected
    print(f"[RTSTRUCT SELECT] Selected {len(out)} structure(s) out of {len(present)} present.")

    return sorted(out)