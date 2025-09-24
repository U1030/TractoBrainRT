"""
standardize_rtstruct.py
------------------------

Standardizes RTSTRUCT NIfTI mask filenames in a given directory according to a
custom YAML-based anatomical mapping. Ensures consistent naming, adds laterality
tags (_L / _R), and renumbers PTV masks sequentially (ptv1, ptv2, ...).

Key Features:
-------------
- Detect anatomical structures via stem-based matching
- Append _L / _R for lateralized organs (if detected)
- Renumber PTV files to avoid gaps and enforce order
- Rename files even if only the casing changes
- Avoid filename collisions by appending _dupN
- Output an audit-ready CSV log of all operations

Parameters:
-----------
- directory     : str — Directory containing NIfTI mask files
- mapping_yaml  : str — Path to YAML file with canonical name mapping
- log_dir       : str — Output directory for the rename_log.csv

Expected YAML Structure:
------------------------
mapping:
  opticnerve: ["nerf optique", "n_optique"]
  ...
laterality:
  - opticnerve
  - cochlea
  - ...

"""

import os
import re
import csv
import yaml
from unidecode import unidecode

# ------------------------------------------------------------------
# String Normalization Utilities
# ------------------------------------------------------------------

def normalize_no_sep(text: str) -> str:
    """
    Normalize a string by removing accents, lowercase conversion,
    and stripping all non-letter characters.

    Example: "Nerf Optique Droit" -> "nerfoptiquedroit"
    """
    return re.sub(r'[^a-z]', '', unidecode(text).lower())


def strip_accents_lower(text: str) -> str:
    """
    Normalize a string by removing accents and converting to lowercase.
    Preserves whitespace and symbols.
    """
    return unidecode(text).lower()

# ------------------------------------------------------------------
# YAML Mapping Loader
# ------------------------------------------------------------------

def load_mapping(mapping_path: str):
    """
    Load anatomical mapping and laterality definitions from YAML file.

    Returns:
    --------
    stem_map : dict[str, list[str]]
        Canonical name → list of normalized stems
    lateralised : set[str]
        Set of canonical names requiring laterality (_L / _R)
    """
    with open(mapping_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    stem_map = {
        canon: [normalize_no_sep(stem) for stem in stems]
        for canon, stems in data["mapping"].items()
    }
    lateralised = set(data.get("laterality", []))
    return stem_map, lateralised

# ------------------------------------------------------------------
# Structure + Laterality Detection
# ------------------------------------------------------------------

def detect_structure(raw_name: str, stem_map: dict[str, list[str]]) -> str | None:
    """
    Try to infer canonical structure name from a raw filename using stem matching.
    """
    norm = normalize_no_sep(raw_name)
    items = sorted(
        stem_map.items(),
        key=lambda kv: max(len(s) for s in kv[1]),
        reverse=True
    )
    for canonical, stems in items:
        if any(stem in norm for stem in stems):
            return canonical
    return None


_LAT_MAP = {
    "gauche": "L", "gau": "L", "g": "L",
    "left": "L", "l": "L",
    "droite": "R", "droit": "R", "dro": "R", "d": "R",
    "right": "R", "r": "R",
}
_LAT_REGEX = re.compile(
    r'(?:[_\-]|^)(gauche|gau|g|left|l|droit|droite|dro|d|right|r)(?:[_\-]|$)', re.I
)

def detect_laterality(raw_name: str) -> str | None:
    """
    Detect whether a filename includes a laterality indicator (L/R).
    Returns "L", "R" or None.
    """
    m = _LAT_REGEX.search(strip_accents_lower(raw_name))
    if m:
        return _LAT_MAP.get(m.group(1).lower())
    return None

# ------------------------------------------------------------------
# Main Function
# ------------------------------------------------------------------

def standardise_rtstruct(directory: str, mapping_yaml: str, log_dir: str) -> None:
    """
    Standardize all RTSTRUCT mask filenames in the given directory according to mapping rules.

    Parameters:
    -----------
    directory : str
        Path to folder containing .nii.gz mask files
    mapping_yaml : str
        Path to YAML file with anatomical mapping
    log_dir : str
        Directory to write rename_log.csv

    Output:
    -------
    - In-place renamed files
    - rename_log.csv summarizing all changes
    """
    stem_map, lateralised = load_mapping(mapping_yaml)

    non_ptv_plan = []   # List of (old_path, new_path, lateral_missing_flag)
    ptv_entries  = []   # List of dicts with ptv number info
    log_rows     = []   # CSV log rows

    for file in sorted(os.listdir(directory)):
        if not file.lower().endswith(".nii.gz"):
            continue

        old_path = os.path.join(directory, file)
        base     = os.path.splitext(os.path.splitext(file)[0])[0]

        # Check if already a numbered PTV
        m_ptv = re.fullmatch(r'(ptv)(\d+)', base, re.I)
        if m_ptv:
            ptv_entries.append(
                {"old_path": old_path, "base": base, "number": int(m_ptv.group(2))}
            )
            continue

        organ = detect_structure(base, stem_map)
        if organ is None:
            log_rows.append([file, "", "IGNORED"])
            continue

        lat_missing = False
        if organ in lateralised:
            side = detect_laterality(base)
            if side:
                organ = f"{organ}_{side}"
            else:
                lat_missing = True

        if organ == "ptv":
            ptv_entries.append({"old_path": old_path, "base": base, "number": None})
            continue

        new_file = f"{organ}.nii.gz"
        new_path = os.path.join(directory, new_file)
        non_ptv_plan.append((old_path, new_path, lat_missing))

    # PTV renumbering (ptv1, ptv2, ..., sequential)
    ptv_entries.sort(key=lambda d: (d["number"] is None, d.get("number", 0), d["base"].lower()))
    for idx, entry in enumerate(ptv_entries, start=1):
        desired_file = f"ptv{idx}.nii.gz"
        desired_path = os.path.join(directory, desired_file)
        old_file = os.path.basename(entry["old_path"])

        if entry["base"].lower() == f"ptv{idx}":
            log_rows.append([old_file, desired_file, "ALREADY_OK"])
            continue

        rename_file(entry["old_path"], desired_path)
        log_rows.append([old_file, desired_file, "RENAMED"])

    # Apply non-PTV rename plan
    for old_path, new_path, lat_missing in non_ptv_plan:
        old_file = os.path.basename(old_path)
        new_file = os.path.basename(new_path)
        status = "RENAMED_NO_SIDE" if lat_missing else "RENAMED"
        status = rename_file(old_path, new_path, status, log_rows, old_file, new_file)

    # Write CSV log
    os.makedirs(log_dir, exist_ok=True)
    csv_path = os.path.join(log_dir, "rename_log.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as csvf:
        csv.writer(csvf).writerows([["old_name", "new_name", "status"], *log_rows])
    print(f"[standardise_rtstruct] log saved to {csv_path}")

# ------------------------------------------------------------------
# Rename Utility
# ------------------------------------------------------------------

def rename_file(old_path: str, target_path: str,
                status: str | None = None,
                log_rows: list | None = None,
                old_file: str | None = None,
                new_file: str | None = None):
    """
    Rename a file, handling:
    - Case-only differences (requires temp rename workaround on Windows)
    - File name collisions (adds _dupN suffixes)
    - Optional logging to log_rows list

    Returns:
    --------
    final_status : str
        Status string describing the type of rename applied
    """
    directory = os.path.dirname(old_path)
    if new_file is None:
        new_file = os.path.basename(target_path)
    if old_file is None:
        old_file = os.path.basename(old_path)

    # Case-only difference (e.g., PTV1 → ptv1)
    if old_file.lower() == new_file.lower():
        tmp_path = os.path.join(directory, f"__tmp__{new_file}")
        os.rename(old_path, tmp_path)
        os.rename(tmp_path, target_path)
        final_status = "RENAMED_CASE" if status is None else status
    else:
        # Handle filename collision (append _dup1, _dup2...)
        dest_path = target_path
        if os.path.exists(dest_path):
            base = os.path.splitext(new_file)[0]
            idx = 1
            while True:
                dup_file = f"{base}_dup{idx}.nii.gz"
                dest_path = os.path.join(directory, dup_file)
                if not os.path.exists(dest_path):
                    new_file = dup_file
                    break
                idx += 1
        os.rename(old_path, dest_path)
        final_status = "RENAMED" if status is None else status

    if log_rows is not None:
        log_rows.append([old_file, new_file, final_status])
    return final_status