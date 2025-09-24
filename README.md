# 🧠 TractoBrainRT Pipeline

TractoBrainRT is a Python-based pipeline for processing brain radiotherapy data.  
It takes as input patient DICOM files (CT, RTDOSE, RTSTRUCT) and produces quantitative dose information for specific brain structures — particularly white matter tracts (WMTs).

The pipeline converts, registers, and processes patient data to enable dose-volume analysis across individuals using a common anatomical reference frame.  
All data is spatially aligned to a standardized skull-stripped brain atlas that includes predefined WMT segmentations, allowing consistent evaluation of radiation dose delivered to these structures.

This tool was developed at Gustave Roussy in collaboration with Inserm UMR1030 to support retrospective clinical analysis and research on dose-related effects in the brain.

⚠️ **Important:** We recommend reading the full [📖 User Guide (PDF)](./user_guide_TractoBrainRT.pdf) for complete instructions, configuration details, and output interpretation.


---

## 🧬 What Does This Pipeline Do?

TractoBrainRT processes radiotherapy planning data (CT, RTDOSE, RTSTRUCT), aligns each patient to a standard anatomical brain atlas, and computes how much radiation was delivered to specific structures — especially cognitive-sensitive regions such as white matter tracts.

It is designed to answer clinically relevant questions like:

- What dose did the hippocampus or corpus callosum receive?
- Can we identify dose thresholds associated with cognitive decline?
- How much dose reaches brain regions outside the PTV?

It also supports exporting atlas-defined WMTs back into patient space as RTSTRUCTs for reuse in TPS.

---

## 🧠 Key Features

- 📁 Supports multiple patients in batch
- 🧾 Converts DICOM (CT, RTDOSE, RTSTRUCT) to NIfTI
- 🧠 Registers patient CT to a skull-stripped brain atlas (affine + SyN)
- 🧪 Warps dose and anatomical structures into atlas space
- 📉 Computes DVH metrics per structure (D%, Dcc, V%)
- 🔁 Optionally inverse-warps WMTs back to patient space
- 📤 Exports WMTs as DICOM RTSTRUCT for reuse in clinical tools

---

## 📊 Pipeline Overview

Below is the full processing chain for each patient:

```
1. DICOM Sorting (CT, RTDOSE, RTSTRUCT)
2. DICOM → NIfTI conversion
3. RTSTRUCT → binary mask conversion + standardization
4. Affine Registration (CT → Atlas)
5. SyN Registration (non-linear)
6. Warp Dose and RTSTRUCT to Atlas
7. Subtract PTV from WMTs (optional)
8. Compute DVH metrics (RTSTRUCT, RTSTRUCT-warped, WMT)
9. Optionally inverse-warp WMTs → patient space
10. Export as DICOM RTSTRUCT
```

Each step can be toggled via `config/config.yaml`.

---

## ⚙️ Requirements

- Python ≥ 3.8
- External CLI tool: [`dcm2niix`](https://github.com/rordenlab/dcm2niix/releases)
- OS: Linux / macOS / Windows (WSL recommended)

Install the Python dependencies in a virtual environment:

```bash
python -m venv venv_pipeline
source venv_pipeline/bin/activate  # or venv_pipeline\Scripts\activate on Windows
pip install -r requirements.txt
```

---

## 📁 Folder Structure

```
project_root/
├── config/                  # Configuration YAML files
├── data/
│   ├── raw/                 # Input DICOMs per patient
│   ├── sorted_dicom/        # Auto-sorted by modality
│   ├── nifti/               # Converted CT / dose / masks
│   ├── intermediate/        # Registration outputs
│   └── atlas/               # Reference T1 atlas and WMT masks
├── results/                 # Final outputs per patient
├── scripts/
│   ├── main.py              # Pipeline entry point
│   └── ...                  # Modular pipeline scripts
├── utils/                   # Logging, config, progress
├── logs/                    # Execution summary (.xlsx)
├── figures/                 # Optional images / diagrams
└── README.md
```

---

## ⚙️ Configuration

⚠️ **Important:** All behavior is defined in `config/config.yaml`.

You can control:
- Which steps to activate (sorting, registration, DVH, etc.) by setting parameters to true or false (e.g. `pipeline:`
                                                                                                          `  do_sort: true  `
                                                                                                          `  do_convert_ct: false`)
- Which structures to keep from RTSTRUCT
- Whether to inverse-warp WMTs
- Interpolation methods
- Path to the atlas, dcm2niix, and patient data

Also adjust `rtstruct_mapping.yaml` to standardize structure names (e.g. `tronc` → `brainstem`).

---

## 🚀 Running the Pipeline

1. Place patient DICOM folders into data/raw as follows :`data/raw/{patient_id_1}/CT.dcm, DOSE.dcm, RTSTRUCT.dcm`
                                                                  `{patient_id_2}/CT.dcm, DOSE.dcm, RTSTRUCT.dcm`
                                                                  `{patient_id_3}/CT.dcm, DOSE.dcm, RTSTRUCT.dcm`
                                                                  `...`                                            
2. Make sure all configuration is correct
3. Run the pipeline:

Avant de lancer le script :
export QT_QPA_PLATFORM=offscreen
python scripts/main.py

```bash
python scripts/main.py
```

Each folder under `data/raw/{patient_id}/` is processed independently.  
Intermediate files are saved in `data/intermediate/{patient_id}/`, final results in `results/{patient_id}/`.

Execution logs are written to:

```
logs/execution_log.xlsx
```

---

## ✅ Minimum Checklist Before Execution

- [ ] DICOM files are sorted per patient in `data/raw/`
- [ ] CT, RTDOSE, and RTSTRUCT are present
- [ ] RTSTRUCT contains a brain mask structure
- [ ] Atlas files (`ss_icbm.nii`, `icbm.nii`, WMT masks) are present in `data/atlas/`
- [ ] `config.yaml` is correctly set
- [ ] `dcm2niix` is installed and accessible from the terminal

---

## 📄 Documentation

Full guide with detailed steps, configuration explanations, output interpretation, and troubleshooting:  
📘 [Download User Guide (PDF)](./user_guide_TractoBrainRT.pdf)

---

## 👩‍⚕️ Contributors

- **Dr. Sophie Bockel** — Radiation Oncologist (Gustave Roussy)  
  [sophie.bockel@gustaveroussy.fr](mailto:sophie.bockel@gustaveroussy.fr)

- **Yanis Emeriau** — Freelance AI/ML Engineer
  [emeriauyanis@gmail.com](mailto:emeriauyanis@gmail.com)

---

## 📜 License

Licensed under the Apache License, Version 2.0.  
See the [LICENSE](./LICENSE) file for details.


---

## 🧠 Acknowledgements

Developed at **Gustave Roussy**  
In collaboration with **Inserm UMR1030 – Radiothérapie Moléculaire et Innovation Thérapeutique**  
This work supports ongoing efforts in brain toxicity research and cognitive sparing.




