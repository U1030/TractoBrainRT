"""
execution_tracker.py
--------------------

Utility for logging pipeline execution summaries across patients.

Each call to `log_patient()` appends a row containing:
- Patient ID
- Global status (e.g. "Success", "Error")
- List of steps completed
- Optional error message
- Timestamp

All logs are saved into a single Excel file: `logs/execution_log.xlsx`.

Useful for auditing large batch runs and identifying failed steps.

Dependencies
------------
- pandas
- datetime
- pathlib
"""

import pandas as pd
from datetime import datetime
from pathlib import Path


class ExecutionTracker:
    """
    Tracks execution status of multiple patients through the pipeline.

    Parameters
    ----------
    log_dir : str, optional
        Directory where the execution log Excel file will be stored.

    Attributes
    ----------
    log_path : Path
        Full path to the Excel log file.
    logs : list[dict]
        In-memory log records.
    """

    # List of all known processing steps
    STEPS = [
        "Sort DICOM", "Convert CT", "Convert Dose", "Convert RTSTRUCT",
        "Affine", "SyN", "Warp Dose", "Warp RTSTRUCT",
        "Subtract PTV", "DVH", "Inverse WMT"
    ]

    def __init__(self, log_dir: str = "logs"):
        """
        Initialize the tracker and load previous logs if any.

        Parameters
        ----------
        log_dir : str, optional
            Folder to store the Excel log file.
        """
        Path(log_dir).mkdir(exist_ok=True)
        self.log_path = Path(log_dir) / "execution_log.xlsx"

        if self.log_path.exists():
            df_existing = pd.read_excel(self.log_path)
            self.logs = df_existing.to_dict(orient="records")
        else:
            self.logs = []

    def log_patient(
        self,
        patient_id: str,
        status: str,
        steps: list[str] | None = None,
        error: str = ""
    ):
        """
        Log the execution result for a given patient.

        Parameters
        ----------
        patient_id : str
            Identifier of the patient.
        status : str
            Global outcome (e.g. "Success", "Error").
        steps : list of str, optional
            List of completed steps. If None, assumes no steps succeeded.
        error : str, optional
            Optional error message or traceback.
        """
        if steps is None:
            steps = []

        if not isinstance(steps, list):
            raise TypeError(
                f"[ExecutionTracker] 'steps' must be a list of strings, got: {type(steps).__name__}"
            )

        record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "patient_id": patient_id,
            "status": status,
            "error": error
        }

        for step in self.STEPS:
            record[step] = step in steps

        self.logs.append(record)

    def save(self):
        """
        Save all accumulated records into the Excel log file.

        Returns
        -------
        Path
            Path to the written Excel file.
        """
        df = pd.DataFrame(self.logs)
        df.to_excel(self.log_path, index=False)
        return self.log_path
