"""
config.py
---------

Utility to load the YAML configuration file used by the pipeline.

The config file must be located at:
    <project_root>/config/config.yaml

This function works from any script location by resolving absolute paths.

Dependencies
------------
- yaml
- os
"""

import os
import yaml


def load_config(config_filename: str = "config.yaml") -> dict:
    """
    Load the central YAML configuration file.

    Parameters
    ----------
    config_filename : str, optional
        Name of the config file (default is "config.yaml").

    Returns
    -------
    dict
        Parsed YAML config as a dictionary.

    Raises
    ------
    FileNotFoundError
        If the configuration file is not found in /config/.
    """
    # Get absolute path to current file
    current_file = os.path.abspath(__file__)

    # Navigate back to project root (assumes utils/ is one level deep)
    project_root = os.path.dirname(os.path.dirname(current_file))

    # Build the full path to config/config.yaml
    config_path = os.path.join(project_root, "config", config_filename)

    # Check if file exists
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    # Load YAML config
    with open(config_path, "r") as f:
        return yaml.safe_load(f)
