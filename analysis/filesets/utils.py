import re
import glob
import yaml
import json
import subprocess
import numpy as np
from pathlib import Path
from collections import defaultdict
from analysis.workflows.config import WorkflowConfigBuilder


def get_rootfiles(year: str, dataset: str) -> list[str]:
    """Return ROOT files found in the dataset directory or its subdirectories."""
    fileset_path = Path.cwd() / "analysis" / "filesets"

    with (fileset_path / f"{year}_fileset.yaml").open() as f:
        dataset_config = yaml.safe_load(f)[dataset]

    dataset_path = Path(dataset_config["path"])
    root_files = sorted(dataset_path.glob("*.root"))

    if not root_files:
        root_files = sorted(dataset_path.glob("*/*.root"))

    if not root_files:
        raise FileNotFoundError(
            f"No .root files found in {dataset_path} "
            "or its immediate subdirectories."
        )

    return [str(path) for path in root_files]


def divide_list(lst: list, nfiles: int = 20) -> list:
    """Divide a list into sublists such that each sublist has at least 20 elements."""
    if len(lst) < nfiles:
        return [lst]
    # Dynamically calculate the number of sublists such that each has at least 20 elements
    n = len(lst) // nfiles  # This gives the number of groups with at least 20 elements
    if len(lst) % nfiles != 0:
        n += 1  # Increase n by 1 if there is a remainder, to accommodate extra elements
    # Divide the list into 'n' sublists
    size = len(lst) // n
    remainder = len(lst) % n
    result = []
    start = 0
    for i in range(n):
        if i < remainder:
            end = start + size + 1
        else:
            end = start + size
        result.append(lst[start:end])
        start = end
    return result


def get_dataset_config(year):
    aux_year_map = {
        "2016": "2016preVFP",
        "2022": "2022preEE",
        "2023": "2023preBPix",
    }
    aux_year = aux_year_map.get(year, year)
    fileset_path = Path(f"{Path.cwd()}/analysis/filesets")
    run_key = "Run3" if year.startswith("202") else "Run2"
    nano_version = (
        "nanov15"
        if year in ("2024", "2025")
        else ("nanov9" if run_key == "Run2" else "nanov12")
    )
    with open(f"{fileset_path}/{aux_year}_{nano_version}.yaml", "r") as f:
        dataset_config = yaml.safe_load(f)
    return dataset_config


def get_dataset_key(dataset, year):
    dataset_config = get_dataset_config(year)
    for dataset_key in dataset_config:
        if dataset.startswith(dataset_key):
            if dataset_config[dataset_key]["process"] == "Data":
                return dataset_config[dataset_key]["key"]
            else:
                return "MC"


def get_dataset_era(dataset, year):
    dataset_config = get_dataset_config(year)
    for dataset_key in dataset_config:
        if dataset.startswith(dataset_key):
            return dataset_config[dataset_key]["era"]


def modify_site_list(year: str, site: str, status: str) -> None:
    """
    Move a given site to the specified status list ("white" or "black")

    Parameters:
    -----------
        site: The site identifier to modify.
        status: Desired list to move the site to ("white" or "black").
    """
    yaml_file = Path.cwd() / "analysis" / "filesets" / f"{year}_sites.yaml"
    with open(yaml_file, "r") as f:
        data = yaml.safe_load(f)

    if status == "white":
        if site not in data["white"]:
            data["white"].append(site)
        if site in data["black"]:
            data["black"].remove(site)
    else:
        if site not in data["black"]:
            data["black"].append(site)
        if site in data["white"]:
            data["white"].remove(site)

    with open(yaml_file, "w") as f:
        yaml.dump(data, f, default_flow_style=False)


def get_datasets_map(year: str):
    dataset_config = get_dataset_config(year)
    datasets_map = {}
    for sample in dataset_config:
        key = dataset_config[sample]["key"]
        if key in datasets_map:
            datasets_map[key] += [sample]
        else:
            datasets_map[key] = [sample]
    return datasets_map


def get_datasets_to_run_over(workflow: str, year: str):
    config_builder = WorkflowConfigBuilder(workflow=workflow)
    workflow_config = config_builder.build_workflow_config()

    samples_keys_to_run_over = []
    if "data" in workflow_config.datasets:
        data_samples = workflow_config.datasets["data"]
        samples_keys_to_run_over += data_samples
    if "mc" in workflow_config.datasets:
        mc_samples = workflow_config.datasets["mc"]
        samples_keys_to_run_over += mc_samples
    if "signal" in workflow_config.datasets:
        signal_samples = workflow_config.datasets["signal"]
        samples_keys_to_run_over += signal_samples

    datasets_to_run_over = []
    datasets_map = get_datasets_map(year)
    for key in samples_keys_to_run_over:
        if key not in datasets_map:
            print(f"\n{key} not availabe for {year}!")
            continue
        datasets_to_run_over += datasets_map[key]
    return datasets_to_run_over


def fileset_checker(
    samples: list,
    year: str,
    discovery: str = "rucio",
):
    """check if the fileset for the given year exists, generate it otherwise"""

    filesets_path = Path.cwd() / "analysis" / "filesets"
    fileset_file = filesets_path / f"fileset_{year}_NANO_lxplus.json"

    build_input_fileset = False
    if not fileset_file.exists():
        build_input_fileset = True
    else:
        with open(fileset_file, "r") as f:
            filesets = json.load(f)
        build_input_fileset = any(ds not in filesets for ds in samples)

    if build_input_fileset:
        print("\nBuilding input filesets for:")
        print(yaml.dump(samples, default_flow_style=False, sort_keys=False, indent=2))
        if discovery not in ("rucio", "das"):
            raise ValueError(f"Invalid discovery method: {discovery}")

        cmd = [
            "python3",
            "fetch.py",
            "--year",
            year,
            "--samples",
            *samples,
            f"--{discovery}",
        ]

        subprocess.run(cmd, check=True)


def get_process_maps(workflow_config, year):
    datasets = workflow_config.datasets
    dataset_configs = get_dataset_config(year)
    sample_keys = np.concatenate(list(datasets.values())).tolist()
    processes = []
    process_name_map = {}
    key_process_map = {}
    for sample in dataset_configs:
        sample_key = dataset_configs[sample]["key"]
        if sample_key in sample_keys:
            sample_process = dataset_configs[sample]["process"]
            if sample_process not in processes:
                processes.append(sample_process)
                process_name_map[sample_process] = sample
                key_process_map[sample_key] = sample_process
    return sorted(processes), process_name_map, key_process_map


def extract_xrootd_errors(error_files: list) -> set[str]:
    """
    Extract unique XRootD endpoints from Condor error logs.

    Parameters
    ----------
    error_files : list
        Paths to Condor error log files.

    Returns
    -------
    set[str]
        Unique XRootD endpoints found in the logs.
    """
    xrootd_errs = set()

    for error_file in error_files:
        with open(error_file, "r") as f:
            err_content = f.read()

        xrootd_matches = re.findall(
            r"root://[a-zA-Z0-9\-.]+(?::\d+)?",
            err_content,
        )
        xrootd_errs.update(xrootd_matches)

    return xrootd_errs
