import argparse
import subprocess
from pathlib import Path

from analysis.filesets.utils import get_datasets_to_run_over, fileset_checker

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-w",
        "--workflow",
        dest="workflow",
        type=str,
        choices=[
            f.stem for f in (Path.cwd() / "analysis" / "workflows").glob("*.yaml")
        ],
        help="workflow to run",
    )
    parser.add_argument(
        "-y",
        "--year",
        dest="year",
        type=str,
        choices=[
            "2016preVFP",
            "2016postVFP",
            "2017",
            "2018",
            "2022preEE",
            "2022postEE",
            "2023preBPix",
            "2023postBPix",
            "2024",
            "2025",
        ],
        help="dataset year",
    )
    parser.add_argument(
        "--nfiles",
        dest="nfiles",
        type=int,
        default=10,
        help="number of root files to include in each dataset partition (default 10)",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Enable Condor job submission. If not provided, it just builds condor files",
    )
    parser.add_argument(
        "--eos",
        action="store_true",
        help="Enable saving outputs to /eos",
    )
    parser.add_argument(
        "--output_format",
        type=str,
        default="coffea",
        choices=["coffea", "parquet"],
        help="format of output file",
    )
    parser.add_argument(
        "-l",
        "--label",
        type=str,
        default="",
        help="label for the output directory",
    )
    parser.add_argument(
        "--global",
        dest="use_global",
        action="store_true",
        help="Use the CMS global redirector for partition filesets",
    )
    parser.add_argument(
        "-e",
        "--executor",
        dest="executor",
        type=str,
        choices=["futures", "iterative"],
        default="futures",
        help="executor to run the processor",
    )

    # Mutually exclusive dataset discovery methods
    discovery_group = parser.add_mutually_exclusive_group()

    discovery_group.add_argument(
        "--das",
        dest="discovery",
        action="store_const",
        const="das",
        help="Use dasgoclient for dataset discovery.",
    )
    discovery_group.add_argument(
        "--rucio",
        dest="discovery",
        action="store_const",
        const="rucio",
        help="Use DataDiscoveryCLI (Rucio) for dataset discovery (Default).",
    )

    parser.set_defaults(discovery="rucio")
    args = parser.parse_args()

    # Get the datasets associated with the selected workflow and year
    datasets_to_run = get_datasets_to_run_over(
        args.workflow,
        args.year,
    )

    # Check and generate missing filesets using the selected discovery method
    fileset_checker(
        samples=datasets_to_run,
        year=args.year,
        discovery=args.discovery,
    )

    # Prepare or submit Condor jobs for each dataset
    cmd = ["python3", "submit_condor.py"]

    for dataset in datasets_to_run:
        cmd_args = [
            "--workflow",
            args.workflow,
            "--year",
            args.year,
            "--dataset",
            dataset,
            "--nfiles",
            str(args.nfiles),
            "--output_format",
            args.output_format,
            "--executor",
            args.executor,
            f"--{args.discovery}",
        ]

        if args.submit:
            cmd_args.append("--submit")

        if args.eos:
            cmd_args.append("--eos")

        if args.label:
            cmd_args.extend(["--label", args.label])

        if args.use_global:
            cmd_args.append("--global")

        subprocess.run(cmd + cmd_args, check=True)
