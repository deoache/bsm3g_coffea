import argparse
import subprocess
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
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
    )
    parser.add_argument(
        "--samples",
        nargs="*",
        type=str,
        help="(Optional) List of samples to use. If omitted, all available samples will be used",
    )
    parser.add_argument(
        "--site",
        dest="site",
        default="root://xrootd-vanderbilt.sites.opensciencegrid.org:1094",
        type=str,
        help="site from which to read the signal samples",
    )
    parser.add_argument(
        "--skip_site",
        action="store_true",
        help="Skip white/black sites initialization",
    )
    parser.add_argument(
        "--add_signal",
        action="store_true",
        help="Build signal datasets",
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

    try:
        subprocess.run("voms-proxy-info -exists", shell=True, check=True)
    except subprocess.CalledProcessError:
        raise Exception(
            "VOMS proxy expired or non-existing: please run 'voms-proxy-init --voms cms'"
        )

    # Initialize site allowlist/blocklist only when using Rucio
    if not args.skip_site and args.discovery == "rucio":
        cmd = [
            "python3",
            "analysis/filesets/build_sites.py",
            "--year",
            args.year,
        ]
        subprocess.run(cmd, check=True)

    # Build input filesets using the selected discovery method
    cmd = [
        "python3",
        "analysis/filesets/build_filesets.py",
        "--year",
        args.year,
        f"--{args.discovery}",
    ]

    if args.samples:
        cmd.extend(["--samples", *args.samples])

    subprocess.run(cmd, check=True)

    # Optionally add signal samples
    if args.add_signal:
        signal_cmd = [
            "python3",
            "analysis/filesets/build_signal_filesets.py",
            "--year",
            args.year,
            "--site",
            args.site,
        ]
        subprocess.run(signal_cmd, check=True)
