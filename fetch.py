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
        "--image",
        dest="image",
        type=str,
        default="/cvmfs/unpacked.cern.ch/registry.hub.docker.com/coffeateam/coffea-dask-almalinux9:2025.10.1-py3.10",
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
    # Mutually exclusive group for dataset discovery strategy
    discovery_group = parser.add_mutually_exclusive_group()
    discovery_group.add_argument(
        "--das",
        dest="discovery",
        action="store_const",
        const="das",
        help="Use dasgoclient for dataset discovery (Default).",
    )
    discovery_group.add_argument(
        "--rucio",
        dest="discovery",
        action="store_const",
        const="rucio",
        help="Use DataDiscoveryCLI (Rucio) for dataset discovery.",
    )
    parser.set_defaults(discovery="rucio")

    args = parser.parse_args()

    try:
        subprocess.run("voms-proxy-info -exists", shell=True, check=True)
    except subprocess.CalledProcessError:
        raise Exception(
            "VOMS proxy expired or non-existing: please run 'voms-proxy-init --voms cms'"
        )

    if not args.skip_site and args.discovery == "rucio":
        # initialize white/black sites
        cmd = f"python3 analysis/filesets/build_sites.py --year {args.year}"
        subprocess.run(cmd, shell=True)

    samples_str = " ".join(args.samples) if args.samples else ""
    cmd = f"python3 analysis/filesets/build_filesets.py --year {args.year} --samples {samples_str}"
    if args.discovery == "rucio":
        cmd += " --rucio"
    else:
        cmd += " --das"
    subprocess.run(cmd, shell=True)

    # add signal samples
    signal_cmd = f"python3 analysis/filesets/build_signal_filesets.py --year {args.year} --site {args.site}"
    subprocess.run(signal_cmd, shell=True)
