"""Strict sample accumulation, locally or through independent HTCondor jobs."""

import argparse
import json
import logging
import os
import shlex
import subprocess
import time
import uuid
from pathlib import Path

from coffea.processor import accumulate
from coffea.util import load, save

LCG_SETUP = "/cvmfs/sft.cern.ch/lcg/views/LCG_110/x86_64-el9-gcc13-opt/setup.sh"
# Accumulation is serial but can be memory intensive.
REQUEST_CPUS = 4
REQUEST_MEMORY = 3000 * REQUEST_CPUS
POLL_SECONDS = 15
TIMEOUT_SECONDS = 24 * 3600


def load_with_retry(path, max_retries=3, retry_delay=2):
    """Retry transient read failures; never silently skip an input."""
    for attempt in range(1, max_retries + 1):
        try:
            return load(str(path))
        except Exception:
            if attempt == max_retries:
                raise
            logging.warning("Retry %s/%s reading %s", attempt, max_retries, path)
            time.sleep(retry_delay * attempt)


def accumulate_sample(files, progress=None):
    """Accumulate all files belonging to one sample."""
    if not files:
        raise ValueError("No input files supplied")
    result = None
    for index, path in enumerate(files, 1):
        output = load_with_retry(path)
        if not isinstance(output, dict) or "histograms" not in output:
            raise ValueError(f"Expected histogram output in {path}")
        if "sumw" not in output.get("metadata", {}):
            raise ValueError(f"Missing normalization metadata in {path}")
        result = output if result is None else accumulate([result, output])
        if progress is not None:
            progress(index, len(files))
    return result


def atomic_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def worker(run_dir, index):
    """Worker entry point; publish success only after writing the output."""
    run_dir = Path(run_dir)
    entry = json.loads((run_dir / "manifest.json").read_text())[index]
    status = run_dir / f"{index}.json"
    target = run_dir / f"{index}.coffea"
    tmp = run_dir / f"{index}.coffea.tmp"
    try:

        def progress(done, total):
            atomic_json(status, {"state": "running", "done": done, "total": total})

        result = accumulate_sample(entry["files"], progress)
        save(result, str(tmp))
        tmp.replace(target)
        atomic_json(status, {"state": "success", "done": len(entry["files"])})
    except Exception as exc:
        atomic_json(status, {"state": "failed", "error": repr(exc)})
        tmp.unlink(missing_ok=True)
        raise


def condor_records(command):
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(result.stdout or "[]")


def wait_for_jobs(run_dir, cluster, entries):
    """Require successful worker output; distinguish absent jobs from success."""
    deadline = time.monotonic() + TIMEOUT_SECONDS
    previous = None
    absent_since = {}
    while time.monotonic() < deadline:
        completed = set()
        for index, entry in enumerate(entries):
            status_path = run_dir / f"{index}.json"
            if status_path.exists():
                status = json.loads(status_path.read_text())
                if status["state"] == "failed":
                    raise RuntimeError(f"{entry['sample']}: {status['error']}")
                if (
                    status["state"] == "success"
                    and (run_dir / f"{index}.coffea").exists()
                ):
                    completed.add(index)
        if len(completed) == len(entries):
            return
        try:
            active = condor_records(["condor_q", str(cluster), "-json"])
            history = condor_records(["condor_history", str(cluster), "-json"])
        except (subprocess.CalledProcessError, ValueError) as exc:
            logging.warning("Cannot query HTCondor: %s", exc)
            time.sleep(POLL_SECONDS)
            continue
        records = {
            int(ad["ProcId"]): ad
            for ad in history + active
            if int(ad.get("ClusterId", -1)) == cluster
        }
        for index, entry in enumerate(entries):
            if index in completed:
                continue
            ad = records.get(index)
            if ad and (
                ad.get("JobStatus") in (3, 5)
                or ad.get("ExitBySignal", False)
                or (ad.get("JobStatus") == 4 and ad.get("ExitCode", 0) != 0)
            ):
                raise RuntimeError(
                    f"Condor job {cluster}.{index} failed or held: {entry['sample']}"
                )
            if ad is None or ad.get("JobStatus") == 4:
                since = absent_since.setdefault(index, time.monotonic())
                if time.monotonic() - since > 120:
                    raise RuntimeError(
                        f"No successful output for {cluster}.{index}: {entry['sample']}"
                    )
            else:
                absent_since.pop(index, None)
        counts = (len(completed), len(entries))
        if counts != previous:
            logging.info("HTCondor accumulation: %s/%s samples complete", *counts)
            previous = counts
        time.sleep(POLL_SECONDS)
    raise TimeoutError(f"Timed out waiting for cluster {cluster}; inspect {run_dir}")


def accumulate_samples(grouped_outputs, output_dir, submit=False):
    """Return unscaled histogram outputs keyed by sample name."""
    if not grouped_outputs:
        raise ValueError("No sample outputs found")
    if not submit:
        outputs = {}
        for sample, files in grouped_outputs.items():
            logging.info("Processing %s", sample)
            outputs[sample] = accumulate_sample(sorted(files))
        return outputs

    # Unique directory prevents stale results and concurrent-run collisions.
    # Both the repository and this output directory must be visible to workers.
    run_dir = Path(output_dir).resolve() / ".condor_accumulation" / uuid.uuid4().hex
    run_dir.mkdir(parents=True)
    entries = [
        {"sample": sample, "files": [str(Path(f).resolve()) for f in sorted(files)]}
        for sample, files in grouped_outputs.items()
    ]
    atomic_json(run_dir / "manifest.json", entries)
    repo = Path(__file__).resolve().parents[2]
    script = run_dir / "worker.sh"
    script.write_text(
        "#!/bin/bash -e\n"
        f"source {shlex.quote(LCG_SETUP)}\n"
        "export XRD_NETWORKSTACK=IPv4\n"
        "export XRD_RUNFORKHANDLER=1\n"
        f"cd {shlex.quote(str(repo))}\n"
        "python3 -m analysis.postprocess.condor_accumulator "
        f'--run-dir {shlex.quote(str(run_dir))} --index "$1"\n'
    )
    script.chmod(0o755)
    proxy = Path(os.environ.get("X509_USER_PROXY", f"/tmp/x509up_u{os.getuid()}"))
    if not proxy.is_file():
        raise FileNotFoundError(f"Missing X509 proxy: {proxy}")
    submit_file = run_dir / "accumulate.sub"
    submit_file.write_text(
        f"executable = {script}\n"
        "arguments = $(Process)\n"
        f"output = {run_dir}/$(Process).out\n"
        f"error = {run_dir}/$(Process).err\n"
        f"log = {run_dir}/cluster.log\n"
        "should_transfer_files = YES\n"
        "when_to_transfer_output = ON_EXIT\n"
        "use_x509userproxy = True\n"
        f"x509userproxy = {proxy.resolve()}\n"
        f"request_cpus = {REQUEST_CPUS}\n"
        f"request_memory = {REQUEST_MEMORY}\n"
        '+JobFlavour = "longlunch"\n'
        f"queue {len(entries)}\n"
    )
    result = subprocess.run(
        ["condor_submit", "-terse", str(submit_file)],
        capture_output=True,
        text=True,
        check=True,
    )
    cluster = int(result.stdout.strip().split()[0].split(".")[0])
    logging.info("Submitted cluster %s; logs and outputs: %s", cluster, run_dir)
    try:
        wait_for_jobs(run_dir, cluster, entries)
        return {
            entry["sample"]: load_with_retry(run_dir / f"{index}.coffea")
            for index, entry in enumerate(entries)
        }
    except (Exception, KeyboardInterrupt):
        logging.error(
            "Accumulation interrupted; inspect cluster %s and %s", cluster, run_dir
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Internal HTCondor accumulation worker"
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--index", required=True, type=int)
    args = parser.parse_args()
    worker(args.run_dir, args.index)
