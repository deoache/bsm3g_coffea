"""HTCondor dataset-level postprocessing for Coffea and Parquet outputs.

Dataset-level histogram processing:
  * coffea: accumulate partition histograms and metadata per dataset.
  * parquet: optionally merge event Parquets, fill unscaled histograms and
    accumulate original Coffea metadata per dataset.

All successful dataset outputs share the EOS layout:
    <output_dir>/histograms/<dataset>.coffea

HTCondor scripts, manifests and logs remain under <repo>/condor (AFS).
Submission is asynchronous: the only authority for completion is the set of
validated output files in EOS, never the state of the batch scheduler.

Histogram normalization, physics process grouping, reports and plots are handled by
run_postprocess.py, which uses the same output mapping for either input format.
Local Coffea accumulation is handled separately by run_postprocess.py.
"""

import argparse
import copy
import json
import logging
import os
import shlex
import subprocess
import uuid
from pathlib import Path

from coffea.processor import accumulate
from coffea.util import load, save

from analysis.filesets.utils import get_dataset_config

LCG_SETUP = "/cvmfs/sft.cern.ch/lcg/views/LCG_110/x86_64-el9-gcc13-opt/setup.sh"
REQUEST_CPUS = 4
REQUEST_MEMORY_MB = 12000
JOB_FLAVOUR = "longlunch"


def _confirm(prompt):
    """Default to NO, including when input is not interactive."""
    while True:
        try:
            reply = input(f"{prompt} [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        if reply in ("y", "yes"):
            return True
        if reply in ("", "n", "no"):
            return False
        print("Please answer y or n.")


def _atomic_json(path, obj):
    path = Path(path)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(obj, indent=2))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _partition_dirs(output_dir, dataset, known_datasets):
    """Match X and X_<integer>, never a distinct YAML dataset such as X_50."""
    configured = set(known_datasets)
    for child in sorted(Path(output_dir).iterdir()):
        if not child.is_dir():
            continue
        if child.name == dataset:
            yield child
        elif (
            child.name not in configured
            and child.name.startswith(dataset + "_")
            and child.name[len(dataset) + 1 :].isdigit()
        ):
            yield child


def build_manifest(
    grouped_outputs,
    output_dir,
    workflow,
    year,
    categories,
    output_format,
    skipshifts=False,
    batch_size=50000,
    skipmerging=False,
):
    """Discover dataset inputs; metadata Coffea files are always retained."""
    if output_format not in ("coffea", "parquet"):
        raise ValueError(f"Unsupported output format: {output_format}")
    root = Path(output_dir).resolve()
    config = get_dataset_config(year)
    entries = []
    total_nominal = total_shifted = 0
    total = len(grouped_outputs)
    if output_format == "parquet":
        logging.info(
            "Discovering original Parquet inputs for %d datasets "
            "(skipshifts requested=%s)...",
            total,
            skipshifts,
        )
    else:
        logging.info(
            "Discovering partition-level Coffea inputs for %d datasets...", total
        )

    for index, sample in enumerate(sorted(grouped_outputs), 1):
        logging.info("Discovering inputs: dataset %d/%d (%s)", index, total, sample)
        if sample not in config:
            raise ValueError(f"Dataset {sample} is absent from {year} YAML")
        coffea_files = sorted(
            set(str(Path(p).resolve()) for p in grouped_outputs[sample])
        )
        if not coffea_files:
            raise ValueError(f"No partition-level Coffea inputs for {sample}")
        entry = {"sample": sample, "metadata_files": coffea_files}
        if output_format == "parquet":
            inputs = {}
            is_mc = config[sample]["era"] == "MC"
            partitions = list(_partition_dirs(root, sample, config))
            for category in categories:
                nominal, shifts = [], {}
                for partition in partitions:
                    category_dir = partition / category
                    nominal += [
                        str(p.resolve()) for p in sorted(category_dir.glob("*.parquet"))
                    ]
                    if is_mc and not skipshifts and category_dir.is_dir():
                        for shift_dir in sorted(category_dir.iterdir()):
                            if shift_dir.is_dir():
                                files = [
                                    str(p.resolve())
                                    for p in sorted(shift_dir.glob("*.parquet"))
                                ]
                                if files:
                                    shifts.setdefault(shift_dir.name, []).extend(files)
                if skipmerging or not nominal:
                    # Retain ability to reuse merged outputs after original chunks
                    # have been relocated. Never silently treat missing originals as
                    # a completed merge unless the merged file actually exists.
                    target = root / "nominal" / category / f"{sample}.parquet"
                    if target.is_file() and not nominal:
                        nominal = [str(target.resolve())]
                    if is_mc and not skipshifts:
                        for target in sorted(
                            root.glob(f"shifts/*/{category}/{sample}.parquet")
                        ):
                            if target.is_file():
                                shifts.setdefault(
                                    target.parent.parent.name, [str(target.resolve())]
                                )
                if not nominal:
                    logging.warning(
                        "No nominal Parquet inputs for %s/%s; treating nominal as empty. "
                        "Verify production completeness (metadata alone does not prove zero selected events).",
                        sample,
                        category,
                    )
                inputs[category] = {
                    "nominal": sorted(set(nominal)),
                    "shifts": {
                        key: sorted(set(paths)) for key, paths in sorted(shifts.items())
                    },
                }
                total_nominal += len(inputs[category]["nominal"])
                total_shifted += sum(
                    len(v) for v in inputs[category]["shifts"].values()
                )
            entry["inputs"] = inputs
        entries.append(entry)

    effective_skipshifts = bool(
        skipshifts or output_format != "parquet" or total_shifted == 0
    )
    if output_format == "parquet":
        logging.info(
            "Input discovery completed: %d datasets, %d nominal files, %d shifted files",
            len(entries),
            total_nominal,
            total_shifted,
        )
        logging.info("Effective skipshifts=%s", effective_skipshifts)
    else:
        logging.info(
            "Input discovery completed: %d datasets, %d original Coffea files",
            len(entries),
            sum(len(e["metadata_files"]) for e in entries),
        )
    return {
        "format_version": 3,
        "output_dir": str(root),
        "output_format": output_format,
        "workflow": workflow,
        "year": year,
        "categories": list(categories),
        "skipshifts": effective_skipshifts,
        "skipmerging": bool(skipmerging),
        "batch_size": int(batch_size),
        "entries": entries,
    }


def _merged_paths(root, entry, skipshifts):
    sample = entry["sample"]
    for category, inputs in entry["inputs"].items():
        if inputs["nominal"]:
            yield root / "nominal" / category / f"{sample}.parquet"
        if not skipshifts:
            for shift in inputs["shifts"]:
                yield root / "shifts" / shift / category / f"{sample}.parquet"


def _parquet_readable(path):
    """Validate existence and Parquet footer without loading all event rows."""
    if not path.is_file():
        return False
    try:
        import pyarrow.parquet as pq

        with pq.ParquetFile(path) as reader:
            _ = reader.metadata.num_rows
        return True
    except Exception:
        return False


def _read_payload(path, output_format, workflow, year, skipshifts):
    """Read canonical payload; also accept historical bare-Parquet histograms."""
    value = load(str(path))
    if not isinstance(value, dict) or not value:
        raise ValueError("Not a nonempty histogram mapping")
    if "histograms" in value and "metadata" in value:
        if not isinstance(value["histograms"], dict) or not value["histograms"]:
            raise ValueError("Missing histogram dictionary")
        if not isinstance(value["metadata"], dict) or "sumw" not in value["metadata"]:
            raise ValueError("Missing normalization metadata")
        info = value.get("_dataset_postprocess")
        if info is not None:
            if info.get("output_format") != output_format:
                raise ValueError(
                    "Dataset output was produced from the other input format"
                )
            if info.get("workflow") != workflow or info.get("year") != year:
                raise ValueError("Workflow/year mismatch")
            if (
                output_format == "parquet"
                and bool(info.get("skipshifts")) != skipshifts
            ):
                raise ValueError("Object-shift configuration mismatch")
        elif output_format == "parquet":
            # A full production Coffea result must not silently be reused as
            # a reconstructed Parquet histogram.
            raise ValueError(
                "Untagged combined Coffea output cannot be used for Parquet"
            )
        return value
    if output_format != "parquet":
        raise ValueError("Coffea accumulation requires histograms and metadata")
    # Old parquet_histograms.py wrote a bare {variable: histogram} dictionary.
    if not all(hasattr(h, "axes") for h in value.values()):
        raise ValueError("Invalid legacy histogram dictionary")
    return {"histograms": value, "metadata": None, "_legacy": True}


def _accumulate_inputs(files, *, include_histograms):
    """Accumulate original Coffea metadata and, for Coffea, histograms."""
    result = None
    for path in files:
        source = load(str(path))
        if not isinstance(source, dict) or not isinstance(source.get("metadata"), dict):
            raise ValueError(f"Missing Coffea metadata: {path}")
        if "sumw" not in source["metadata"]:
            raise ValueError(f"Missing sumw in Coffea metadata: {path}")
        if include_histograms:
            if (
                not isinstance(source.get("histograms"), dict)
                or not source["histograms"]
            ):
                raise ValueError(f"Missing histograms in Coffea input: {path}")
            item = {"histograms": source["histograms"], "metadata": source["metadata"]}
        else:
            item = {"metadata": source["metadata"]}
        result = item if result is None else accumulate([result, item])
    if result is None:
        raise ValueError("No valid Coffea inputs")
    return result


def _finish_payload(entry, manifest):
    fmt = manifest["output_format"]
    if fmt == "coffea":
        result = _accumulate_inputs(entry["metadata_files"], include_histograms=True)
    else:
        # Import only in the Parquet worker path: Coffea production should not
        # require PyArrow to accumulate its histogram outputs.
        from analysis.postprocess.parquet_histograms import (
            fill_sample_from_manifest,
            merge_sample,
        )

        metadata_files = entry["metadata_files"]
        if not entry.get("skipmerging", manifest["skipmerging"]):
            entry = merge_sample(entry, manifest["output_dir"], manifest["batch_size"])
        histograms = fill_sample_from_manifest(
            entry,
            workflow=manifest["workflow"],
            year=manifest["year"],
            categories=manifest["categories"],
            batch_size=manifest["batch_size"],
        )
        result = _accumulate_inputs(metadata_files, include_histograms=False)
        result["histograms"] = histograms
    result["_dataset_postprocess"] = {
        "output_format": fmt,
        "workflow": manifest["workflow"],
        "year": manifest["year"],
        "skipshifts": manifest["skipshifts"],
        "version": 1,
    }
    if fmt == "parquet":
        result["_dataset_postprocess"]["empty_nominal_categories"] = sorted(
            category
            for category, inputs in entry["inputs"].items()
            if not inputs["nominal"]
        )
    return result


def _save_atomic(payload, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        save(payload, str(temporary))
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def worker(run_dir, index):
    """Unified worker for either input format."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    entry = manifest["entries"][index]
    result_dir = Path(manifest["result_dir"])
    target = result_dir / f"{entry['sample']}.coffea"
    status = run_dir / f"{index}.json"
    _atomic_json(status, {"sample": entry["sample"], "state": "running"})
    try:
        result = _finish_payload(entry, manifest)
        _save_atomic(result, target)
        _atomic_json(status, {"sample": entry["sample"], "state": "success"})
    except BaseException as exc:
        _atomic_json(
            status, {"sample": entry["sample"], "state": "failed", "error": repr(exc)}
        )
        raise


def _control_root(repo, workflow, year, label=""):
    root = Path(repo) / "condor" / "postprocess" / workflow
    if label:
        root = root / label
    return root / year


def _log_root(repo, workflow, year, label=""):
    root = Path(repo) / "condor" / "logs" / "postprocess" / workflow
    if label:
        root = root / label
    return root / year


def submit_jobs(manifest, label="", test=False):
    """Submit only selected datasets, without waiting for HTCondor."""
    if not manifest["entries"]:
        raise ValueError("No dataset entries to submit")
    repo = Path(__file__).resolve().parents[2]
    output_dir = Path(manifest["output_dir"])
    run_id = uuid.uuid4().hex
    run_dir = (
        _control_root(repo, manifest["workflow"], manifest["year"], label) / run_id
    )
    log_dir = _log_root(repo, manifest["workflow"], manifest["year"], label) / run_id
    result_dir = output_dir / "histograms"
    if test:
        result_dir = result_dir / ".tests" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    log_dir.mkdir(parents=True, exist_ok=False)
    result_dir.mkdir(parents=True, exist_ok=True)
    manifest = copy.deepcopy(manifest)
    manifest["result_dir"] = str(result_dir)
    _atomic_json(run_dir / "manifest.json", manifest)

    script = run_dir / "worker.sh"
    script.write_text(
        "#!/bin/bash -e\n"
        f"source {shlex.quote(LCG_SETUP)}\n"
        "export XRD_NETWORKSTACK=IPv4\n"
        "export XRD_RUNFORKHANDLER=1\n"
        "export OMP_NUM_THREADS=1\n"
        f"cd {shlex.quote(str(repo))}\n"
        "python3 -m analysis.postprocess.condor "
        f'--run-dir {shlex.quote(str(run_dir))} --index "$1"\n'
    )
    script.chmod(0o755)
    sub = run_dir / "postprocess.sub"
    sub.write_text(
        f"executable = {script}\n"
        "arguments = $(Process)\n"
        f"output = {log_dir}/$(Process).out\n"
        f"error = {log_dir}/$(Process).err\n"
        f"log = {log_dir}/cluster.log\n"
        "should_transfer_files = YES\n"
        "when_to_transfer_output = ON_EXIT\n"
        "use_x509userproxy = False\n"
        f"request_cpus = {REQUEST_CPUS}\n"
        f"request_memory = {REQUEST_MEMORY_MB}\n"
        f'+JobFlavour = "{JOB_FLAVOUR}"\n'
        f"queue {len(manifest['entries'])}\n"
    )
    logging.info(
        "Submitting %d %s dataset jobs to HTCondor...",
        len(manifest["entries"]),
        manifest["output_format"],
    )
    submitted = subprocess.run(
        ["condor_submit", "-terse", str(sub)],
        capture_output=True,
        text=True,
        check=False,
    )
    if submitted.returncode:
        raise RuntimeError(
            f"HTCondor submission failed (exit {submitted.returncode}):\n"
            f"Submit file: {sub}\nstdout:\n{submitted.stdout}\nstderr:\n{submitted.stderr}"
        )
    _atomic_json(
        run_dir / "submission.json",
        {
            "cluster": submitted.stdout.strip(),
            "result_dir": str(result_dir),
            "log_dir": str(log_dir),
        },
    )
    logging.info("Submitted HTCondor cluster: %s", submitted.stdout.strip())
    logging.info("AFS Condor control: %s", run_dir)
    logging.info("AFS Condor logs: %s", log_dir)
    logging.info("EOS histogram outputs: %s", result_dir)
    return run_dir


def _output_is_current(root, entry, manifest, *, merged_ok):
    """Check only EOS files; do not query HTCondor or manifest/status files."""
    sample = entry["sample"]
    fmt = manifest["output_format"]
    target = root / "histograms" / f"{sample}.coffea"
    if not merged_ok or not target.is_file():
        return None
    try:
        payload = _read_payload(
            target,
            fmt,
            manifest["workflow"],
            manifest["year"],
            manifest["skipshifts"],
        )
        inputs = list(map(Path, entry["metadata_files"]))
        if fmt == "parquet":
            empty_categories = sorted(
                category
                for category, files in entry["inputs"].items()
                if not files["nominal"]
            )
            recorded_empty = payload.get("_dataset_postprocess", {}).get(
                "empty_nominal_categories", []
            )
            if empty_categories != recorded_empty:
                raise ValueError("Empty nominal category configuration mismatch")
            inputs.extend(_merged_paths(root, entry, manifest["skipshifts"]))
            if payload.get("_legacy") and not manifest["skipshifts"]:
                # Old files have no record of which object-shifts were filled.
                raise ValueError("Legacy histogram has no shift provenance")
        target_time = target.stat().st_mtime_ns
        if any(path.stat().st_mtime_ns > target_time for path in inputs):
            raise ValueError("Output is older than its dataset inputs")
        return payload
    except Exception as exc:
        logging.warning("Invalid or outdated histogram %s: %s", sample, exc)
        return None


def _validate_outputs(manifest):
    """Return currently valid dataset outputs and datasets needing a merge."""
    root = Path(manifest["output_dir"])
    entries = manifest["entries"]
    outputs = {}
    bad_merged = set()
    counts = {"Nominal": [0, 0], "Shifted": [0, 0]}
    logging.info("Checking processed dataset outputs in EOS...")
    for i, entry in enumerate(entries, 1):
        sample = entry["sample"]
        if manifest["output_format"] == "parquet":
            for path in _merged_paths(root, entry, manifest["skipshifts"]):
                kind = (
                    "Nominal"
                    if path.relative_to(root).parts[0] == "nominal"
                    else "Shifted"
                )
                counts[kind][0] += 1
                category = path.parent.name
                category_inputs = entry["inputs"][category]
                sources = (
                    category_inputs["nominal"]
                    if kind == "Nominal"
                    else category_inputs["shifts"][path.parent.parent.name]
                )
                if _parquet_readable(path) and all(
                    Path(source).is_file()
                    and Path(source).stat().st_mtime_ns <= path.stat().st_mtime_ns
                    for source in sources
                ):
                    counts[kind][1] += 1
                else:
                    bad_merged.add(sample)
        payload = _output_is_current(
            root, entry, manifest, merged_ok=(sample not in bad_merged)
        )
        if payload is not None:
            outputs[sample] = payload
        if i % 10 == 0 or i == len(entries):
            logging.info("EOS checks: %d/%d datasets", i, len(entries))
    if manifest["output_format"] == "parquet":
        for kind, (total, valid) in counts.items():
            if total:
                logging.info(
                    "%s Parquets: %d/%d valid (%.1f%%)",
                    kind,
                    valid,
                    total,
                    100.0 * valid / total,
                )
            else:
                logging.info("%s Parquets: not required", kind)
    logging.info(
        "Histogram outputs: %d/%d valid (%.1f%%)",
        len(outputs),
        len(entries),
        100.0 * len(outputs) / max(1, len(entries)),
    )
    return outputs, bad_merged


def _merged_entry(entry, manifest):
    """Replace original chunk paths with canonical merged Parquet paths."""
    modified = copy.deepcopy(entry)
    root = Path(manifest["output_dir"])
    for category, inputs in modified["inputs"].items():
        if inputs["nominal"]:
            inputs["nominal"] = [
                str(root / "nominal" / category / f"{entry['sample']}.parquet")
            ]
        inputs["shifts"] = {
            name: [
                str(root / "shifts" / name / category / f"{entry['sample']}.parquet")
            ]
            for name in inputs["shifts"]
            if not manifest["skipshifts"]
        }
    modified["skipmerging"] = True
    return modified


def _load_legacy_metadata(entries, outputs):
    """One-time compatibility path for unwrapped Parquet histograms."""
    by_sample = {entry["sample"]: entry for entry in entries}
    legacy = [sample for sample, value in outputs.items() if value.get("_legacy")]
    if legacy:
        logging.warning(
            "Loading metadata locally for %d legacy Parquet histogram files. "
            "New workers include metadata in each dataset output.",
            len(legacy),
        )
        for sample in legacy:
            source = _accumulate_inputs(
                by_sample[sample]["metadata_files"],
                include_histograms=False,
            )
            outputs[sample]["metadata"] = source["metadata"]
            outputs[sample].pop("_legacy", None)
    return outputs


def process_dataset_outputs(
    grouped_outputs,
    output_dir,
    workflow,
    year,
    categories,
    *,
    output_format,
    label="",
    skipshifts=False,
    skipmerging=False,
    batch_size=50000,
    test=False,
):
    """Submit and validate HTCondor dataset-level histograms before physics postprocessing.

    For Parquet outputs, merge event-level files and fill histograms by dataset.
    For Coffea outputs, accumulate existing histograms by dataset.

    Return sample -> {histograms, metadata} for approved datasets, or None
    if histogram normalization and process grouping are declined or no usable
    outputs exist.

    Both input formats use asynchronous HTCondor jobs.
    Local Coffea accumulation is not handled by this function.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    manifest = build_manifest(
        grouped_outputs,
        output_dir,
        workflow,
        year,
        categories,
        output_format,
        skipshifts=skipshifts,
        batch_size=batch_size,
        skipmerging=skipmerging,
    )
    root = Path(manifest["output_dir"])
    entries = manifest["entries"]
    outputs, bad_merged = _validate_outputs(manifest)
    if test:
        selected = copy.deepcopy(entries[0])
        if output_format == "parquet":
            if skipmerging and selected["sample"] in bad_merged:
                raise ValueError("Cannot use --skipmerging with missing merged inputs")
            if selected["sample"] not in bad_merged:
                selected = _merged_entry(selected, manifest)
        logging.info("Submitting single test dataset: %s", selected["sample"])
        submit_jobs(dict(manifest, entries=[selected]), label=label, test=True)
        return None

    regenerate = False
    if output_format == "parquet":
        if bad_merged and skipmerging:
            logging.warning(
                "--skipmerging requested but %d datasets have invalid/missing merged inputs: %s",
                len(bad_merged),
                ", ".join(sorted(bad_merged)),
            )
        elif not bad_merged and not skipmerging and len(outputs) < len(entries):
            regenerate = _confirm(
                "All required merged Parquets are valid. Regenerate them?"
            )

    if regenerate:
        # Request regeneration of all samples, but keep the currently valid
        # outputs available if the user subsequently declines submission.
        pending = list(entries)
    else:
        pending = [entry for entry in entries if entry["sample"] not in outputs]

    cannot_submit = set(bad_merged) if skipmerging else set()
    work_items = [entry for entry in pending if entry["sample"] not in cannot_submit]
    needs_merging = sum(
        output_format == "parquet" and (regenerate or entry["sample"] in bad_merged)
        for entry in work_items
    )
    submitted_samples = set()
    replaced_mtimes = {}
    if pending:
        logging.info("Datasets requiring processing: %d", len(pending))

        if output_format == "parquet":
            logging.info("Datasets requiring Parquet merging: %d", needs_merging)
        if cannot_submit:
            logging.warning(
                "Cannot submit %d datasets until merged inputs are repaired.",
                len(cannot_submit.intersection(e["sample"] for e in pending)),
            )
        if work_items:
            logging.info(
                "HTCondor queue status is not checked. "
                "Pending datasets are identified exclusively from EOS outputs."
            )

            if _confirm(
                f"Submit HTCondor jobs for {len(work_items)} pending dataset(s)?"
            ):
                submitted_entries = []
                for entry in work_items:
                    if output_format == "parquet" and not (
                        regenerate or entry["sample"] in bad_merged
                    ):
                        submitted_entries.append(_merged_entry(entry, manifest))
                    else:
                        modified = copy.deepcopy(entry)
                        modified["skipmerging"] = False
                        submitted_entries.append(modified)
                # Record prior timestamps to distinguish results of this
                # submission from old files when regeneration was requested.
                for entry in submitted_entries:
                    sample = entry["sample"]
                    path = root / "histograms" / f"{sample}.coffea"
                    replaced_mtimes[sample] = (
                        path.stat().st_mtime_ns if path.is_file() else -1
                    )
                submit_jobs(dict(manifest, entries=submitted_entries), label=label)
                submitted_samples = {entry["sample"] for entry in submitted_entries}
            else:
                logging.info("HTCondor submission cancelled.")

    # Validate dataset histogram outputs in EOS, including immediately completed jobs.
    # No scheduler, worker status or previous-run manifest is consulted.
    logging.info("Validating processed dataset histograms in EOS...")
    outputs, _ = _validate_outputs(manifest)
    for sample in submitted_samples:
        path = root / "histograms" / f"{sample}.coffea"
        if sample in outputs and path.stat().st_mtime_ns <= replaced_mtimes[sample]:
            # A previously valid histogram must not be used while its
            # replacement is being generated in HTCondor.
            outputs.pop(sample)
    logging.info("=" * 72)
    logging.info("Dataset histogram availability")
    logging.info("=" * 72)
    logging.info(
        "Histogram outputs available: %d/%d datasets", len(outputs), len(entries)
    )
    missing = sorted({entry["sample"] for entry in entries} - set(outputs))
    for sample in missing:
        logging.warning("Missing or invalid dataset histogram: %s", sample)
    if not outputs:
        logging.warning(
            "No valid dataset histograms available for "
            "normalization and process grouping."
        )
        return None

    label_text = (
        f"all {len(entries)} datasets"
        if not missing
        else f"{len(outputs)} of {len(entries)} datasets ({len(missing)} missing)"
    )

    if not _confirm(
        f"Continue with histogram normalization and process grouping "
        f"using {label_text}?"
    ):
        logging.info("Histogram normalization and process grouping cancelled.")
        return None

    outputs = _load_legacy_metadata(entries, outputs)
    logging.info(
        "Proceeding with histogram normalization and process grouping "
        "for %d datasets.",
        len(outputs),
    )
    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description="Internal unified HTCondor postprocessing worker"
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--index", required=True, type=int)
    options = parser.parse_args()
    worker(options.run_dir, options.index)
