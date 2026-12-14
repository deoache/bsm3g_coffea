"""Memory-bounded parquet -> histograms conversion, one dataset per invocation.

Reads merged dataset Parquets in Arrow batches, without a dataset-wide DataFrame.
The resulting histogram dictionary is unscaled: luminosity*xsec/sumw is applied
exactly once by run_postprocess.py using the original Coffea metadata.
"""

import logging
import uuid
import pyarrow as pa
from analysis.postprocess.utils import concat_tables_schema_safe
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow.parquet as pq

from analysis.filesets.utils import get_dataset_config
from analysis.histograms.hist_builder import HistBuilder
from analysis.histograms.hist_filler import get_variable_array, get_weight_array
from analysis.workflows.config import WorkflowConfigBuilder


def _weight_columns(names):
    """The variation columns store TOTAL alternative event weights (not SFs)."""
    nominal_parts = [
        n
        for n in names
        if n.startswith("weight")
        and "nominal" not in n
        and not n.endswith(("Up", "Down"))
    ]
    variations = [
        f"{name}{direction}"
        for name in nominal_parts
        for direction in ("Up", "Down")
        if f"{name}{direction}" in names
    ]
    return nominal_parts, variations


def _get_weights(records, is_mc, *, shifted=False):
    names = ak.fields(records)
    n = len(records)
    if "weight_nominal" in names:
        weights = ak.to_numpy(records["weight_nominal"]).astype(np.float64)
    elif not is_mc:
        weights = np.ones(n, dtype=np.float64)
    elif shifted:
        raise ValueError("MC object-shift parquet has no weight_nominal")
    else:
        parts, _ = _weight_columns(names)
        if not parts:
            raise ValueError("MC nominal parquet has no event weight columns")
        weights = np.ones(n, dtype=np.float64)
        for name in parts:
            weights *= ak.to_numpy(records[name]).astype(np.float64)
    if not np.all(np.isfinite(weights)):
        raise ValueError("Non-finite nominal event weights")
    return weights


def _fill_batch(histograms, histogram_config, records, category, is_mc, shift):
    """Prepare each kinematic variable once, and reuse it for all weight shifts."""
    names = set(ak.fields(records))
    variables = list(histogram_config.axes)
    missing = [v for v in variables if v not in names]
    if missing:
        raise ValueError(f"Missing histogram variable(s) in Parquet: {missing}")

    weights = _get_weights(records, is_mc, shifted=(shift != "nominal"))
    _, varied_columns = _weight_columns(names)
    variations = [(shift, weights)]
    if shift == "nominal" and is_mc and histogram_config.add_syst_axis:
        for column in varied_columns:
            w = ak.to_numpy(records[column]).astype(np.float64)
            if not np.all(np.isfinite(w)):
                raise ValueError(f"Non-finite weights in {column}")
            variations.append((column.removeprefix("weight_"), w))

    variables_map = {name: records[name] for name in variables}
    for variable, histogram in histograms.items():
        values = get_variable_array(
            histogram, histogram_config, variable, variables_map, True
        )
        for variation, current_weights in variations:
            kwargs = {variable: values}
            if len(histogram_config.categories) > 1:
                kwargs["category"] = category
            if histogram_config.add_syst_axis:
                kwargs["variation"] = variation
            if histogram_config.add_weight:
                kwargs["weight"] = get_weight_array(
                    variable, variables_map, current_weights
                )
            histogram.fill(**kwargs)


def _consume_file(
    path, histograms, histogram_config, category, is_mc, shift, batch_size
):
    reader = pq.ParquetFile(str(path))
    names = set(reader.schema_arrow.names)
    variables = list(histogram_config.axes)
    required = set(variables)
    if is_mc:
        required.update(n for n in names if n.startswith("weight"))
    elif "weight_nominal" in names:
        required.add("weight_nominal")
    missing = required.difference(names)
    if missing:
        raise ValueError(f"{path}: missing required columns {sorted(missing)}")
    if is_mc and "weight_nominal" not in names and shift != "nominal":
        raise ValueError(f"{path}: MC shifted file missing weight_nominal")
    nrows = 0
    for batch in reader.iter_batches(
        batch_size=batch_size, columns=sorted(required), use_threads=False
    ):
        if not batch.num_rows:
            continue
        records = ak.from_arrow(batch)
        _fill_batch(histograms, histogram_config, records, category, is_mc, shift)
        nrows += batch.num_rows
    return nrows


def fill_sample_from_manifest(entry, *, workflow, year, categories, batch_size=50000):
    """Return a fully populated (but UNNORMALIZED) histogram dictionary."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    dataset = entry["sample"]
    config = get_dataset_config(year)
    if dataset not in config:
        raise ValueError(f"Unknown dataset in {year}: {dataset}")
    is_mc = config[dataset]["era"] == "MC"
    workflow_config = WorkflowConfigBuilder(workflow=workflow).build_workflow_config()
    hc = workflow_config.histogram_config
    # The new implementation has the same individual layout forced in utils.py.
    histograms = HistBuilder(workflow_config).build_individual_histogram()
    previous_layout = hc.layout
    hc.layout = "individual"
    try:
        for category in categories:
            inputs = entry["inputs"].get(category, {})
            nominal_files = inputs.get("nominal", [])
            if not nominal_files:
                logging.warning(
                    "%s %s nominal: no inputs; leaving nominal empty", dataset, category
                )
            for path in nominal_files:
                nrows = _consume_file(
                    Path(path), histograms, hc, category, is_mc, "nominal", batch_size
                )
                logging.info("%s %s nominal: %s rows", dataset, category, nrows)
            if is_mc:
                for shift, paths in sorted(inputs.get("shifts", {}).items()):
                    for path in paths:
                        nrows = _consume_file(
                            Path(path),
                            histograms,
                            hc,
                            category,
                            is_mc,
                            shift,
                            batch_size,
                        )
                        logging.info(
                            "%s %s %s: %s rows", dataset, category, shift, nrows
                        )
    finally:
        hc.layout = previous_layout
    return histograms


def merge_incremental(paths, target, batch_size):
    """Use the original schema reconciliation on empty tables, then stream rows."""
    paths = sorted(paths)
    if not paths:
        raise ValueError(f"No inputs for {target}")
    schemas = [pq.ParquetFile(path).schema_arrow for path in paths]
    schema = concat_tables_schema_safe(
        [pa.Table.from_batches([], schema=s) for s in schemas]
    ).schema
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    rows = 0
    try:
        with pq.ParquetWriter(tmp, schema) as writer:
            for path in paths:
                for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
                    table = pa.Table.from_batches([batch])
                    arrays = [
                        (
                            table[f.name].cast(f.type)
                            if f.name in table.column_names
                            else pa.nulls(len(table), type=f.type)
                        )
                        for f in schema
                    ]
                    writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
                    rows += len(table)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    logging.info("Merged %d rows into %s", rows, target)


def merge_sample(entry, output_dir, batch_size):
    """Preserve the original nominal/category and shifts/shift/category layout."""
    root = Path(output_dir)
    sample = entry["sample"]
    merged = {}
    for category, inputs in entry["inputs"].items():
        target = root / "nominal" / category / f"{sample}.parquet"
        nominal = []
        if inputs["nominal"]:
            merge_incremental(inputs["nominal"], target, batch_size)
            nominal = [str(target)]
        shifts = {}
        for shift, paths in inputs["shifts"].items():
            target_shift = root / "shifts" / shift / category / f"{sample}.parquet"
            merge_incremental(paths, target_shift, batch_size)
            shifts[shift] = [str(target_shift)]
        merged[category] = {"nominal": nominal, "shifts": shifts}
    return {"sample": sample, "inputs": merged}
