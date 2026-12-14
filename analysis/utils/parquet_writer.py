import os
import time
import json
import shutil
import pathlib
import tempfile
import logging
import awkward as ak
import pyarrow as pa
import pyarrow.parquet as pq

from typing import List, Optional
from analysis.filesets.utils import get_dataset_config


def _fix_null(typ):
    """
    Replace Arrow null types with concrete nullable types,
    preserving the original structure of nested arrays.
    """

    if pa.types.is_null(typ):
        return pa.float64()

    if pa.types.is_list(typ):
        return pa.list_(
            pa.field(
                "item",
                _fix_null(typ.value_type),
                nullable=True,
            )
        )

    if pa.types.is_large_list(typ):
        return pa.large_list(
            pa.field(
                "item",
                _fix_null(typ.value_type),
                nullable=True,
            )
        )

    if pa.types.is_fixed_size_list(typ):
        return pa.list_(
            pa.field(
                "item",
                _fix_null(typ.value_type),
                nullable=True,
            ),
            list_size=typ.list_size,
        )

    return typ


def _fix_option_in_list(array):
    """
    Replace missing event-level collections with empty lists
    without discarding any existing objects.

    Scalar missing values and missing values inside collections
    are preserved.

    Unlike ak.firsts(), this operation does not reduce the
    multiplicity of existing object collections.
    """

    if array.ndim == 2:
        if ak.any(ak.is_none(array, axis=0)):
            array = ak.fill_none(array, [], axis=0)

    return array


def _xrd_copy(
    local_file: str,
    destination: str,
    attempts: int = 4,
):
    """
    Copy a local file to an XRootD destination with retries.

    Retries help handle transient transfer failures and race
    conditions when multiple workers attempt to create the
    same remote directory simultaneously.
    """

    try:
        import XRootD.client

    except ImportError as err:
        raise ImportError(
            "Install XRootD python bindings with: " "conda install -c conda-forge xroot"
        ) from err

    if attempts < 1:
        raise ValueError("attempts must be at least 1")

    last_error = None

    for attempt in range(attempts):

        copyproc = None

        try:
            copyproc = XRootD.client.CopyProcess()

            copyproc.add_job(
                local_file,
                destination,
                force=True,
            )

            copyproc.prepare()

            status, _ = copyproc.run()

            if status.status == 0:
                return

            last_error = RuntimeError(status.message)

        except Exception as err:
            last_error = err

        finally:
            if copyproc is not None:
                del copyproc

        logging.warning(
            f"XRootD transfer failed "
            f"(attempt {attempt + 1}/{attempts}): "
            f"{destination}: {last_error}"
        )

        # Incremental delay between transfer attempts.
        if attempt < attempts - 1:
            time.sleep(2 * (attempt + 1))

    raise RuntimeError(
        f"Failed to transfer {local_file} to {destination} "
        f"after {attempts} attempts"
    ) from last_error


def _get_destination(
    location: str,
    fname: str,
    subdirs: Optional[List[str]] = None,
):
    """
    Build the final destination path for local or XRootD output.
    """

    subdirs = subdirs or []

    if location.startswith("root://"):
        return "/".join([location.rstrip("/"), *subdirs, fname])

    return os.path.join(location, *subdirs, fname)


def _transfer_file(
    local_file: str,
    destination: str,
):
    """
    Transfer a temporary local file to its final destination.

    Supports both local filesystems and XRootD endpoints.
    """

    if destination.startswith("root://"):

        _xrd_copy(
            local_file=local_file,
            destination=destination,
        )

    else:

        destination_path = pathlib.Path(destination)

        destination_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        shutil.copy(local_file, destination_path)

        if not destination_path.is_file():
            raise IOError(f"Output file was not created: {destination}")


def dump_pa_table(
    arrays: dict,
    fname: str,
    location: str,
    subdirs: Optional[List[str]] = None,
    extra_metadata: Optional[dict] = None,
):
    """
    Save event-level variables to a parquet file.

    Preserve the original structure of all variables, including:
        - Scalar event-level quantities.
        - Regular multidimensional arrays.
        - Jagged object collections.
        - Missing scalar values.
        - Missing values inside collections.
        - Empty collections.

    Missing event-level collections are represented as empty lists.

    Each row in the output parquet corresponds to one event.
    """

    if not arrays:
        return

    # Define the final output location.
    destination = _get_destination(
        location=location,
        fname=fname,
        subdirs=subdirs,
    )

    # Convert variables to Arrow arrays without reducing
    # their dimensionality.
    out = {}

    for variable, array in arrays.items():

        try:
            # Convert NumPy arrays and other supported array-like
            # objects to Awkward Arrays.
            if not isinstance(array, ak.Array):
                array = ak.Array(array)

            # Handle missing event-level collections without
            # discarding any existing objects.
            array = _fix_option_in_list(array)

            # Convert to native Arrow types, preserving scalar,
            # regular and jagged structures.
            out[variable] = ak.to_arrow(
                array,
                extensionarray=False,
            )

        except Exception as err:

            raise RuntimeError(
                f"Failed to convert variable '{variable}' " f"to an Arrow array"
            ) from err

    # Build the event-level Arrow table.
    table = pa.Table.from_pydict(out)

    # Skip empty tables before creating temporary files.
    if table.num_rows == 0:
        return

    # Replace null types with concrete nullable types.
    # Preserve the original schema metadata.
    new_schema = pa.schema(
        [
            pa.field(
                field.name,
                _fix_null(field.type),
                nullable=True,
            )
            for field in table.schema
        ],
        metadata=table.schema.metadata,
    )

    table = table.cast(new_schema)

    # Attach additional metadata after casting the schema.
    if extra_metadata:

        existing = dict(table.schema.metadata or {})

        for key, value in extra_metadata.items():

            key = key.encode() if isinstance(key, str) else key

            value = value.encode() if isinstance(value, str) else value

            existing[key] = value

        table = table.replace_schema_metadata(existing)

    # Stage the parquet in a private temporary directory.
    #
    # This avoids filename collisions between Coffea workers
    # and HTCondor jobs running from a shared checkout.
    #
    # TemporaryDirectory automatically removes the temporary
    # file and directory, even if an exception occurs.
    with tempfile.TemporaryDirectory(prefix="pqstage_") as tmpdir:

        local_file = os.path.join(tmpdir, fname)

        # Write the local parquet file.
        pq.write_table(table, local_file)

        # Transfer the parquet to its final destination.
        _transfer_file(
            local_file=local_file,
            destination=destination,
        )


# Function adapted from HiggsDNA
# https://gitlab.cern.ch/HiggsDNA-project/HiggsDNA/-/blob/master/higgs_dna/utils/dumping_utils.py
def dump_ak_array(
    akarr: ak.Array,
    fname: str,
    location: str,
    subdirs: Optional[List[str]] = None,
) -> None:
    """
    Dump an Awkward Array to disk.

    Uses an independent temporary directory and supports both
    local and XRootD destinations.
    """

    # Define the final output location.
    destination = _get_destination(
        location=location,
        fname=fname,
        subdirs=subdirs,
    )

    # Stage the parquet in a private temporary directory.
    with tempfile.TemporaryDirectory(prefix="pqstage_") as tmpdir:

        local_file = os.path.join(tmpdir, fname)

        # Preserve the original Awkward structure.
        ak.to_parquet(
            ak.fill_none(akarr, [], axis=0),
            local_file,
        )

        # Transfer the parquet to its final destination.
        _transfer_file(
            local_file=local_file,
            destination=destination,
        )


def dump_parquet(
    events,
    weights_container,
    variables_map,
    workflow,
    year,
    category,
    output_location,
    shift,
):
    """
    Save event-level variables and weights for nominal events
    or a given object systematic variation.
    """

    is_mc = hasattr(events, "genWeight")
    dataset = events.metadata["dataset"]

    if shift is None:

        # Nominal:
        # Store the complete weight set, including the nominal
        # weight, individual corrections and weight variations.
        if is_mc:

            variations = [
                "nominal",
                *weights_container.variations,
            ]

            for variation in variations:

                if variation == "nominal":

                    variables_map["weight_nominal"] = weights_container.weight()

                    for partial_weight in weights_container.weightStatistics:

                        variables_map[f"weight_{partial_weight}"] = (
                            weights_container.partial_weight(include=[partial_weight])
                        )

                else:

                    variables_map[f"weight_{variation}"] = weights_container.weight(
                        modifier=variation
                    )

        subdirs = [
            workflow,
            year,
            dataset,
            category,
        ]

    else:

        # Object systematic variation:
        # Kinematics already reflect the corresponding shift.
        #
        # Only the nominal event weight is stored because
        # weight variations are not crossed with object shifts.
        if is_mc:

            variables_map["weight_nominal"] = weights_container.weight()

        subdirs = [
            workflow,
            year,
            dataset,
            category,
            shift,
        ]

    # Attach per-shard normalization metadata.
    extra_metadata = None

    if is_mc:

        dataset_config = get_dataset_config(year)
        dataset_name = dataset
        if dataset_name not in dataset_config:
            dataset_name = dataset.rsplit("_", 1)[0]
        dataset_info = dataset_config.get(dataset_name, {})

        extra_metadata = {
            "sumw": str(float(ak.sum(events.genWeight))),
            "xsec": str(dataset_info.get("xsec", "")),
            "era": str(dataset_info.get("era", "")),
        }

    if workflow == "hplusc":
        extra_metadata = dict(extra_metadata or {})
        extra_metadata["production_schema_version"] = "2"
        extra_metadata["lhe_scale_version"] = "2"
        extra_metadata["git_commit"] = os.environ.get("ANALYSIS_GIT_COMMIT", "unknown")

    # Preserve the original partition-based filename.
    #
    # This is particularly important for the k-fold MVA,
    # where the fold assignment depends on the original
    # parquet chunk basename.
    fname = (
        events.attrs["@events_factory"]._partition_key.replace("/", "_") + ".parquet"
    )

    # Write the event-level parquet.
    dump_pa_table(
        arrays=variables_map,
        fname=fname,
        location=output_location,
        subdirs=subdirs,
        extra_metadata=extra_metadata,
    )


def dump_sumw_json(
    sumw: float,
    dataset: str,
    fname: str,
    location: str,
    subdirs: Optional[List[str]] = None,
    extra: Optional[dict] = None,
):
    """
    Persist the pre-selection sum of genWeight for one processed chunk.

    Written unconditionally (even when zero events survive the analysis
    selection) so that downstream xs*lumi normalization can divide by the
    true full-sample sum of weights rather than a post-selection subset.

    extra: additional pre-selection sums stored next to "sumw" (added
    2026-09-27 for the 3FS/4FS stitching: sumw split by number of GEN
    c-jets, nominal and per LHE scale variation -- see base.py).
    """
    subdirs = subdirs or []
    xrd_prefix = "root://"
    xrootd = False
    if xrd_prefix in location:
        try:
            import XRootD
            import XRootD.client

            xrootd = True
        except ImportError as err:
            raise ImportError(
                "Install XRootD python bindings with: conda install -c conda-forge xroot"
            ) from err
    # stage in a private temp dir, not the cwd: condor jobs run from the shared
    # checkout, and 2024/2025 jobs on the same input file produce the same fname
    local_file = os.path.join(tempfile.mkdtemp(prefix="pqstage_"), fname)
    merged_subdirs = "/".join(subdirs) if xrootd else os.path.sep.join(subdirs)
    destination = (
        location + merged_subdirs + f"/{fname}"
        if xrootd
        else os.path.join(location, os.path.join(merged_subdirs, fname))
    )
    with open(local_file, "w") as f:
        json.dump({"dataset": dataset, "sumw": float(sumw), **(extra or {})}, f)
    if xrootd:
        _xrd_copy(local_file, destination)
    else:
        dirname = os.path.dirname(destination)
        pathlib.Path(dirname).mkdir(parents=True, exist_ok=True)
        shutil.copy(local_file, destination)
        assert os.path.isfile(destination)
    pathlib.Path(local_file).unlink()
    os.rmdir(os.path.dirname(local_file))
