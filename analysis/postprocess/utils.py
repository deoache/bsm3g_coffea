import os
import glob
import hist
import pickle
import logging
import numpy as np
import pandas as pd
from coffea.processor import accumulate

import awkward as ak
import copy
from pathlib import Path
from analysis.filesets.utils import get_dataset_config
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import pyarrow.parquet as pq
import pyarrow as pa
import pyarrow.types as pat
from analysis.workflows.config import WorkflowConfigBuilder
from multiprocessing import get_context
from analysis.histograms import HistBuilder, fill_histogram


def setup_logger(output_dir):
    """Set up the logger to log to a file in the specified output directory."""
    output_file_path = os.path.join(output_dir, "output.txt")
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.FileHandler(output_file_path), logging.StreamHandler()],
    )


def open_output(fname: str) -> dict:
    with open(fname, "rb") as f:
        output = pickle.load(f)
    return output


def print_header(text):
    logging.info("-" * 90)
    logging.info(text)
    logging.info("-" * 90)


def divide_by_binwidth(histogram):
    bin_width = histogram.axes.edges[0][1:] - histogram.axes.edges[0][:-1]
    return histogram / bin_width


def clear_output_directory(output_dir, ext):
    """Delete all result files in the output directory with extension 'ext'"""
    files = glob.glob(os.path.join(output_dir, f"*.{ext}"))
    for file in files:
        os.remove(file)


def combine_event_tables(df1, df2, blind):
    df1 = df1.sort_index()
    df2 = df2.sort_index()
    assert all(df1.index == df2.index), "index does not match!"
    combined = pd.DataFrame(index=df1.index)
    combined["events"] = df1["events"] + df2["events"]
    combined["stat err"] = np.sqrt(df1["stat err"] ** 2 + df2["stat err"] ** 2)
    combined["syst err up"] = np.sqrt(df1["syst err up"] ** 2 + df2["syst err up"] ** 2)
    combined["syst err down"] = np.sqrt(
        df1["syst err down"] ** 2 + df2["syst err down"] ** 2
    )
    total_bkg = combined.loc["Total background", "events"]
    if not blind:
        data = combined.loc["Data", "events"]
        combined.loc[
            "Data/Total background",
            ["events", "stat err", "syst err up", "syst err down"],
        ] = [
            data / total_bkg,
            np.nan,
            np.nan,
            np.nan,
        ]
    return combined


def combine_cutflows(df1, df2):
    if not df1.index.equals(df2.index):
        raise ValueError("Los índices (etiquetas de cortes) no coinciden.")
    combined = df1.add(df2, fill_value=0)
    return combined


def df_to_latex_asymmetric(df, table_title="Events"):
    output = rf"""\begin{{table}}[h!]
\centering
\begin{{tabular}}{{@{{}} l c @{{}}}}
\hline
 & \textbf{{{table_title}}} \\
\hline
"""

    for label, row in df.iterrows():
        events = row["events"]
        stat_err = row.get("stat err", None)
        syst_err_up = row.get("syst err up", None)
        syst_err_down = row.get("syst err down", None)

        events_f = f"{float(events):.2f}"
        stat_err_f = f"{float(stat_err):.2f}" if pd.notna(stat_err) else "nan"
        syst_err_up_f = f"{float(syst_err_up):.2f}" if pd.notna(syst_err_up) else "nan"
        syst_err_down_f = (
            f"{float(syst_err_down):.2f}" if pd.notna(syst_err_down) else "nan"
        )

        if label not in ["Data", "Total background", "Data/Total background"]:
            output += (
                f"{label} & $\\displaystyle {events_f} \\pm {stat_err_f}"
                f"^{{\\scriptstyle +{syst_err_up_f}}}_{{\\scriptstyle -{syst_err_down_f}}}$\\\\\n"
            )

    # Total background
    bg = df.loc["Total background"]
    output += (
        f"Total Background & $\\displaystyle {bg['events']:.2f} \\pm {bg['stat err']:.2f}"
        f"^{{\\scriptstyle +{bg['syst err up']:.2f}}}_{{\\scriptstyle -{bg['syst err down']:.2f}}}$ \\\\\n"
    )

    # Data
    output += f"Data & ${float(df.loc['Data']['events']):.0f}$ \\\\\n"

    output += r"\hline" + "\n"

    # Ratio
    ratio = df.loc["Data"]["events"] / df.loc["Total background"]["events"]
    output += f"Data/Total Background & ${ratio:.2f}$ \\\\\n"

    output += r"""\hline
\end{tabular}
\end{table}"""
    return output


def df_to_latex_average(df, table_title="Events"):
    output = rf"""\begin{{table}}[h!]
\centering
\begin{{tabular}}{{@{{}} l c @{{}}}}
\hline
 & \textbf{{{table_title}}} \\
\hline
"""

    for label, row in df.iterrows():
        events = row["events"]
        stat_err = row.get("stat err", None)
        syst_err_up = row.get("syst err up", None)
        syst_err_down = row.get("syst err down", None)

        events_f = f"{float(events):.2f}"
        stat_err_f = f"{float(stat_err):.2f}" if pd.notna(stat_err) else "nan"
        if pd.notna(syst_err_up) and pd.notna(syst_err_down):
            syst_avg = (syst_err_up + syst_err_down) / 2
            syst_err_f = f"{syst_avg:.2f}"
        else:
            syst_err_f = "nan"

        if label not in ["Data", "Total background", "Data/Total background"]:
            output += (
                f"{label} & ${events_f} \\pm {stat_err_f} \\pm {syst_err_f} \\ $\\\\\n"
            )

    # Total background
    bg = df.loc["Total background"]
    syst_avg_bg = (bg["syst err up"] + bg["syst err down"]) / 2
    output += (
        f"Total Background & ${bg['events']:.2f} \\pm {bg['stat err']:.2f} \\ "
        f"\\pm {syst_avg_bg:.2f} \\$ \\\\\n"
    )

    # Data
    output += f"Data & ${float(df.loc['Data']['events']):.0f}$ \\\\\n"

    output += r"\hline" + "\n"

    # Ratio
    ratio = df.loc["Data"]["events"] / df.loc["Total background"]["events"]
    output += f"Data/Total Background & ${ratio:.2f}$ \\\\\n"

    output += r"""\hline
\end{tabular}
\end{table}"""
    return output


def get_variations_keys(processed_histograms: dict):
    variations = {}
    for process, histogram_dict in processed_histograms.items():
        if process == "Data":
            continue
        for feature in histogram_dict:
            helper_histogram = histogram_dict[feature]
            variations = [
                var for var in helper_histogram.axes["variation"] if var != "nominal"
            ]
            break
        break
    variations = list(
        set([var.replace("Up", "").replace("Down", "") for var in variations])
    )
    return variations


def uncertainty_table(processed_histograms, workflow):
    to_accumulate = []
    for process in processed_histograms:
        if process != "Data":
            to_accumulate.append(processed_histograms[process])
    helper_histo = accumulate(to_accumulate)
    if workflow in ["2b1e", "1b1e1mu", "1b1e"]:
        var = "electron_met_mass"
    elif workflow in ["2b1mu", "1b1mu1e", "1b1mu"]:
        var = "muon_met_mass"
    helper_histo = helper_histo["mass"].project(var, "variation")

    # get histogram per variation
    variation_hists = {}
    for variation in helper_histo.axes["variation"]:
        if variation == "nominal":
            nominal = helper_histo[{"variation": variation}]
        else:
            variation_hists[variation] = helper_histo[{"variation": variation}]

    # get variations names
    variations_keys = []
    for variation in variation_hists:
        if variation == "nominal":
            continue
        # get variation key
        variation_key = variation.replace("Up", "").replace("Down", "")
        if variation_key not in variations_keys:
            variations_keys.append(variation_key)

    variation_impact = {}
    nom = nominal.values()
    for variation in variations_keys:
        # up/down yields by bin
        varup = variation_hists[f"{variation}Up"].values()
        vardown = variation_hists[f"{variation}Down"].values()
        # concatenate σxup−nominal, σxdown−nominal, and 0
        up_and_down = np.stack([varup - nom, vardown - nom, np.zeros_like(nom)], axis=0)
        # max(σxup−nominal, σxdown−nominal, 0.) / nominal
        max_up_and_down = np.max(up_and_down, axis=0) / (nom + 1e-5)
        # min(σxup−nominal,σ xdown−nominal,0.) / nominal
        min_up_and_down = np.min(up_and_down, axis=0) / (nom + 1e-5)
        # integate over all bins
        variation_impact[variation] = [
            np.sqrt(np.sum(max_up_and_down**2)),
            np.sqrt(np.sum(min_up_and_down**2)),
        ]

    syst_df = pd.DataFrame(variation_impact).T * 100
    syst_df = syst_df.rename({0: "Up", 1: "Down"}, axis=1)
    return syst_df


def build_systematic_summary(processed_histograms, workflow="1b1mu"):
    """Compute systematic uncertainties for all processes and build a summary table"""
    summary_dict = {}

    for process_name, process_hist in processed_histograms.items():
        if process_name == "Data":
            continue

        if workflow in ["2b1e", "1b1e1mu", "1b1e"]:
            mass_variable = "electron_met_mass"
        elif workflow in ["2b1mu", "1b1mu1e", "1b1mu"]:
            mass_variable = "muon_met_mass"
        else:
            raise ValueError(f"Unknown workflow: {workflow}")

        # Project the histogram onto the transverse mass variable and variation axis
        projected_hist = process_hist["mass"].project(mass_variable, "variation")

        # Separate nominal and systematic variations
        variation_histograms = {}
        for variation_label in projected_hist.axes["variation"]:
            if variation_label == "nominal":
                nominal_hist = projected_hist[{"variation": variation_label}]
            else:
                variation_histograms[variation_label] = projected_hist[
                    {"variation": variation_label}
                ]

        # Collect systematic names (without Up/Down)
        systematic_names = []
        for variation_label in variation_histograms:
            sys_name = variation_label.replace("Up", "").replace("Down", "")
            if sys_name not in systematic_names:
                systematic_names.append(sys_name)

        # Compute relative Up/Down uncertainties
        nominal_values = nominal_hist.values()
        systematic_scales = {}
        for sys_name in systematic_names:
            values_up = variation_histograms[f"{sys_name}Up"].values()
            values_down = variation_histograms[f"{sys_name}Down"].values()

            # Compute deviations relative to nominal
            diffs = np.stack(
                [
                    values_up - nominal_values,
                    values_down - nominal_values,
                    np.zeros_like(nominal_values),
                ],
                axis=0,
            )

            max_dev = np.max(diffs, axis=0) / (nominal_values + 1e-5)
            min_dev = np.min(diffs, axis=0) / (nominal_values + 1e-5)

            # Quadrature sum across bins
            unc_up = np.sqrt(np.sum(max_dev**2))
            unc_down = np.sqrt(np.sum(min_dev**2))

            # Scale factor = 1 + max(%)/100
            scale_factor = 1 + max(unc_up, unc_down)
            systematic_scales[sys_name] = scale_factor

        summary_dict[process_name] = pd.Series(systematic_scales)

    # Build final DataFrame with systematics as rows, processes as columns
    summary_table = pd.DataFrame(summary_dict).fillna(1.0)

    return summary_table


def get_process_dict(output_dir, year, categories):
    dataset_config = get_dataset_config(year)

    process_dict = defaultdict(list)

    folders = glob.glob(str(output_dir / "*"))
    for folder in folders:
        folder_path = Path(folder)
        name = folder_path.name
        for category in categories:
            if name == category:
                continue
            if category not in process_dict:
                process_dict[category] = {}

            folder_content = glob.glob(f"{folder_path}/*")

            # case where there are multiple partitions and the folder includes only .coffea files
            if any(".coffea" in f for f in folder_content) and not any(
                category in f for f in folder_content
            ):
                if name not in process_dict[category]:
                    process_dict[category][name] = []
            # case where there is only one partition and the main folder includes both the .coffea file and the category folder
            elif any(".coffea" in f for f in folder_content) and any(
                category in f for f in folder_content
            ):
                for f in folder_content:
                    if category in f:
                        if name not in process_dict[category]:
                            process_dict[category][name] = [str(folder_path)]
            # case where there's only the category folder
            else:
                actual_name = name.rsplit("_", 1)[0]
                if actual_name in process_dict[category]:
                    process_dict[category][actual_name].append(str(folder_path))

    return dict(process_dict)


def concat_tables_schema_safe(tables):
    """pa.concat_tables(tables, promote=True) unions schemas (a column missing from some
    tables gets filled null) but does NOT reconcile a column present in multiple tables
    with genuinely different types -- confirmed real 2026-08-14: `nSV` is stored as
    int64 in some chunk files and double (float) in others, a type drift (not just a
    missing-column drift) that raises `ArrowInvalid: Unable to merge: Field nSV has
    incompatible types`. Cast any such numeric-vs-numeric mismatch to float64 (lossless
    for realistic count-like values) before the union concat. A non-numeric type clash
    is a more serious, not-safe-to-silently-resolve problem -- left to raise rather than
    guessed at. Shared by merge_parquets() (within-partition) and
    postprocessor.py::fill_histograms_from_parquets() (across-partition) -- both hit
    this independently, keep them using the same helper rather than drifting.
    """
    col_types = {}
    for t in tables:
        for name, typ in zip(t.schema.names, t.schema.types):
            col_types.setdefault(name, set()).add(typ)
    to_cast = {
        name: pa.float64()
        for name, types in col_types.items()
        if len(types) > 1
        and all(pat.is_integer(ty) or pat.is_floating(ty) for ty in types)
    }
    # 2026-11-06: jagged columns (e.g. z_pt) are written as list<double> in some chunk files and
    # large_list<double> in others (same values, 32- vs 64-bit offsets): "Unable to merge: Field z_pt has
    # incompatible types: list<item: double> vs large_list<element: double>" in --output_format parquet
    # postprocessing (also list<bool>, e.g. lepton_is_tight). Cast such columns to large_list of the common element
    # type, or of float64 if the element types are different numeric types -- lossless; other clashes still raise.
    for name, types in col_types.items():
        if len(types) > 1 and all(
            pat.is_list(ty) or pat.is_large_list(ty) for ty in types
        ):
            vtypes = {ty.value_type for ty in types}
            if len(vtypes) == 1:
                to_cast[name] = pa.large_list(vtypes.pop())
            elif all(pat.is_integer(v) or pat.is_floating(v) for v in vtypes):
                to_cast[name] = pa.large_list(pa.float64())
    if to_cast:
        cast_tables = []
        for t in tables:
            for name, target_type in to_cast.items():
                if name in t.schema.names:
                    idx = t.schema.get_field_index(name)
                    t = t.set_column(idx, name, t.column(name).cast(target_type))
            cast_tables.append(t)
        tables = cast_tables
    return pa.concat_tables(tables, promote_options="default")


def initialize_hist_worker():
    """Suppress verbose worker logs to preserve the parent progress bar."""
    logging.getLogger().setLevel(logging.WARNING)


def _default_merge_workers(max_workers=None):
    """Return the number of threads used for parquet merging."""
    if max_workers is not None:
        return max(1, max_workers)

    return min(32, os.cpu_count() or 1)


def merge_parquet_files(files, outpath):
    """
    Merge a collection of parquet files into a single output file.

    PyArrow is used directly to preserve the original column types and avoid
    unnecessary conversions through pandas. The schema-safe concatenation
    handles compatible differences between partitions.

    Parameters
    ----------
    files : iterable
        Input parquet files.

    outpath : str or Path
        Destination parquet file.


        Enable only when merging original parquet chunks, not when
        merging previously combined parquet files.
    """
    files = sorted(Path(f) for f in files)

    if not files:
        return

    # Read the original parquet files and optionally assign MVA folds.
    tables = []

    for f in files:
        table = pq.read_table(f)
        tables.append(table)

    # Different partitions may have compatible schema differences, such as
    # integer versus floating-point columns or list versus large_list types.
    table = concat_tables_schema_safe(tables)

    outpath = Path(outpath)
    outpath.parent.mkdir(parents=True, exist_ok=True)

    pq.write_table(table, outpath)


def merge_parquets(inpath, outpath, sample_name):
    """Merge all per-chunk parquet files for one dataset partition into one file."""
    files = sorted(Path(inpath).glob("*.parquet"))

    if not files:
        # Legitimately empty: e.g. all-hadronic MC (W->4Q, tt->4Q) produces zero rows for
        # a leptonic selection, and parquet_writer.py::dump_pa_table skips writing empty
        # tables by design -- zero files here is a correct, expected outcome, not a
        # failure. Skip writing a merged file rather than crash.
        return

    outpath = Path(outpath)
    outpath.mkdir(parents=True, exist_ok=True)

    merge_parquet_files(
        files,
        outpath / f"{sample_name}.parquet",
    )


def merge_parquets_by_sample(
    output_dir,
    year,
    categories,
    max_workers=None,
):
    """Merge nominal parquet chunks across partitions for each sample and category."""
    print_header("Merging nominal parquet outputs by sample")

    output_dir = Path(output_dir)
    process_dict = get_process_dict(output_dir, year, categories)

    jobs = []

    for category in categories:
        for name, subfolders in process_dict[category].items():
            files = []

            for subfolder in subfolders:
                inpath = Path(subfolder) / category
                files.extend(inpath.glob("*.parquet"))

            files = sorted(files)

            if not files:
                logging.warning(
                    f"No nominal parquet files found for sample {name}, "
                    f"category {category} — skipping"
                )
                continue

            outpath = output_dir / "nominal" / category / f"{name}.parquet"

            jobs.append((name, category, files, outpath))

    if not jobs:
        logging.info("No nominal parquet merging jobs found")
        return

    workers = _default_merge_workers(max_workers)

    logging.info(f"Merging {len(jobs)} nominal outputs with {workers} threads")

    def _merge_nominal(job):
        name, category, files, outpath = job

        logging.info(
            f"Merging nominal sample {name}, category {category} "
            f"({len(files)} parquet chunks)"
        )

        merge_parquet_files(
            files,
            outpath,
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_merge_nominal, job): (job[0], job[1]) for job in jobs
        }

        for future in as_completed(futures):
            name, category = futures[future]
            future.result()
            logging.debug(f"Finished nominal merge for {name}, category {category}")


def _get_sample_from_partition_dir(dirname, dataset_names):
    """
    Identify the dataset associated with a partition directory.

    Valid directory names are either the dataset name itself or the dataset
    name followed by an integer partition suffix (e.g. dataset_1).

    Matching the longest dataset name first avoids incorrectly identifying
    datasets whose names contain other dataset names as prefixes.
    """
    for sample in sorted(dataset_names, key=len, reverse=True):
        if dirname == sample:
            return sample

        prefix = f"{sample}_"

        if dirname.startswith(prefix):
            partition_suffix = dirname[len(prefix) :]

            if partition_suffix.isdigit():
                return sample

    return None


def merge_shifted_parquets_by_sample(
    output_dir,
    year,
    categories,
    max_workers=None,
):
    """Merge object-shift parquet chunks across partitions for each sample and category."""
    output_dir = Path(output_dir)
    dataset_config = get_dataset_config(year)
    dataset_names = set(dataset_config)

    shift_sample_files = defaultdict(list)

    for dataset_dir in sorted(output_dir.iterdir()):
        if not dataset_dir.is_dir():
            continue

        sample = _get_sample_from_partition_dir(
            dataset_dir.name,
            dataset_names,
        )

        if sample is None:
            continue

        if dataset_config[sample].get("era") != "MC":
            continue

        for category in categories:
            category_dir = dataset_dir / category

            if not category_dir.is_dir():
                continue

            for shift_dir in sorted(category_dir.iterdir()):
                if not shift_dir.is_dir():
                    continue

                files = sorted(shift_dir.glob("*.parquet"))

                if not files:
                    continue

                shift_sample_files[(shift_dir.name, category, sample)].extend(files)

    if not shift_sample_files:
        logging.info("No object-shift parquet files found")
        return

    print_header("Merging object-shift parquet outputs by sample")

    jobs = []

    for (shift, category, sample), files in sorted(shift_sample_files.items()):
        outpath = output_dir / "shifts" / shift / category / f"{sample}.parquet"

        jobs.append((shift, category, sample, files, outpath))

    workers = _default_merge_workers(max_workers)

    logging.info(f"Merging {len(jobs)} object-shift outputs with {workers} threads")

    def _merge_shift(job):
        shift, category, sample, files, outpath = job

        logging.info(
            f"Merging {sample}, category {category}, shift {shift} "
            f"({len(files)} parquet chunks)"
        )

        merge_parquet_files(
            files,
            outpath,
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_merge_shift, job): (job[0], job[1], job[2]) for job in jobs
        }

        for future in as_completed(futures):
            shift, category, sample = futures[future]
            future.result()
            logging.debug(
                f"Finished merge for {sample}, " f"category {category}, shift {shift}"
            )


def fill_histograms_from_parquets(
    year,
    sample,
    categories,
    workflow_config,
    output_dir,
    skipshifts=False,
    workflow=None,
):
    """
    Build and fill histograms from merged parquet files.

    Nominal histograms and weight variations are filled from nominal
    parquet files. Object-shift histograms are filled from separate
    shifted parquet files unless skipshifts is enabled.

    Parameters
    ----------
    year : str
        Data-taking period.
    sample : str
        Dataset name.
    categories : list
        Event selection categories.
    workflow_config :
        Workflow configuration containing histogram definitions.
    output_dir : str or Path
        Directory containing the merged parquet files.
    skipshifts : bool, optional
        Skip reading and filling object-shift parquets while retaining
        nominal histograms and weight systematic variations.
        Defaults to False.
    """
    output_dir = Path(output_dir)

    dataset_config = get_dataset_config(year)
    histogram_config = workflow_config.histogram_config
    variables = list(histogram_config.axes.keys())

    histograms = HistBuilder(workflow_config).build_individual_histogram()
    sample_histograms = copy.deepcopy(histograms)

    if not categories:
        logging.warning("No categories provided; skipping histogram filling")
        return sample_histograms

    is_mc = sample in dataset_config and dataset_config[sample].get("era") == "MC"

    # Force individual histogram filling to avoid large stacked histograms.
    original_layout = histogram_config.layout
    histogram_config.layout = "individual"

    def build_variables_map(sample_df):
        """Build the variable map required by fill_histogram."""
        variables_map = {}

        for variable in variables:
            if variable not in sample_df.columns:
                logging.info(f"Could not find variable {variable} for sample {sample}")
                continue

            variable_array = sample_df[variable].values

            if variable_array.dtype.type is np.object_:
                first_valid = next(
                    (x for x in variable_array if x is not None),
                    None,
                )

                if isinstance(first_valid, (np.ndarray, list, tuple)):
                    # Convert jagged columns to Awkward Arrays.
                    variable_array = ak.Array(
                        [
                            (
                                x.tolist()
                                if isinstance(x, np.ndarray)
                                else x if x is not None else []
                            )
                            for x in variable_array
                        ]
                    )
                else:
                    # Convert scalar object columns to boolean arrays.
                    variable_array = np.array(
                        [x if x is not None else np.nan for x in variable_array],
                        dtype=bool,
                    )

            variables_map[variable] = variable_array

        return variables_map

    def get_nominal_weights(sample_df):
        """
        Retrieve the nominal event weights from a parquet dataframe.

        Nominal parquets contain both the total nominal weight and
        the individual weight components.

        Object-shift parquets contain only the total nominal weight,
        recalculated using the shifted objects.
        """
        partial_weights = [
            w
            for w in sample_df.columns
            if w.startswith("weight")
            and "nominal" not in w
            and not w.endswith(("Up", "Down"))
        ]

        # Use the stored total event weight whenever available.
        if "weight_nominal" in sample_df.columns:
            nominal_weights = sample_df["weight_nominal"].to_numpy(dtype=np.float64)

        # Backward compatibility with older parquet productions.
        elif partial_weights:
            nominal_weights = (
                sample_df[partial_weights]
                .prod(axis=1, skipna=False)
                .to_numpy(dtype=np.float64)
            )

        # Data events have unit weights.
        elif not is_mc:
            nominal_weights = np.ones(
                len(sample_df),
                dtype=np.float64,
            )

        # Prevent silently assigning unit weights to MC events.
        else:
            raise ValueError(f"No nominal event weights found for MC sample {sample}")

        # Validate the resulting event weights.
        if not np.all(np.isfinite(nominal_weights)):
            raise ValueError(f"Non-finite nominal weights found for sample {sample}")

        return partial_weights, nominal_weights

    def fill_from_dataframe(
        sample_df,
        category,
        variation,
        weights=None,
        partial_weights=None,
        fill_weight_variations=False,
    ):
        """Fill histograms from a dataframe for a given category and variation."""
        variables_map = build_variables_map(sample_df)

        if weights is None:
            partial_weights, weights = get_nominal_weights(sample_df)

        fill_args = {
            "histograms": sample_histograms,
            "histogram_config": histogram_config,
            "variables_map": variables_map,
            "category": category,
            "flow": True,
            "weights": weights,
            "variation": variation,
        }

        # Fill nominal or object-shift histograms.
        fill_histogram(**fill_args)

        # Weight variations are stored as columns in the nominal parquet.
        if fill_weight_variations and is_mc:
            for syst in partial_weights:
                for direction in ("Up", "Down"):
                    syst_name = f"{syst}{direction}"

                    if syst_name not in sample_df.columns:
                        continue

                    fill_args["weights"] = sample_df[syst_name].values
                    fill_args["variation"] = syst_name.replace("weight_", "")

                    fill_histogram(**fill_args)

    try:
        for category in categories:
            logging.info(f"Filling {sample} histograms for category {category}")

            # ----------------------------------------------------------
            # Nominal histograms and weight systematics
            # ----------------------------------------------------------
            nominal_file = output_dir / "nominal" / category / f"{sample}.parquet"

            if nominal_file.exists():
                logging.info(
                    f"Filling nominal histograms for {sample}, " f"category {category}"
                )

                nominal_df = pd.read_parquet(nominal_file)

                partial_weights, nominal_weights = get_nominal_weights(nominal_df)

                fill_from_dataframe(
                    nominal_df,
                    category=category,
                    variation="nominal",
                    weights=nominal_weights,
                    partial_weights=partial_weights,
                    fill_weight_variations=True,
                )

            else:
                if workflow == "hplusc" and sample.startswith(
                    ("HPlusCharm", "HPlusBottom4FS", "HPlusBottom5FS")
                ):
                    raise FileNotFoundError(nominal_file)
                logging.warning(
                    f"Nominal parquet not found for sample {sample}, "
                    f"category {category}: {nominal_file}"
                )

            # Object-shift histograms
            if not is_mc or skipshifts:
                continue

            shifts_dir = output_dir / "shifts"

            if not shifts_dir.is_dir():
                continue

            for shift_dir in sorted(shifts_dir.iterdir()):
                if not shift_dir.is_dir():
                    continue

                shift = shift_dir.name

                shift_file = shift_dir / category / f"{sample}.parquet"

                if not shift_file.exists():
                    continue

                logging.info(
                    f"Filling {sample} histograms for category {category}, "
                    f"object shift {shift}"
                )

                shift_df = pd.read_parquet(shift_file)

                # Object-shift parquets contain shifted kinematics.
                # Their nominal event weights are used for the filling.
                _, shift_weights = get_nominal_weights(shift_df)

                fill_from_dataframe(
                    shift_df,
                    category=category,
                    variation=shift,
                    weights=shift_weights,
                )

    finally:
        histogram_config.layout = original_layout

    return sample_histograms


def fill_sample_histograms(year, sample, categories, workflow, output_dir, skipshifts):
    """Fill one dataset independently, including its nominal and object shifts."""
    workflow_config = WorkflowConfigBuilder(workflow=workflow).build_workflow_config()
    return fill_histograms_from_parquets(
        year=year,
        sample=sample,
        categories=categories,
        workflow_config=workflow_config,
        output_dir=output_dir,
        skipshifts=skipshifts,
        workflow=workflow,
    )


def fill_all_sample_histograms(outputs, args, categories, output_dir):
    """Fill datasets in parallel; only the parent updates the accumulators."""
    if not outputs:
        return

    workers = min(args.max_hist_workers, len(outputs))
    logging.info(
        "Filling histograms for %d datasets with %d worker(s)", len(outputs), workers
    )
    common = dict(
        year=args.year,
        categories=categories,
        workflow=args.workflow,
        output_dir=output_dir,
        skipshifts=args.skipshifts,
    )

    if workers == 1:
        for sample in outputs:
            outputs[sample]["histograms"] = fill_sample_histograms(
                sample=sample, **common
            )
            logging.debug("Histogram filling completed for %s", sample)
        return

    # Spawn fresh processes to avoid inheriting native thread pools from
    # PyArrow, NumPy or PyTorch after parquet merging and MVA inference.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=initialize_hist_worker,
    ) as executor:
        futures = {
            executor.submit(fill_sample_histograms, sample=sample, **common): sample
            for sample in outputs
        }
        try:
            for future in as_completed(futures):
                sample = futures[future]
                try:
                    outputs[sample]["histograms"] = future.result()
                except Exception:
                    logging.exception("Histogram filling failed for %s", sample)
                    raise
                logging.debug("Histogram filling completed for %s", sample)
        except BaseException:
            # Cancel jobs not yet started; running jobs finish safely.
            for future in futures:
                future.cancel()
            raise
