import gc
import json
import sys
import yaml
import glob
import logging
import argparse
import subprocess
import numpy as np
import pandas as pd
import awkward as ak
from pathlib import Path
from collections import defaultdict
from coffea.util import save, load
from coffea.processor import accumulate
from analysis.utils import make_output_directory
from analysis.filesets.utils import (
    get_dataset_config,
    get_process_maps,
    get_datasets_map,
)
from analysis.workflows.config import WorkflowConfigBuilder
from analysis.postprocess.coffea_plotter import CoffeaPlotter
from analysis.postprocess.coffea_postprocessor import get_results_report
from analysis.postprocess.utils import (
    print_header,
    setup_logger,
    clear_output_directory,
    combine_event_tables,
    combine_cutflows,
    df_to_latex_average,
    df_to_latex_asymmetric,
    uncertainty_table,
    build_systematic_summary,
)
from analysis.postprocess.condor import process_dataset_outputs


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Run postprocessing and plotting for specified workflow and year."
    )
    parser.add_argument(
        "-w",
        "--workflow",
        required=True,
        choices=[
            f.stem for f in (Path.cwd() / "analysis" / "workflows").glob("*.yaml")
        ],
        help="Workflow config to run",
    )
    parser.add_argument(
        "-y",
        "--year",
        required=True,
        choices=[
            "2016",
            "2016preVFP",
            "2016postVFP",
            "2017",
            "2018",
            "2022",
            "2023",
            "2022preEE",
            "2022postEE",
            "2023preBPix",
            "2023postBPix",
            "2024",
            "2025",
        ],
        help="Dataset year",
    )
    parser.add_argument(
        "--log", action="store_true", help="Enable log scale for y-axis"
    )
    parser.add_argument(
        "--yratio_limits",
        type=float,
        nargs=2,
        default=(0.5, 1.5),
        help="Set y-axis ratio limits (e.g., --yratio_limits 0 2)",
    )
    parser.add_argument(
        "--postprocess", action="store_true", help="Enable postprocessing"
    )
    parser.add_argument("--plot", action="store_true", help="Enable plotting")
    parser.add_argument(
        "--extension",
        type=str,
        default="pdf",
        choices=["pdf", "png"],
        help="File extension for plots",
    )
    parser.add_argument("--no_ratio", action="store_true", help="Disable ratio plots")
    parser.add_argument(
        "--output_format",
        type=str,
        default="coffea",
        choices=["coffea", "parquet"],
        help="Format of output histograms",
    )
    parser.add_argument(
        "-l",
        "--label",
        type=str,
        default="",
        help="label for the output directory",
    )
    parser.add_argument("--blind", action="store_true", help="Blind data")
    parser.set_defaults(eos=True)
    parser.add_argument(
        "--save",
        action="store_true",
        help="Enable saving of sample/process sample histograms",
    )
    parser.add_argument("--report", action="store_true", help="Enable results report")
    parser.add_argument(
        "--kfactor", action="store_true", help="Enable k factor addition to xsec"
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help=(
            "Use asynchronous HTCondor jobs for dataset-level postprocessing. "
            "Enabled by default for Parquet; optional for Coffea."
        ),
    )
    parser.add_argument(
        "--skipmerging",
        action="store_true",
        help="Reuse existing merged Parquet files (Parquet output only)",
    )
    parser.add_argument(
        "--skipshifts",
        action="store_true",
        help="Skip object-shift Parquet variations (Parquet output only)",
    )
    parser.add_argument(
        "--hist-batch-size",
        type=int,
        default=50000,
        help="Parquet rows per batch in HTCondor workers",
    )
    parser.add_argument(
        "--hist-test",
        action="store_true",
        help="Submit one test dataset into an isolated histogram test folder",
    )
    args = parser.parse_args()

    combined_years = ("2016", "2022", "2023")
    if args.hist_batch_size < 1:
        parser.error("--hist-batch-size must be positive")
    if (
        args.output_format == "parquet"
        and args.postprocess
        and args.year not in combined_years
    ):
        args.submit = True
    if args.submit and (not args.postprocess or args.year in combined_years):
        parser.error("--submit requires --postprocess and a single campaign")
    if args.hist_test and (
        not args.postprocess or args.year in combined_years or not args.submit
    ):
        parser.error("--hist-test requires distributed --postprocess on one campaign")
    if args.output_format != "parquet" and (args.skipmerging or args.skipshifts):
        parser.error("--skipmerging and --skipshifts apply only to Parquet")
    return args


def get_process_sample_map(datasets: list[str], year: str) -> dict[str, list[str]]:
    """map processes to their corresponding samples based on dataset config"""
    dataset_configs = get_dataset_config(year)
    process_sample_map = defaultdict(list)
    for sample in datasets:
        config = dataset_configs[sample]
        process_sample_map[config["process"]].append(sample)
    return dict(process_sample_map)


def get_sample_name(filename: str, year: str) -> str:
    """Resolve metadata files against YAML names, preserving numeric dataset endings.

    submit.py writes X/X.coffea for a single job, and X/X_1.coffea,
    X/X_2.coffea, ... for multiple jobs.  A name such as
    DYJetsToLL_inclusive_50 must not be interpreted as a job index.
    """
    path = Path(filename)
    config = get_dataset_config(year)
    stem = path.stem
    prefix = f"{year}_"
    if stem.startswith(prefix):
        stem = stem[len(prefix) :]

    # The parent directory is the dataset name in the submit.py layout.
    parent = path.parent.name
    if parent in config and (
        stem == parent
        or (stem.startswith(parent + "_") and stem[len(parent) + 1 :].isdigit())
    ):
        return parent

    # Exact YAML name takes precedence over interpreting _N as a batch index.
    if stem in config:
        return stem
    candidates = [
        dataset
        for dataset in config
        if stem.startswith(dataset + "_") and stem[len(dataset) + 1 :].isdigit()
    ]
    if candidates:
        return max(candidates, key=len)
    raise ValueError(f"Cannot identify dataset for metadata file {filename}")


def load_year_histograms(year: str, output_dir: Path):
    """load and merge histograms from pre/post campaigns"""
    aux_map = {
        "2016": ["2016preVFP", "2016postVFP"],
        "2022": ["2022preEE", "2022postEE"],
        "2023": ["2023preBPix", "2023postBPix"],
    }
    pre_year, post_year = aux_map[year]

    pre_file = output_dir.parent / pre_year / f"{pre_year}_processed_histograms.coffea"
    post_file = (
        output_dir.parent / post_year / f"{post_year}_processed_histograms.coffea"
    )
    return accumulate([load(pre_file), load(post_file)])


if __name__ == "__main__":
    args = parse_arguments()

    output_dir = make_output_directory(args)
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    clear_output_directory(str(output_dir), "txt")
    setup_logger(output_dir)

    config_builder = WorkflowConfigBuilder(workflow=args.workflow)
    workflow_config = config_builder.build_workflow_config()
    event_selection = workflow_config.event_selection
    categories = workflow_config.event_selection["categories"]
    processed_histograms = None

    if "data" not in workflow_config.datasets:
        args.blind = True

    _, process_name_map, key_process_map = get_process_maps(workflow_config, args.year)

    if args.postprocess and (args.year not in ["2016", "2022", "2023"]):
        logging.info(f"Reading outputs from: {output_dir}")

        # Find partition-level Coffea outputs, excluding derived cutflow
        # and processed files to avoid counting them a second time.
        logging.info("Loading dataset configuration for %s", args.year)
        known_datasets = get_dataset_config(args.year)
        logging.info("Discovering original Coffea metadata files in EOS...")
        output_files = [
            f
            for f in glob.glob(f"{output_dir}/*/*.coffea", recursive=True)
            if Path(f).parent.name in known_datasets
            and not Path(f).stem.startswith("cutflow")
            and not Path(f).stem.startswith("processed")
        ]

        # Associate each partition with its original sample, then determine
        # which physics process each sample contributes to.
        logging.info(
            "Found %d original Coffea files; grouping by dataset...", len(output_files)
        )
        grouped_outputs = defaultdict(list)
        for output_file in output_files:
            sample_name = get_sample_name(output_file, args.year)
            grouped_outputs[sample_name].append(output_file)

        if not grouped_outputs:
            raise FileNotFoundError(
                f"No partition-level .coffea files found under {output_dir}. "
                "Check that the production outputs exist in EOS."
            )
        logging.info(
            "Identified %d datasets; building physics process map...",
            len(grouped_outputs),
        )
        process_samples_map = get_process_sample_map(grouped_outputs.keys(), args.year)

        # ===================================================
        # Dataset-level histogram processing:
        # - Parquet: merge event-level files and fill histograms.
        # - Coffea: accumulate existing histograms.
        # ===================================================
        if args.output_format == "parquet":
            print_header("Parquet merging and histogram filling by dataset")
        else:
            print_header("Histogram accumulation by dataset")

        if args.submit:
            # Distributed dataset-level processing using HTCondor.
            outputs = process_dataset_outputs(
                grouped_outputs,
                output_dir,
                args.workflow,
                args.year,
                categories,
                output_format=args.output_format,
                label=args.label,
                skipshifts=args.skipshifts,
                skipmerging=args.skipmerging,
                batch_size=args.hist_batch_size,
                test=args.hist_test,
            )

        elif args.output_format == "coffea":
            # Local accumulation of original Coffea outputs.
            logging.info("Execution mode: local")
            outputs = {}
            for sample, coffea_files in grouped_outputs.items():
                logging.info(f"Processing {sample}")
                for coffea_file in coffea_files:
                    output = load(coffea_file)
                    if output:
                        if sample not in outputs:
                            outputs[sample] = output
                        else:
                            outputs[sample] = accumulate([outputs[sample], output])
        else:
            raise ValueError("Parquet postprocessing requires HTCondor.")

        if not outputs:
            sys.exit(0)

        # All entries in outputs now have the same schema:
        # {"histograms": unscaled_histograms, "metadata": accumulated_metadata}.
        # The following physics postprocessing is format- and executor-agnostic.
        process_samples_map = get_process_sample_map(outputs.keys(), args.year)
        print_header("Histogram normalization and grouping by physics process")

        # ---------------------------------------------------
        # scale histograms and cutflow to lumi-xsec
        # ---------------------------------------------------
        lumi_file = Path.cwd() / "analysis" / "postprocess" / "luminosity.yaml"
        with open(lumi_file, "r") as f:
            luminosities = yaml.safe_load(f)

        print_header(
            f"Scaling outputs to lumi-xsec (Luminosity: {luminosities[args.year]} [1/pb])"
        )

        scaled_histograms = {}
        scaled_cutflows = {}
        dataset_config = get_dataset_config(args.year)

        kfactors = {
            dataset: (
                dataset_config[dataset]["kfactor"]
                if "kfactor" in dataset_config[dataset]
                else None
            )
            for dataset in dataset_config
        }

        for sample in outputs:

            scaled_histograms[sample] = {}
            scaled_cutflows[sample] = {}

            # compute weight
            xsec = dataset_config[sample]["xsec"]
            if args.kfactor:
                kfactor = kfactors[sample]
                if kfactor:
                    xsec = xsec * kfactor
            sumw = outputs[sample]["metadata"]["sumw"]

            weight = 1
            if dataset_config[sample]["era"] == "MC":
                weight = (luminosities[args.year] * xsec) / sumw

            # scale histograms
            report_str = f"{sample} xsec [pb]: {xsec} sumw: {sumw} weight: {weight}"
            if args.kfactor:
                report_str += f" k factor: {kfactors[sample]}"
            logging.info(report_str)
            histograms_to_scale = outputs[sample]["histograms"]
            for entry in histograms_to_scale:
                scaled_histograms[sample][entry] = histograms_to_scale[entry] * weight

            if args.save:
                save(scaled_histograms[sample], f"{output_dir}/{sample}.coffea")

            # scale cutflow
            for category in categories:
                scaled_cutflows[sample][category] = {}
                if category in outputs[sample]["metadata"]:
                    for cut, nevents in outputs[sample]["metadata"][category][
                        "cutflow"
                    ].items():
                        scaled_cutflows[sample][category][cut] = nevents * weight

        # ---------------------------------------------------
        # group histograms by key
        # ---------------------------------------------------
        if args.save:
            print_header("Grouping histograms by key")
            dataset_map = get_datasets_map(args.year)

            scale_histograms_by_key = {}
            workflow_keys = workflow_config.datasets.values()
            for dataset_key in dataset_map:
                if dataset_key not in ak.flatten(workflow_keys):
                    continue
                logging.info(f"Processing {dataset_key}")
                scale_histograms_by_key[dataset_key] = []
                for sample in scaled_histograms:
                    if sample in dataset_map[dataset_key]:
                        scale_histograms_by_key[dataset_key].append(
                            scaled_histograms[sample]
                        )

                if scale_histograms_by_key[dataset_key]:
                    save(
                        accumulate(scale_histograms_by_key[dataset_key]),
                        f"{output_dir}/{dataset_key}.coffea",
                    )
                else:
                    logging.warning(
                        "Skipping dataset key %s: no available histogram outputs",
                        dataset_key,
                    )

        # ---------------------------------------------------
        # group histograms and cutflow by process
        # ---------------------------------------------------
        print_header("Grouping histograms by process")
        processed_histograms = {}
        processed_cutflows = {}
        for process, samples in process_samples_map.items():
            logging.info(f"Processing {process}")
            for sample in samples:

                # accumulate histograms by process
                if sample in outputs:
                    if process not in processed_histograms:
                        processed_histograms[process] = scaled_histograms[sample]
                    else:
                        processed_histograms[process] = accumulate(
                            [processed_histograms[process], scaled_histograms[sample]]
                        )

            # accumulate cutflow by process
            processed_cutflows[process] = {}
            for category in categories:
                processed_cutflows[process][category] = {}
                for sample in process_samples_map[process]:
                    if sample in outputs:
                        if process not in processed_cutflows:
                            processed_cutflows[process][category] = scaled_cutflows[
                                sample
                            ][category]
                        else:
                            processed_cutflows[process][category] = accumulate(
                                [
                                    processed_cutflows[process][category],
                                    scaled_cutflows[sample][category],
                                ]
                            )
            if args.save:
                save(processed_histograms[process], f"{output_dir}/{process}.coffea")

        save(
            processed_histograms,
            f"{output_dir}/{args.year}_processed_histograms.coffea",
        )

        print_header(f"Cutflow")
        for category in categories:
            logging.info(f"category {category}\n")
            category_dir = Path(f"{output_dir}/{category}")
            if not category_dir.exists():
                category_dir.mkdir(parents=True, exist_ok=True)

            cutflow_df = pd.DataFrame()
            for process in process_samples_map:
                process_cutflow_df = pd.DataFrame(
                    processed_cutflows[process][category], index=[process]
                ).T
                cutflow_df = pd.concat([cutflow_df, process_cutflow_df], axis=1)

            columns_to_drop = []
            if "signal" in workflow_config.datasets:
                signal_keys = [k for k in workflow_config.datasets["signal"]]
                signals = [key_process_map[key] for key in signal_keys]
                columns_to_drop += signals

            if not args.blind:
                columns_to_drop += ["Data"]

            total_background = cutflow_df.drop(columns=columns_to_drop).sum(axis=1)
            cutflow_df["Total Background"] = total_background

            cutflow_index = event_selection["categories"][category]
            cutflow_df = cutflow_df.loc[cutflow_index]

            if not args.blind:
                to_process = ["Data", "Total Background"]
            else:
                to_process = ["Total Background"]
            cutflow_df = cutflow_df[
                to_process
                + [
                    process
                    for process in cutflow_df.columns
                    if process not in to_process
                ]
            ]
            logging.info(
                f'{cutflow_df.map(lambda x: f"{x:.3f}" if pd.notnull(x) else "")}\n'
            )
            cutflow_df.to_csv(f"{category_dir}/cutflow_{category}.csv")
            logging.info("\n")

            if not "eff" in args.workflow:
                if args.report:
                    print_header(f"Results report")
                    results_df = get_results_report(
                        processed_histograms,
                        workflow_config,
                        category,
                        columns_to_drop,
                        args.blind,
                    )
                    logging.info(
                        results_df.map(lambda x: f"{x:.5f}" if pd.notnull(x) else "")
                    )
                    logging.info("\n")
                    results_df.to_csv(f"{category_dir}/results_{category}.csv")

                    if not args.blind:
                        latex_table_asymmetric = df_to_latex_asymmetric(results_df)
                        with open(
                            category_dir / f"results_{category}_asymmetric.txt", "w"
                        ) as f:
                            f.write(latex_table_asymmetric)
                        latex_table_average = df_to_latex_average(results_df)
                        with open(
                            category_dir / f"results_{category}_average.txt", "w"
                        ) as f:
                            f.write(latex_table_average)

    if args.year in ["2016", "2022", "2023"]:
        if args.postprocess:
            processed_histograms = load_year_histograms(args.year, output_dir)
            save(
                processed_histograms,
                f"{output_dir}/{args.year}_processed_histograms.coffea",
            )
        else:
            postprocess_file = output_dir / f"{args.year}_processed_histograms.coffea"
            if not postprocess_file.exists():
                cmd = f"python3 run_postprocess.py -w {args.workflow} -y {args.year} --postprocess"
                raise ValueError(
                    f"Postprocess file not found. Please run:\n  '{cmd}' first"
                )

            processed_histograms = load(str(postprocess_file))

        identifier_map = {"2016": "VFP", "2022": "EE", "2023": "BPix"}
        identifier = identifier_map[args.year]

        if args.workflow in [
            "2b1e",
            "2b1mu",
            "1b1mu1e",
            "1b1e1mu",
            "1b1e",
            "1b1mu",
        ]:
            print_header(f"Systematic uncertainty impact")
            syst_df = uncertainty_table(processed_histograms, args.workflow)
            syst_df.to_csv(f"{output_dir}/uncertainty_table.csv")
            logging.info(syst_df)
            logging.info("\n")

        for category in categories:
            logging.info(f"category: {category}")
            category_dir = output_dir / category
            if not category_dir.exists():
                category_dir.mkdir(parents=True, exist_ok=True)

            # load and combine cutflow tables
            print_header(f"Cutflow")
            cutflow_pre = pd.read_csv(
                output_dir.parent
                / f"{args.year}pre{identifier}"
                / category
                / f"cutflow_{category}.csv",
                index_col=0,
            )
            cutflow_post = pd.read_csv(
                output_dir.parent
                / f"{args.year}post{identifier}"
                / category
                / f"cutflow_{category}.csv",
                index_col=0,
            )
            combined_cutflow = combine_cutflows(cutflow_pre, cutflow_post)
            combined_cutflow.to_csv(category_dir / f"cutflow_{category}.csv")
            logging.info(
                combined_cutflow.map(lambda x: f"{x:.2f}" if pd.notnull(x) else "")
            )
            if not "eff" in args.workflow:
                if args.report:
                    # load and combine results tables
                    results_pre = pd.read_csv(
                        output_dir.parent
                        / f"{args.year}pre{identifier}"
                        / category
                        / f"results_{category}.csv",
                        index_col=0,
                    )
                    results_post = pd.read_csv(
                        output_dir.parent
                        / f"{args.year}post{identifier}"
                        / category
                        / f"results_{category}.csv",
                        index_col=0,
                    )
                    combined_results = combine_event_tables(
                        results_pre, results_post, args.blind
                    )

                    print_header(f"Results")
                    logging.info(
                        combined_results.map(
                            lambda x: f"{x:.5f}" if pd.notnull(x) else ""
                        )
                    )
                    logging.info("\n")
                    combined_results.to_csv(category_dir / f"results_{category}.csv")
                    if not args.blind:
                        # save latex table
                        latex_table_asymmetric = df_to_latex_asymmetric(
                            combined_results
                        )
                        with open(
                            category_dir / f"results_{category}_asymmetric.txt", "w"
                        ) as f:
                            f.write(latex_table_asymmetric)
                        latex_table_average = df_to_latex_average(combined_results)
                        with open(
                            category_dir / f"results_{category}_average.txt", "w"
                        ) as f:
                            f.write(latex_table_average)

    if args.postprocess:
        if args.workflow in ["1b1mu", "1b1e", "2b1e", "2b1mu", "1b1mu1e", "1b1e1mu"]:
            print_header(f"Systematic uncertainty impact")
            syst_df = uncertainty_table(processed_histograms, args.workflow)
            syst_df.to_csv(f"{output_dir}/uncertainty_table.csv")
            logging.info(syst_df)
            logging.info("\n")

            print_header(f"Systematic uncertainty impact by process")
            summary_table = build_systematic_summary(
                processed_histograms, args.workflow
            )
            summary_table.to_csv(f"{output_dir}/uncertainty_table_by_process.csv")
            logging.info(summary_table)
            logging.info("\n")

    if args.plot:
        subprocess.run("python3 analysis/postprocess/color_map.py", shell=True)

        if not args.postprocess and args.year not in ["2016", "2022", "2023"]:
            postprocess_file = output_dir / f"{args.year}_processed_histograms.coffea"
            if not postprocess_file.exists():
                cmd = f"python3 run_postprocess.py -w {args.workflow} -y {args.year} --postprocess"
                raise ValueError(
                    f"Postprocess file not found. Please run:\n  '{cmd}' first"
                )
            processed_histograms = load(str(postprocess_file))

        print_header("Plots")
        plotter = CoffeaPlotter(
            workflow=args.workflow,
            processed_histograms=processed_histograms,
            year=args.year,
            output_dir=output_dir,
        )

        for category in workflow_config.event_selection["categories"]:
            logging.info(f"Plotting histograms for category: {category}")
            for variable in workflow_config.histogram_config.variables:
                logging.info(variable)
                plotter.plot_histograms(
                    variable=variable,
                    category=category,
                    yratio_limits=args.yratio_limits,
                    log=args.log,
                    extension=args.extension,
                    add_ratio=not args.no_ratio,
                    blind=args.blind,
                )
            subprocess.run(
                f"tar -zcvf {output_dir}/{category}/{args.workflow}_{args.year}_plots.tar.gz {output_dir}/{category}/*.{args.extension}",
                shell=True,
            )
