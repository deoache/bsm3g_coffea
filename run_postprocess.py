import gc
import os
import sys
import yaml
import glob
import time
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

from rich.live import Live
from rich.table import Table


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
        choices=["coffea", "root"],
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
    parser.add_argument(
        "--eos", action="store_true", help="Enable reading outputs from /eos"
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Enable saving of sample/process sample histograms",
    )
    parser.add_argument(
        "--kfactor", action="store_true", help="Enable k factor addition to xsec"
    )

    # HTCondor parallelization arguments
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Submit accumulation jobs to HTCondor and wait for completion",
    )
    parser.add_argument(
        "--sample",
        type=str,
        default="",
        help="Specific sample to accumulate (used internally by HTCondor workers)",
    )

    return parser.parse_args()


def load_year_histograms(year: str, output_dir: Path):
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


def load_with_retry(filepath: str, max_retries: int = 3, retry_delay: float = 2.0):
    filepath_str = str(filepath)
    last_exception = None
    for attempt in range(1, max_retries + 1):
        try:
            return load(filepath_str)
        except Exception as e:
            last_exception = e
            if attempt < max_retries:
                time.sleep(retry_delay * attempt)
    raise last_exception


def get_condor_job_status(cluster_id: str, samples: list):
    job_status_map = {
        "1": "Idle",
        "2": "Running",
        "3": "Removed",
        "4": "Completed",
        "5": "Held",
        "6": "Transferring Output",
    }
    sample_status = {}
    try:
        cmd = ["condor_q", cluster_id, "-af", "Args", "JobStatus"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        lines = res.stdout.strip().split("\n")

        for line in lines:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 2:
                sample_name = parts[0]
                status_code = parts[-1]
                sample_status[sample_name] = job_status_map.get(
                    status_code, f"Status({status_code})"
                )
    except Exception:
        pass

    status_dict = {}
    for s in samples:
        status_dict[s] = sample_status.get(s, "Completed")
    return status_dict


def render_progress_bar(current: int, total: int, width: int = 22) -> str:
    if total <= 0:
        return f"[{' ' * width}] 0%"
    pct = min(1.0, max(0.0, current / total))
    filled_len = int(round(width * pct))
    bar = "=" * (filled_len - 1) + ">" if filled_len > 0 else ""
    bar = bar.ljust(width)
    return f"[{bar}] {int(pct * 100):>3}% ({current}/{total})"


def build_live_table(workflow, year, elapsed_time, samples_list, completed_samples, condor_statuses, sample_file_counts, output_dir, failed_samples):
    title = f"HTCondor Accumulation Live View | Workflow: [bold cyan]{workflow}[/bold cyan] | Year: [bold cyan]{year}[/bold cyan] | Elapsed: [bold yellow]{elapsed_time}s[/bold yellow] | Completed: [bold green]{len(completed_samples)}/{len(samples_list)}[/bold green]"
    table = Table(title=title, show_header=True, header_style="bold magenta", expand=True)
    table.add_column("Sample Name", style="cyan", width=36)
    table.add_column("Status", justify="center", width=14)
    table.add_column("Accumulation Progress", justify="left")

    for sample in samples_list:
        total_f = sample_file_counts[sample]
        is_completed = sample in completed_samples
        has_failed = (output_dir / f"{sample}_FAILED.txt").exists()
        status = condor_statuses.get(sample, "Unknown")

        if is_completed:
            status_str = "[bold green]Finished[/bold green]"
            progress_str = f"[bold green]{render_progress_bar(total_f, total_f)}[/bold green]"
        elif has_failed or (status == "Completed" and not is_completed):
            status_str = "[bold red]FAILED[/bold red]"
            if sample not in failed_samples:
                failed_samples.append(sample)
            prog_file = output_dir / f"{sample}_progress.txt"
            curr_f = 0
            if prog_file.exists():
                try:
                    with open(prog_file, "r") as pf:
                        curr_f = int(pf.read().strip().split("/")[0])
                except Exception:
                    curr_f = 0
            progress_str = f"[bold red]{render_progress_bar(curr_f, total_f)}[/bold red]"
        else:
            if status == "Running":
                status_str = "[bold yellow]Running[/bold yellow]"
            elif status == "Idle":
                status_str = "[dim white]Idle[/dim white]"
            else:
                status_str = f"[blue]{status}[/blue]"

            prog_file = output_dir / f"{args.sample}_progress.txt" if hasattr(args, 'sample') and args.sample else output_dir / f"{sample}_progress.txt"
            curr_f = 0
            if prog_file.exists():
                try:
                    with open(prog_file, "r") as pf:
                        curr_f = int(pf.read().strip().split("/")[0])
                except Exception:
                    curr_f = 0
            progress_str = render_progress_bar(curr_f, total_f)

        table.add_row(sample, status_str, progress_str)

    return table


if __name__ == "__main__":
    args = parse_arguments()

    output_dir = make_output_directory(args)
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    if not args.sample:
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

        output_files = [
            i
            for i in glob.glob(f"{output_dir}/*/*.coffea", recursive=True)
            if not i.split("/")[-1].startswith("cutflow")
        ]
        process_samples_map = defaultdict(list)

        samples_in_out = [
            str(p).split("/")[-1] for p in output_dir.iterdir() if p.is_dir()
        ]

        dataset_keys = [
            key
            for dataset_keys in workflow_config.datasets.values()
            for key in dataset_keys
        ]

        for sample, config in get_dataset_config(args.year).items():
            if sample in samples_in_out:
                if config["key"] in dataset_keys:
                    process_samples_map[config["process"]].append(sample)

        grouped_outputs = {}
        for output_file in output_files:
            sample_name = output_file.split("/")[-1].split(".coffea")[0]
            if sample_name.rsplit("_")[-1].isdigit():
                sample_name = "_".join(sample_name.rsplit("_")[:-1])
            sample_name = sample_name.replace(f"{args.year}_", "")
            if sample_name in grouped_outputs:
                grouped_outputs[sample_name].append(output_file)
            else:
                grouped_outputs[sample_name] = [output_file]

        # ---------------------------------------------------
        # CONDOR WORKER MODE
        # ---------------------------------------------------
        if args.sample:
            logging.info(f"Condor worker starting accumulation for sample: {args.sample}")
            if args.sample not in grouped_outputs:
                raise ValueError(f"Sample '{args.sample}' not found in available outputs.")

            files_to_process = grouped_outputs[args.sample]
            total_files = len(files_to_process)
            progress_file = output_dir / f"{args.sample}_progress.txt"
            failed_file = output_dir / f"{args.sample}_FAILED.txt"
            corrupted_report_file = output_dir / f"{args.sample}_CORRUPTED.txt"
            tmp_out_path = output_dir / f"{args.sample}_accumulated.coffea.tmp"
            final_out_path = output_dir / f"{args.sample}_accumulated.coffea"

            corrupted_files = []
            sample_output = None

            try:
                for idx, coffea_file in enumerate(files_to_process, start=1):
                    with open(progress_file, "w") as pf:
                        pf.write(f"{idx}/{total_files}\n")

                    try:
                        output = load_with_retry(coffea_file, max_retries=3, retry_delay=2.0)
                        if output:
                            if sample_output is None:
                                sample_output = output
                            else:
                                sample_output = accumulate([sample_output, output])
                            del output
                    except Exception as e:
                        logging.warning(f"[SKIPPING] Archivo ilocalizable o corrupto ({idx}/{total_files}): {coffea_file} | Error: {e}")
                        corrupted_files.append(coffea_file)

                    gc.collect()

                # Escribir manifest de corruptos sin borrarlos aún
                if corrupted_files:
                    with open(corrupted_report_file, "w") as crf:
                        crf.write("\n".join(corrupted_files) + "\n")

                if sample_output is not None:
                    save(sample_output, str(tmp_out_path))
                    del sample_output
                    gc.collect()
                    tmp_out_path.rename(final_out_path)

                if progress_file.exists():
                    progress_file.unlink()

                logging.info(f"Successfully saved accumulated file: {final_out_path}")
                sys.exit(0)

            except Exception as e:
                logging.error(f"Error irrecoverable mientras se procesaba {args.sample}: {str(e)}")
                with open(failed_file, "w") as ff:
                    ff.write(str(e))
                if tmp_out_path.exists():
                    tmp_out_path.unlink()
                sys.exit(1)

        # ---------------------------------------------------
        # MANAGER MODE
        # ---------------------------------------------------
        print_header("Accumulating outputs by sample")
        outputs = {}

        if args.submit:
            logging.info("Preparing Condor submission with Singularity and X509 Proxy...")

            condor_script_dir = Path.cwd() / "condor" / args.workflow / args.year
            condor_script_dir.mkdir(parents=True, exist_ok=True)

            logs_base_dir = Path.cwd() / "condor" / "logs" / args.workflow / args.year
            for sample in grouped_outputs.keys():
                sample_log_dir = logs_base_dir / sample / "postprocess"
                sample_log_dir.mkdir(parents=True, exist_ok=True)

            x509_path = os.environ.get("X509_USER_PROXY")
            if not x509_path or not Path(x509_path).exists():
                default_proxy = Path(f"/tmp/x509up_u{os.getuid()}")
                if default_proxy.exists():
                    x509_path = str(default_proxy)
                else:
                    logging.warning("Warning: No valid X509 proxy found in $X509_USER_PROXY or /tmp!")
                    x509_path = ""

            old_accumulated_files = (
                list(output_dir.glob("*_accumulated.coffea*"))
                + list(output_dir.glob("*_progress.txt"))
                + list(output_dir.glob("*_FAILED.txt"))
                + list(output_dir.glob("*_CORRUPTED.txt"))
            )
            if old_accumulated_files:
                logging.info(f"Cleaning up {len(old_accumulated_files)} old intermediate files...")
                for old_file in old_accumulated_files:
                    old_file.unlink()

            worker_sh = condor_script_dir / "condor_worker.sh"
            with open(worker_sh, "w") as f:
                f.write("#!/bin/bash -xe\n\n")
                f.write("SAMPLE=$1\n")
                f.write("X509PATH=$2\n\n")
                f.write("export XRD_NETWORKSTACK=IPv4\n")
                f.write("export XRD_RUNFORKHANDLER=1\n")
                f.write("if [ -n \"$X509PATH\" ]; then\n")
                f.write("    export X509_USER_PROXY=$X509PATH\n")
                f.write("fi\n\n")
                f.write(f"cd {Path.cwd()}\n\n")

                cmd_args = sys.argv[1:]
                if "--submit" in cmd_args:
                    cmd_args.remove("--submit")

                script_path = Path.cwd() / sys.argv[0]
                f.write(f"python3 {script_path} {' '.join(cmd_args)} --sample $SAMPLE\n")

            worker_sh.chmod(0o755)

            samples_txt = condor_script_dir / "samples_to_accumulate.txt"
            samples_list = list(grouped_outputs.keys())
            with open(samples_txt, "w") as f:
                f.write("\n".join(samples_list))

            condor_sub = condor_script_dir / "condor_accumulation.sub"
            with open(condor_sub, "w") as f:
                f.write(f"executable            = {worker_sh}\n")
                f.write(f"arguments             = $(sample) {x509_path}\n")
                f.write(f"output                = {logs_base_dir}/$(sample)/postprocess/$(sample).$(ClusterId).out\n")
                f.write(f"error                 = {logs_base_dir}/$(sample)/postprocess/$(sample).$(ClusterId).err\n")
                f.write(f"log                   = {logs_base_dir}/$(sample)/postprocess/$(sample).$(ClusterId).log\n")
                f.write("should_transfer_files = YES\n")
                f.write("request_memory        = 16 GB\n")
                f.write("request_cpus          = 1\n")
                f.write("getenv                = True\n")
                f.write('+JobFlavour           = "longlunch"\n')
                f.write('+SingularityImage     = "/cvmfs/unpacked.cern.ch/registry.hub.docker.com/coffeateam/coffea-dask-almalinux9:2026.5.0-py3.13"\n')
                f.write(f"queue sample from {samples_txt}\n")

            sub_res = subprocess.run(["condor_submit", str(condor_sub)], capture_output=True, text=True, check=True)
            cluster_id = ""
            for line in sub_res.stdout.split("\n"):
                if "submitted to cluster" in line:
                    cluster_id = line.split("submitted to cluster")[-1].strip().replace(".", "")
                    break

            logging.info(f"Jobs submitted to HTCondor (ClusterId: {cluster_id}). Logs in {logs_base_dir}/<sample>/postprocess/")

            expected_files = {s: output_dir / f"{s}_accumulated.coffea" for s in samples_list}
            sample_file_counts = {s: len(grouped_outputs[s]) for s in samples_list}
            start_time = time.time()
            failed_samples = []

            with Live(refresh_per_second=2, screen=False) as live:
                stuck_counter = 0
                last_completed_count = 0

                while True:
                    completed_samples = []
                    for s, p in expected_files.items():
                        tmp_exists = (output_dir / f"{s}_accumulated.coffea.tmp").exists()
                        prog_exists = (output_dir / f"{s}_progress.txt").exists()
                        if p.exists() and not tmp_exists and not prog_exists:
                            completed_samples.append(s)

                    condor_statuses = get_condor_job_status(cluster_id, samples_list) if cluster_id else {}
                    elapsed = int(time.time() - start_time)

                    # Detección de trabajos colgados si HTCondor reporta Completed pero el archivo no existe
                    for s in samples_list:
                        if condor_statuses.get(s) == "Completed" and s not in completed_samples:
                            if s not in failed_samples:
                                failed_samples.append(s)

                    live.update(
                        build_live_table(
                            args.workflow,
                            args.year,
                            elapsed,
                            samples_list,
                            completed_samples,
                            condor_statuses,
                            sample_file_counts,
                            output_dir,
                            failed_samples,
                        )
                    )

                    if failed_samples:
                        break

                    if len(completed_samples) == len(samples_list):
                        break

                    time.sleep(2)

            if failed_samples:
                print("\n[ERROR] The following samples failed during execution:")
                for fs in failed_samples:
                    log_err_path = logs_base_dir / fs / "postprocess"
                    print(f"  - {fs} (Check logs in: {log_err_path})")
                raise RuntimeError("Accumulation failed for one or more datasets on HTCondor.")

            logging.info("All Condor accumulation jobs finished successfully!")

            # ---------------------------------------------------
            # REPORTE Y ELIMINACIÓN DE ARCHIVOS CORRUPTOS AL FINAL
            # ---------------------------------------------------
            all_corrupted_files = []
            for report_file in output_dir.glob("*_CORRUPTED.txt"):
                with open(report_file, "r") as rf:
                    lines = [line.strip() for line in rf if line.strip()]
                    all_corrupted_files.extend(lines)
                report_file.unlink()

            if all_corrupted_files:
                print("\n" + "=" * 80)
                print(" RESUMEN DE ARCHIVOS OMITIDOS Y ELIMINADOS DE EOS AL FINAL DE TODO:")
                print("=" * 80)
                for c_file in all_corrupted_files:
                    print(f"  - Eliminando: {c_file}")
                    try:
                        c_path = Path(c_file)
                        if c_path.exists():
                            c_path.unlink()
                    except Exception as err_del:
                        print(f"    (Error eliminando {c_file}: {err_del})")
                print("=" * 80 + "\n")

            time.sleep(1)
            for sample, path in expected_files.items():
                outputs[sample] = load_with_retry(str(path), max_retries=3)

        else:
            for sample, coffea_files in grouped_outputs.items():
                logging.info(f"Processing {sample}")
                for coffea_file in coffea_files:
                    try:
                        output = load_with_retry(coffea_file)
                        if output:
                            if sample not in outputs:
                                outputs[sample] = output
                            else:
                                outputs[sample] = accumulate([outputs[sample], output])
                    except Exception as e:
                        logging.warning(f"Omitiendo archivo corrupto local: {coffea_file}")
                    gc.collect()

        # ---------------------------------------------------
        # ESCALADO DE HISTOGRAMAS Y CUTFLOW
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

            xsec = dataset_config[sample]["xsec"]
            if args.kfactor:
                kfactor = kfactors[sample]
                if kfactor:
                    xsec = xsec * kfactor
            sumw = outputs[sample]["metadata"]["sumw"]

            weight = 1
            if dataset_config[sample]["era"] == "MC":
                weight = (luminosities[args.year] * xsec) / sumw

            report_str = f"{sample} xsec [pb]: {xsec} sumw: {sumw} weight: {weight}"
            if args.kfactor:
                report_str += f" k factor: {kfactors[sample]}"
            logging.info(report_str)

            histograms_to_scale = outputs[sample]["histograms"]
            for entry in histograms_to_scale:
                scaled_histograms[sample][entry] = histograms_to_scale[entry] * weight

            if args.save:
                save(scaled_histograms[sample], f"{output_dir}/{sample}.coffea")

            # scaled cutflow
            for category in categories:
                scaled_cutflows[sample][category] = {}
                if category in outputs[sample]["metadata"]:
                    for cut, nevents in outputs[sample]["metadata"][category][
                        "cutflow"
                    ].items():
                        scaled_cutflows[sample][category][cut] = nevents * weight

        # ---------------------------------------------------
        # AGRUPAR HISTOGRAMAS POR KEY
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

                save(
                    accumulate(scale_histograms_by_key[dataset_key]),
                    f"{output_dir}/{dataset_key}.coffea",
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
                print_header("Results report")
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
            print_header("Systematic uncertainty impact")
            syst_df = uncertainty_table(processed_histograms, args.workflow)
            syst_df.to_csv(f"{output_dir}/uncertainty_table.csv")
            logging.info(syst_df)
            logging.info("\n")

        for category in categories:
            logging.info(f"category: {category}")
            category_dir = output_dir / category
            if not category_dir.exists():
                category_dir.mkdir(parents=True, exist_ok=True)

            print_header("Cutflow")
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

                print_header("Results")
                logging.info(
                    combined_results.map(
                        lambda x: f"{x:.5f}" if pd.notnull(x) else ""
                    )
                )
                logging.info("\n")
                combined_results.to_csv(category_dir / f"results_{category}.csv")
                if not args.blind:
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
            print_header("Systematic uncertainty impact")
            syst_df = uncertainty_table(processed_histograms, args.workflow)
            syst_df.to_csv(f"{output_dir}/uncertainty_table.csv")
            logging.info(syst_df)
            logging.info("\n")

            print_header("Systematic uncertainty impact by process")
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
