"""Build validated b-tagging efficiency lookups and plots."""

import argparse
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))
import yaml
import numpy as np
import mplhep as hep
import matplotlib.pyplot as plt
from coffea import util
from coffea import processor
from matplotlib.lines import Line2D
from hist.intervals import ratio_uncertainty
from matplotlib.offsetbox import AnchoredText
from coffea.lookup_tools.dense_lookup import dense_lookup
from analysis.workflows.config import WorkflowConfigBuilder
import os


def get_eff_sf(eff_hist, wp, eta_region, jet_flavor, category):
    flavor_tags = {"light": 0, "c": 1, "b": 2}
    selector = {"jet_flavor": flavor_tags[jet_flavor]}
    if eta_region == "barrel":
        selector.update({"jet_abseta": slice(0.0j, 1.3j, sum)})
    else:
        selector.update({"jet_abseta": slice(1.3j, 2.5j, sum)})

    selector_numerator = {**selector, f"jet_pass_{wp}_wp": True}
    selector_denominator = {**selector, f"jet_pass_{wp}_wp": sum}

    if "category" in eff_hist[f"eff_{wp}"].axes.name:
        selector_numerator.update({"category": category})
        selector_denominator.update({"category": category})

    numerator = eff_hist[f"eff_{wp}"][selector_numerator]
    denominator = eff_hist[f"eff_{wp}"][selector_denominator]
    num, den = numerator.values(), denominator.values()
    valid = np.isfinite(num) & np.isfinite(den) & (den > 0) & (num >= 0) & (num <= den)
    efficiency = np.divide(num, den, out=np.full(num.shape, np.nan), where=valid)

    centers = numerator.axes[0].centers
    edges = numerator.axes[0].edges
    xerr = edges[1:] - edges[:-1]
    yerr = ratio_uncertainty(
        num=np.where(valid, num, 0.0),
        denom=np.where(valid, den, 1.0),
        uncertainty_type="efficiency",
    )

    return efficiency, centers, xerr, np.where(valid[None, :], yerr, np.nan)


def build_lookups(btag_eff_hist, categories, year):
    # Validate all lookups before writing any of them.
    lookups = {}
    for category in categories:
        for wp in ("loose", "medium", "tight"):
            hist_wp = btag_eff_hist[f"eff_{wp}"]
            numerator_selector = {f"jet_pass_{wp}_wp": True}
            denominator_selector = {f"jet_pass_{wp}_wp": sum}
            if "category" in hist_wp.axes.name:
                numerator_selector["category"] = category
                denominator_selector["category"] = category
            numerator = hist_wp[numerator_selector]
            denominator = hist_wp[denominator_selector]
            num, den = numerator.values(), denominator.values()
            invalid = (
                ~np.isfinite(num)
                | ~np.isfinite(den)
                | (den <= 0)
                | (num < 0)
                | (num > den)
            )
            if np.any(invalid):
                raise ValueError(
                    f"Invalid bins for {year}/{category}/{wp}: {np.argwhere(invalid).tolist()}"
                )
            efficiency = num / den
            expected_axes = ("jet_pt", "jet_abseta", "jet_flavor")
            if set(numerator.axes.name) != set(expected_axes):
                raise ValueError(f"Unexpected axes: {numerator.axes.name}")
            # Match the argument order used by BTagCorrector.
            order = [numerator.axes.name.index(name) for name in expected_axes]
            axes = [numerator.axes[i] for i in order]
            if axes[-1].size != 3:
                raise ValueError("Expected three jet flavor bins")
            lookup = dense_lookup(
                efficiency.transpose(order),
                (axes[0].edges, axes[1].edges, np.array([0.0, 4.0, 5.0, 6.0])),
            )
            lookups[category, wp] = lookup

    return lookups


def plot_efficiencies(btag_eff_hist, categories, workflow, year, plots_dir, show=False):
    hep.style.use(hep.style.CMS)
    with open(REPO_DIR / "analysis/postprocess/luminosity.yaml", "r") as f:
        luminosities = yaml.safe_load(f)
    with open(REPO_DIR / "analysis/postprocess/style.yaml", "r") as f:
        style = yaml.safe_load(f)
    plt.rcParams.update(style["rcParams"])
    run = "2" if year.startswith("201") else "3"
    energy = "13" if run == "2" else "13.6"
    tagger_map = {
        "2": "deepJet",
        "3": "UParTAK4" if year in ("2024", "2025") else "ParticleNet",
    }
    plots_dir.mkdir(parents=True, exist_ok=True)
    for category in categories:
        for wp in ("loose", "medium", "tight"):
            # plot b-tagging efficiencies
            eff_barrel_light, centers, xerr_barrel_light, yerr_barrel_light = (
                get_eff_sf(
                    btag_eff_hist,
                    wp=wp,
                    eta_region="barrel",
                    jet_flavor="light",
                    category=category,
                )
            )
            eff_barrel_c, centers, xerr_barrel_c, yerr_barrel_c = get_eff_sf(
                btag_eff_hist,
                wp=wp,
                eta_region="barrel",
                jet_flavor="c",
                category=category,
            )
            eff_barrel_b, centers, xerr_barrel_b, yerr_barrel_b = get_eff_sf(
                btag_eff_hist,
                wp=wp,
                eta_region="barrel",
                jet_flavor="b",
                category=category,
            )

            eff_endcap_light, centers, xerr_endcap_light, yerr_endcap_light = (
                get_eff_sf(
                    btag_eff_hist,
                    wp=wp,
                    eta_region="endcap",
                    jet_flavor="light",
                    category=category,
                )
            )
            eff_endcap_c, centers, xerr_endcap_c, yerr_endcap_c = get_eff_sf(
                btag_eff_hist,
                wp=wp,
                eta_region="endcap",
                jet_flavor="c",
                category=category,
            )
            eff_endcap_b, centers, xerr_endcap_b, yerr_endcap_b = get_eff_sf(
                btag_eff_hist,
                wp=wp,
                eta_region="endcap",
                jet_flavor="b",
                category=category,
            )

            fig, ax = plt.subplots(figsize=(10, 9))
            errorbar_container1 = ax.errorbar(
                centers,
                eff_barrel_light,
                xerr=xerr_barrel_light / 2,
                yerr=yerr_barrel_light,
                fmt="ro",
                elinewidth=1,
                linestyle="solid",
                linewidth=0,
                markersize=6,
            )
            errorbar_container2 = ax.errorbar(
                centers,
                eff_barrel_c,
                xerr=xerr_barrel_c / 2,
                yerr=yerr_barrel_c,
                fmt="bo",
                elinewidth=1,
                linestyle="solid",
                linewidth=0,
                markersize=6,
            )
            errorbar_container3 = ax.errorbar(
                centers,
                eff_barrel_b,
                xerr=xerr_barrel_b / 2,
                yerr=yerr_barrel_b,
                fmt="go",
                elinewidth=1,
                linestyle="solid",
                linewidth=0,
                markersize=6,
            )

            errorbar_container4 = ax.errorbar(
                centers,
                eff_endcap_light,
                xerr=xerr_endcap_light / 2,
                yerr=yerr_endcap_light,
                fmt="rs",
                elinewidth=1,
                linewidth=0,
                markersize=6,
            )
            errorbar_container5 = ax.errorbar(
                centers,
                eff_endcap_c,
                xerr=xerr_endcap_c / 2,
                yerr=yerr_endcap_c,
                fmt="bs",
                elinewidth=1,
                linewidth=0,
                markersize=6,
            )
            errorbar_container6 = ax.errorbar(
                centers,
                eff_endcap_b,
                xerr=xerr_endcap_b / 2,
                yerr=yerr_endcap_b,
                fmt="gs",
                elinewidth=1,
                linewidth=0,
                markersize=6,
            )
            for bar in errorbar_container4[2]:
                bar.set_linestyle(":")
                bar.set_linewidth(2)
            for bar in errorbar_container5[2]:
                bar.set_linestyle(":")
                bar.set_linewidth(2)
            for bar in errorbar_container6[2]:
                bar.set_linestyle(":")
                bar.set_linewidth(2)

            legend_elements = [
                Line2D(
                    [0],
                    [0],
                    color="g",
                    linewidth=2,
                    linestyle="-",
                    marker="o",
                    markersize=6,
                    label="B (barrel)",
                ),
                Line2D(
                    [0],
                    [0],
                    color="b",
                    linewidth=2,
                    linestyle="-",
                    marker="o",
                    markersize=6,
                    label="C (barrel)",
                ),
                Line2D(
                    [0],
                    [0],
                    color="r",
                    linewidth=2,
                    linestyle="-",
                    marker="o",
                    markersize=6,
                    label="Light (barrel)",
                ),
                Line2D(
                    [0],
                    [0],
                    color="g",
                    linewidth=2,
                    linestyle=":",
                    marker="s",
                    markersize=6,
                    label="B (endcap)",
                ),
                Line2D(
                    [0],
                    [0],
                    color="b",
                    linewidth=2,
                    linestyle=":",
                    marker="s",
                    markersize=6,
                    label="C (endcap)",
                ),
                Line2D(
                    [0],
                    [0],
                    color="r",
                    linewidth=2,
                    linestyle=":",
                    marker="s",
                    markersize=6,
                    label="Light (endcap)",
                ),
            ]
            ax.legend(
                handles=legend_elements,
                loc="upper right",
                handlelength=3,
                handleheight=3,
                fontsize=15,
                ncols=2,
            )
            ax.set(
                ylim=(0, 1.4),
                ylabel="B-tagging efficiency",
                xlabel="Jet $p_T$ [GeV]",
            )
            at = AnchoredText(
                f"{workflow.replace('btag_eff_', '').replace('_', ' ')} ({category})\n{tagger_map[run]}\n{wp.capitalize()} WP",
                loc="upper left",
                frameon=False,
                prop={"size": 16},
            )
            at.txt._text.set_multialignment("center")
            ax.add_artist(at)
            hep.cms.label(
                ax=ax,
                lumi=round(luminosities[year] * 1e-3, 1),
                com=energy,
                data=True,
                year=year,
            )

            ax.text(
                0.1,
                1.00,
                r"$\mathit{Simulation}$",
                verticalalignment="bottom",
                horizontalalignment="left",
                transform=ax.transAxes,
                fontsize=18,
            )
            fig.savefig(plots_dir / f"{workflow}_{wp}_{category}_{year}.pdf")
            if show:
                plt.show()
            plt.close(fig)


def run(workflow, year, input_path=None, write_production=False, show=False):
    user = os.getenv("USER") or os.getlogin()
    config = WorkflowConfigBuilder(workflow=workflow).build_workflow_config()
    categories = list(config.event_selection["categories"])
    if input_path is None:
        input_path = f"/eos/user/{user[0]}/{user}/bsm3g_coffea_outputs/{workflow}/{year}/{year}_processed_histograms.coffea"
    histograms = processor.accumulate(util.load(str(input_path)).values())
    lookups = build_lookups(histograms, categories, year)
    output_dir = REPO_DIR / (
        "analysis/data/btag_efficiencies"
        if write_production
        else "test/btag_efficiencies"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for (category, wp), lookup in lookups.items():
        path = output_dir / f"{workflow}_{wp}_{category}_{year}.coffea"
        util.save(lookup, str(path))
        print(f"Saved: {path}")
    plot_efficiencies(
        histograms,
        categories,
        workflow,
        year,
        REPO_DIR / "notebooks/plots/btag_eff",
        show=show,
    )
    return lookups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--year", required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument(
        "--write-production",
        action="store_true",
        help="Overwrite production payloads explicitly",
    )
    args = parser.parse_args()
    run(args.workflow, args.year, args.input, args.write_production)


if __name__ == "__main__":
    main()
