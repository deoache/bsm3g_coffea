import argparse
from pathlib import Path

import correctionlib
import numpy as np
import uproot

from correctionlib import schemav2 as cs

REPO_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_DIR / "analysis" / "data"

CAMPAIGNS = {
    "2016preVFP": ("2016_UL_HIPM", "IsoMu24_or_IsoTkMu24", "abseta"),
    "2016postVFP": ("2016_UL", "IsoMu24_or_IsoTkMu24", "abseta"),
    "2017": ("2017_UL", "IsoMu27", "abseta"),
    "2018": ("2018_UL", "IsoMu24", "abseta"),
    "2022preEE": ("2022preEE", "IsoMu24", "abseta"),
    "2022postEE": ("2022postEE", "IsoMu24", "abseta"),
    "2023preBPix": ("2023preBPix", "IsoMu24", "abseta"),
    "2023postBPix": ("2023postBPix", "IsoMu24", "abseta"),
    "2024": ("2024", "IsoMu24", "eta"),
    "2025": ("2025", "IsoMu24", "eta"),
}

VALTYPES = ("nominal", "stat", "syst")

INPUTS = [
    cs.Variable(
        name="ValType",
        type="string",
        description="nominal/stat/syst",
    ),
    cs.Variable(
        name="Path",
        type="string",
        description="Trigger path",
    ),
    cs.Variable(
        name="eta",
        type="real",
        description="Muon pseudorapidity",
    ),
    cs.Variable(
        name="pt",
        type="real",
        description="Muon transverse momentum [GeV]",
    ),
]

OUTPUT = cs.Variable(
    name="weight",
    type="real",
    description="Efficiency or absolute uncertainty",
)


def read_histograms(root_file, hist_name, sample, year):
    """
    Read nominal efficiencies and absolute statistical
    and systematic uncertainties from ROOT histograms.
    """

    histograms = {
        "nominal": root_file[f"{hist_name}_efficiency{sample}"],
        "stat": root_file[f"{hist_name}_efficiency{sample}_stat"],
        "syst": root_file[f"{hist_name}_efficiency{sample}_syst"],
    }

    nominal_hist = histograms["nominal"]

    eta_edges = nominal_hist.axis(0).edges()
    pt_edges = nominal_hist.axis(1).edges()

    expected_shape = (
        len(eta_edges) - 1,
        len(pt_edges) - 1,
    )

    contents = {}

    for variation, histogram in histograms.items():

        # Ensure consistent binning across all variations.
        np.testing.assert_array_equal(
            histogram.axis(0).edges(),
            eta_edges,
        )

        np.testing.assert_array_equal(
            histogram.axis(1).edges(),
            pt_edges,
        )

        # Nominal efficiencies are stored as bin contents.
        # Uncertainties are stored as bin errors.
        if variation == "nominal":
            values = histogram.values(flow=False)
        else:
            if len(histogram.member("fSumw2")) == 0:
                raise ValueError(
                    f"{year} {sample} {variation}: "
                    "missing explicit histogram variances"
                )

            values = histogram.errors(flow=False)

        values = np.asarray(values, dtype=float)

        if values.shape != expected_shape:
            raise ValueError(
                f"{year} {sample} {variation}: "
                f"shape {values.shape}, "
                f"expected {expected_shape}"
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(f"{year} {sample} {variation}: " "non-finite values")

        if np.any(values < 0) or np.any(values > 1):
            raise ValueError(f"{year} {sample} {variation}: " "values outside [0, 1]")

        contents[variation] = values

    # Additional check for the particular 2022preEE
    # statistical uncertainty representation.
    if year == "2022preEE":
        np.testing.assert_allclose(
            histograms["stat"].values(flow=False),
            histograms["stat"].errors(flow=False),
            rtol=1e-6,
            atol=1e-10,
        )

    return eta_edges, pt_edges, contents


def build_correction(
    year,
    sample,
    trigger_path,
    eta_edges,
    pt_edges,
    contents,
    eta_mode,
):
    """
    Build a correctionlib correction preserving the
    existing ValType -> Path -> MultiBinning structure.
    """

    leaves = {}

    for variation in VALTYPES:

        leaves[variation] = cs.MultiBinning(
            nodetype="multibinning",
            inputs=["eta", "pt"],
            edges=[
                eta_edges.tolist(),
                pt_edges.tolist(),
            ],
            # ROOT axes are already ordered as (eta, pt).
            # Do not transpose the histogram contents.
            content=contents[variation].flatten(order="C").tolist(),
            flow="error",
        )

    data = cs.Category(
        nodetype="category",
        input="ValType",
        content=[
            cs.CategoryItem(
                key=variation,
                value=cs.Category(
                    nodetype="category",
                    input="Path",
                    content=[
                        cs.CategoryItem(
                            key=trigger_path,
                            value=leaves[variation],
                        )
                    ],
                ),
            )
            for variation in VALTYPES
        ],
    )

    name = "Muon-HLT-DataEff" if sample == "Data" else "Muon-HLT-McEff"

    return cs.Correction(
        name=name,
        description=(
            f"Muon HLT {sample} efficiencies and absolute "
            f"uncertainties for {year}. "
            f"Eta convention: {eta_mode}."
        ),
        version=3,
        inputs=INPUTS,
        output=OUTPUT,
        data=data,
    )


def validate_correction(
    correction,
    trigger_path,
    eta_edges,
    pt_edges,
    contents,
):
    """
    Validate every bin by evaluating the correction
    at the corresponding ROOT histogram bin center.
    """

    eta_centers = (eta_edges[:-1] + eta_edges[1:]) / 2

    pt_centers = (pt_edges[:-1] + pt_edges[1:]) / 2

    eta_grid, pt_grid = np.meshgrid(
        eta_centers,
        pt_centers,
        indexing="ij",
    )

    for variation in VALTYPES:

        evaluated = correction.evaluate(
            variation,
            trigger_path,
            eta_grid.flatten(order="C"),
            pt_grid.flatten(order="C"),
        )

        evaluated = np.asarray(evaluated).reshape(contents[variation].shape)

        np.testing.assert_allclose(
            evaluated,
            contents[variation],
            rtol=1e-12,
            atol=1e-12,
        )

        max_difference = np.max(np.abs(evaluated - contents[variation]))

        print(
            f"    {variation:8s}: "
            f"{evaluated.size:3d} bins validated, "
            f"max difference = {max_difference:.3e}"
        )


def build_year(year, output_dir):
    """
    Generate and validate the Data and MC corrections
    for a given data-taking campaign.
    """

    file_suffix, trigger, eta_mode = CAMPAIGNS[year]

    root_path = DATA_DIR / (
        f"Efficiencies_muon_generalTracks_Z_Run"
        f"{file_suffix}_SingleMuonTriggers.root"
    )

    trigger_path = f"NUM_{trigger}_DEN_CutBasedIdTight_and_PFIsoTight"

    hist_name = f"{trigger_path}_{eta_mode}_pt"

    print(f"\n{'=' * 80}")
    print(f"Campaign: {year}")
    print(f"Histogram: {hist_name}")
    print(f"{'=' * 80}")

    corrections = []
    validation_data = {}

    with uproot.open(root_path) as root_file:

        for sample in ("Data", "MC"):

            eta_edges, pt_edges, contents = read_histograms(
                root_file,
                hist_name,
                sample,
                year,
            )

            # Validate the expected eta convention.
            if eta_mode == "abseta" and eta_edges[0] < 0:
                raise ValueError(f"{year}: unexpected signed eta axis")

            if eta_mode == "eta" and not (eta_edges[0] < 0 < eta_edges[-1]):
                raise ValueError(f"{year}: expected signed eta axis")

            correction = build_correction(
                year,
                sample,
                trigger_path,
                eta_edges,
                pt_edges,
                contents,
                eta_mode,
            )

            corrections.append(correction)

            validation_data[correction.name] = (
                eta_edges,
                pt_edges,
                contents,
            )

    cset = cs.CorrectionSet(
        schema_version=2,
        description=(f"Muon HLT efficiencies and uncertainties " f"for {year}"),
        corrections=corrections,
    )

    json_content = cset.model_dump_json(
        indent=2,
        exclude_unset=True,
    )

    # Validate the serialized correction before writing.
    evaluator = correctionlib.CorrectionSet.from_string(json_content)

    for name, payload in validation_data.items():

        eta_edges, pt_edges, contents = payload

        print(f"\n  {name}")
        print(f"    eta range: {eta_edges[[0, -1]]}")
        print(f"    pt range:  {pt_edges[[0, -1]]}")

        validate_correction(
            evaluator[name],
            trigger_path,
            eta_edges,
            pt_edges,
            contents,
        )

    output_path = output_dir / (f"{year}_Muon_HLT_Eff.json")

    output_path.write_text(json_content + "\n")

    print(f"\nWritten: {output_path}")


def main():

    parser = argparse.ArgumentParser(
        description="Build and validate Muon HLT efficiencies"
    )

    parser.add_argument(
        "--year",
        choices=["all", *CAMPAIGNS],
        default="all",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "test" / "muon_trigger_eff",
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    years = CAMPAIGNS if args.year == "all" else [args.year]

    for year in years:
        build_year(year, args.output_dir)

    print("\nAll requested corrections successfully validated.")


if __name__ == "__main__":
    main()
