import json
import correctionlib
import numpy as np
import awkward as ak
from typing import Type
from pathlib import Path
from .utils import unflat_sf
from coffea.analysis_tools import Weights
from analysis.corrections import correction_files


class MuonCorrector:
    """
    Muon corrector class

    Parameters:
    -----------
    events:
        events collection
    weights:
        Weights object from coffea.analysis_tools
    year:
        Year of the dataset  {2016preVFP, 2016postVFP, 2017, 2018, 2022preEE, 2022postEE, 2023preBPix, 2023postBPix}
    variation:
        syst variation
    id_wp:
        ID working point {'loose', 'medium', 'tight'}
    iso_wp:
        Iso working point {'loose', 'medium', 'tight'}
    """

    def __init__(
        self,
        events,
        weights: Type[Weights],
        year: str = "2017",
        variation: str = "nominal",
        id_wp: str = "tight",
        iso_wp: str = "tight",
    ) -> None:
        self.events = events
        self.muons = events.selected_muons
        self.variation = variation
        self.id_wp = id_wp
        self.iso_wp = iso_wp

        # flat muon array
        self.flat_muons, self.muons_counts = ak.flatten(self.muons), ak.num(self.muons)

        # weights container
        self.weights = weights

        # define correction set
        self.cset = correctionlib.CorrectionSet.from_file(
            correction_files["muon"][year]
        )
        self.year = year
        year_key_map = {
            "2016preVFP": "2016",
            "2016postVFP": "2016",
            "2022preEE": "2022",
            "2022postEE": "2022",
            "2023preBPix": "2023",
            "2023postBPix": "2023",
        }
        self.year_key = year_key_map.get(year, year)
        self.run_key = "Run3" if self.year.startswith("202") else "Run2"

    def add_reco_weight(self):
        """
        add muon RECO scale factors to weights container
        """
        if self.run_key == "Run2":
            # get muons within SF binning
            muon_pt_mask = self.flat_muons.pt >= 40.0
            muon_eta_mask = np.abs(self.flat_muons.eta) < 2.4
            in_muon_mask = muon_pt_mask & muon_eta_mask
            in_muons = self.flat_muons.mask[in_muon_mask]

            # get muons pT and abseta (replace None values with some 'in-limit' value)
            muon_pt = ak.fill_none(in_muons.pt, 40.0)
            muon_eta = np.abs(ak.fill_none(in_muons.eta, 0.0))

            # 'id' scale factors names
            reco_corrections = {
                "2016preVFP": "NUM_TrackerMuons_DEN_genTracks",
                "2016postVFP": "NUM_TrackerMuons_DEN_genTracks",
                "2017": "NUM_TrackerMuons_DEN_genTracks",
                "2018": "NUM_TrackerMuons_DEN_genTracks",
            }
            # get nominal scale factors
            nominal_sf = unflat_sf(
                self.cset[reco_corrections[self.year]].evaluate(
                    muon_eta, muon_pt, "nominal"
                ),
                in_muon_mask,
                self.muons_counts,
            )
            if self.variation == "nominal":
                # get 'up' and 'down' scale factors
                up_sf = unflat_sf(
                    self.cset[reco_corrections[self.year]].evaluate(
                        muon_eta, muon_pt, "systup"
                    ),
                    in_muon_mask,
                    self.muons_counts,
                )
                down_sf = unflat_sf(
                    self.cset[reco_corrections[self.year]].evaluate(
                        muon_eta, muon_pt, "systdown"
                    ),
                    in_muon_mask,
                    self.muons_counts,
                )
                # add scale factors to weights container
                self.weights.add(
                    name=f"CMS_eff_m_reco_{self.year_key}",
                    weight=nominal_sf,
                    weightUp=up_sf,
                    weightDown=down_sf,
                )
            else:
                self.weights.add(
                    name=f"CMS_eff_m_reco_{self.year_key}",
                    weight=nominal_sf,
                )

    def add_id_weight(self):
        """
        add muon ID scale factors to weights container
        """
        # get muons within SF binning
        muon_pt_mask = (self.flat_muons.pt > 15.0) & (self.flat_muons.pt < 199.999)
        muon_eta_mask = np.abs(self.flat_muons.eta) < 2.39
        in_muon_mask = muon_pt_mask & muon_eta_mask
        in_muons = self.flat_muons.mask[in_muon_mask]

        # get muons pT and abseta (replace None values with some 'in-limit' value)
        muon_pt = ak.fill_none(in_muons.pt, 15.0)
        muon_eta = np.abs(ak.fill_none(in_muons.eta, 0.0))

        # 'id' scale factors names
        id_corrections = {
            "loose": "NUM_LooseID_DEN_TrackerMuons",
            "medium": "NUM_MediumID_DEN_TrackerMuons",
            "tight": "NUM_TightID_DEN_TrackerMuons",
        }
        # get nominal scale factors
        nominal_sf = unflat_sf(
            self.cset[id_corrections[self.id_wp]].evaluate(
                muon_eta, muon_pt, "nominal"
            ),
            in_muon_mask,
            self.muons_counts,
        )
        if self.variation == "nominal":
            # get 'up' and 'down' scale factors
            up_sf = unflat_sf(
                self.cset[id_corrections[self.id_wp]].evaluate(
                    muon_eta, muon_pt, "systup"
                ),
                in_muon_mask,
                self.muons_counts,
            )
            down_sf = unflat_sf(
                self.cset[id_corrections[self.id_wp]].evaluate(
                    muon_eta, muon_pt, "systdown"
                ),
                in_muon_mask,
                self.muons_counts,
            )
            # add scale factors to weights container
            self.weights.add(
                name=f"CMS_eff_m_id_{self.year_key}",
                weight=nominal_sf,
                weightUp=up_sf,
                weightDown=down_sf,
            )
        else:
            self.weights.add(
                name=f"CMS_eff_m_id_{self.year_key}",
                weight=nominal_sf,
            )

    def add_iso_weight(self):
        """
        add muon Iso (LooseRelIso with mediumID) scale factors to weights container
        """
        iso_corrections = {
            "Run2": {
                "loose": {
                    "loose": "NUM_LooseRelIso_DEN_LooseID",
                    "medium": None,
                    "tight": None,
                },
                "medium": {
                    "loose": "NUM_LooseRelIso_DEN_MediumID",
                    "medium": None,
                    "tight": "NUM_TightRelIso_DEN_MediumID",
                },
                "tight": {
                    "loose": "NUM_LooseRelIso_DEN_TightIDandIPCut",
                    "medium": None,
                    "tight": "NUM_TightRelIso_DEN_TightIDandIPCut",
                },
            },
            "Run3": {
                "loose": {
                    "loose": "NUM_LoosePFIso_DEN_LooseID",
                    "medium": "NUM_LoosePFIso_DEN_MediumID",
                    "tight": "NUM_LoosePFIso_DEN_TightID",
                },
                "medium": {
                    "loose": None,
                    "medium": None,
                    "tight": None,
                },
                "tight": {
                    "loose": None,
                    "medium": "NUM_TightPFIso_DEN_MediumID",
                    "tight": "NUM_TightPFIso_DEN_TightID",
                },
            },
        }
        correction_name = iso_corrections[self.run_key][self.id_wp][self.iso_wp]
        assert correction_name, "No Iso SF's available"

        # get 'in-limits' muons
        muon_pt_mask = self.flat_muons.pt > (29.0 if self.run_key == "Run2" else 15.0)
        muon_eta_mask = np.abs(self.flat_muons.eta) < 2.39
        in_muon_mask = muon_pt_mask & muon_eta_mask
        in_muons = self.flat_muons.mask[in_muon_mask]

        # get muons pT and abseta (replace None values with some 'in-limit' value)
        muon_pt = ak.fill_none(in_muons.pt, 29.0)
        muon_eta = np.abs(ak.fill_none(in_muons.eta, 0.0))

        # get nominal scale factors
        nominal_sf = unflat_sf(
            self.cset[correction_name].evaluate(muon_eta, muon_pt, "nominal"),
            in_muon_mask,
            self.muons_counts,
        )
        if self.variation == "nominal":
            # get 'up' and 'down' scale factors
            up_sf = unflat_sf(
                self.cset[correction_name].evaluate(muon_eta, muon_pt, "systup"),
                in_muon_mask,
                self.muons_counts,
            )
            down_sf = unflat_sf(
                self.cset[correction_name].evaluate(muon_eta, muon_pt, "systdown"),
                in_muon_mask,
                self.muons_counts,
            )
            # add scale factors to weights container
            self.weights.add(
                name=f"CMS_eff_m_iso_{self.year_key}",
                weight=nominal_sf,
                weightUp=up_sf,
                weightDown=down_sf,
            )
        else:
            self.weights.add(
                name=f"CMS_eff_m_iso_{self.year_key}",
                weight=nominal_sf,
            )

    def add_triggeriso_weight(self) -> None:
        """
        Add isolated muon trigger scale factors.

        Single-muon events:
            Use the official MUO POG scale factors and uncertainties.

        Double-muon events:
            Compute the event-level scale factor from the Data and MC
            trigger efficiencies, assuming independent trigger decisions
            for the two muons.

            Local efficiency payloads use:
                - abs(eta) for Run2 and 2022-2023.
                - signed eta for 2024-2025.
        """

        assert (
            self.id_wp == "tight" and self.iso_wp == "tight"
        ), "Muon trigger SFs are only available for tight ID and Iso"

        # --------------------------------------------------------------
        # Validate event multiplicity
        # --------------------------------------------------------------
        if ak.all(self.muons_counts == 1):
            kind = "single"

        elif ak.all(self.muons_counts == 2):
            kind = "double"

        else:
            raise ValueError(
                "Muon trigger SFs require exactly one or exactly two "
                "selected muons per event, with a consistent multiplicity."
            )

        # --------------------------------------------------------------
        # Trigger correction names
        # --------------------------------------------------------------
        sfs_keys = {
            "2016preVFP": "NUM_IsoMu24_or_IsoTkMu24_DEN_CutBasedIdTight_and_PFIsoTight",
            "2016postVFP": "NUM_IsoMu24_or_IsoTkMu24_DEN_CutBasedIdTight_and_PFIsoTight",
            "2017": "NUM_IsoMu27_DEN_CutBasedIdTight_and_PFIsoTight",
            "2018": "NUM_IsoMu24_DEN_CutBasedIdTight_and_PFIsoTight",
            "2022preEE": "NUM_IsoMu24_DEN_CutBasedIdTight_and_PFIsoTight",
            "2022postEE": "NUM_IsoMu24_DEN_CutBasedIdTight_and_PFIsoTight",
            "2023preBPix": "NUM_IsoMu24_DEN_CutBasedIdTight_and_PFIsoTight",
            "2023postBPix": "NUM_IsoMu24_DEN_CutBasedIdTight_and_PFIsoTight",
            "2024": "NUM_IsoMu24_DEN_CutBasedIdTight_and_PFIsoTight",
            "2025": "NUM_IsoMu24_DEN_CutBasedIdTight_and_PFIsoTight",
        }

        correction_name = sfs_keys[self.year]
        weight_name = f"CMS_eff_m_trigger_{self.year_key}"

        # --------------------------------------------------------------
        # Identify muons eligible for the trigger.
        #
        # Preserve the existing analysis thresholds.
        # --------------------------------------------------------------
        pt_threshold = 29.0 if self.run_key == "Run2" else 26.0

        in_muon_mask = (self.flat_muons.pt > pt_threshold) & (
            np.abs(self.flat_muons.eta) < 2.399
        )

        in_muon_mask = ak.fill_none(in_muon_mask, False)

        in_muons = self.flat_muons.mask[in_muon_mask]

        # Replace masked inputs with valid dummy values.
        # Their contributions will be removed after evaluation.
        muon_pt = ak.fill_none(in_muons.pt, 29.0)
        muon_eta = ak.fill_none(in_muons.eta, 0.0)

        # --------------------------------------------------------------
        # Single-muon events: official MUO POG scale factors
        # --------------------------------------------------------------
        if kind == "single":

            # Official corrections use absolute pseudorapidity,
            # preserving the existing implementation.
            muon_abseta = np.abs(muon_eta)

            correction = self.cset[correction_name]

            nominal_sf = unflat_sf(
                correction.evaluate(
                    muon_abseta,
                    muon_pt,
                    "nominal",
                ),
                in_muon_mask,
                self.muons_counts,
            )

            if self.variation == "nominal":

                up_sf = unflat_sf(
                    correction.evaluate(
                        muon_abseta,
                        muon_pt,
                        "systup",
                    ),
                    in_muon_mask,
                    self.muons_counts,
                )

                down_sf = unflat_sf(
                    correction.evaluate(
                        muon_abseta,
                        muon_pt,
                        "systdown",
                    ),
                    in_muon_mask,
                    self.muons_counts,
                )

        # --------------------------------------------------------------
        # Double-muon events: local trigger efficiency payloads
        # --------------------------------------------------------------
        else:

            # The 2024 and 2025 efficiency maps use signed eta.
            # Earlier campaigns use absolute eta.
            if self.year not in ("2024", "2025"):
                muon_eta = np.abs(muon_eta)

            # Preserve the contribution of high-pT muons by evaluating
            # them inside the last calibrated pT bin.
            upper_limit = (
                499.99 if self.year in ("2022preEE", "2024", "2025") else 199.99
            )

            muon_pt = np.minimum(muon_pt, upper_limit)

            # Load the local trigger efficiency corrections.
            double_cset = correctionlib.CorrectionSet.from_file(
                correction_files["muon_hlt"][self.year]
            )

            def evaluate_efficiency(sample, variation="nominal"):
                """
                Evaluate the efficiency or absolute uncertainty
                for each selected muon and restore event structure.
                """

                correction = double_cset[f"Muon-HLT-{sample}Eff"]

                values = correction.evaluate(
                    variation,
                    correction_name,
                    muon_eta,
                    muon_pt,
                )

                # Muons outside the trigger selection must have
                # zero efficiency and zero uncertainty.
                values = ak.where(
                    in_muon_mask,
                    values,
                    0.0,
                )

                # Validate the physical range.
                if ak.any(~np.isfinite(values) | (values < 0.0) | (values > 1.0)):
                    raise ValueError(
                        f"Invalid muon trigger {variation} values "
                        f"for {sample} in {self.year}."
                    )

                return ak.unflatten(
                    values,
                    self.muons_counts,
                )

            def event_efficiency(efficiencies):
                """
                Event efficiency for the logical OR of the
                single-muon trigger decisions.
                """

                return 1.0 - ak.prod(
                    1.0 - efficiencies,
                    axis=1,
                )

            def event_scale_factor(data_eff, mc_eff):
                """
                Compute the event-level Data/MC efficiency ratio.
                """

                if ak.any((mc_eff == 0.0) & (data_eff > 0.0)):
                    raise ValueError(
                        "Muon trigger efficiency is zero in MC " "but nonzero in Data."
                    )

                valid_mask = mc_eff > 0.0

                safe_mc_eff = ak.where(
                    valid_mask,
                    mc_eff,
                    1.0,
                )

                # Preserve the existing unity-weight convention
                # when both Data and MC efficiencies are zero.
                return ak.where(
                    valid_mask,
                    data_eff / safe_mc_eff,
                    1.0,
                )

            # ----------------------------------------------------------
            # Nominal per-muon efficiencies
            # ----------------------------------------------------------
            data_eff = evaluate_efficiency("Data")
            mc_eff = evaluate_efficiency("Mc")

            # ----------------------------------------------------------
            # Nominal event-level efficiencies
            # ----------------------------------------------------------
            full_data_eff = event_efficiency(data_eff)
            full_mc_eff = event_efficiency(mc_eff)

            nominal_sf = event_scale_factor(
                full_data_eff,
                full_mc_eff,
            )

            # ----------------------------------------------------------
            # Trigger efficiency uncertainties
            #
            # The corrected payloads now provide valid statistical
            # and systematic uncertainties.
            #
            # Keep neutral variations until the correlation model
            # has been established and validated.
            # ----------------------------------------------------------
            if self.variation == "nominal":
                up_sf = nominal_sf
                down_sf = nominal_sf

        # --------------------------------------------------------------
        # Register event weights
        # --------------------------------------------------------------
        if self.variation == "nominal":

            self.weights.add(
                name=weight_name,
                weight=nominal_sf,
                weightUp=up_sf,
                weightDown=down_sf,
            )

        else:

            self.weights.add(
                name=weight_name,
                weight=nominal_sf,
            )
