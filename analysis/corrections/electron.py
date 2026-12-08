import json
import copy
import correctionlib
import numpy as np
import awkward as ak
import importlib.resources
from typing import Type
from pathlib import Path
from .utils import unflat_sf
from coffea.analysis_tools import Weights
from analysis.corrections import correction_files


class ElectronCorrector:
    """
    Electron corrector class

    Parameters:
    -----------
    events:
        events collection
    weights:
        Weights object from coffea.analysis_tools
    year:
        Year of the dataset {2016preVFP, 2016postVFP, 2017, 2018, 2022preEE, 2022postEE, 2023preBPix, 2023postBPix}
    variation:
        if 'nominal' (default) add 'nominal', 'up' and 'down'
        variations to weights container. else, add only 'nominal' weights.
    """

    def __init__(
        self,
        events: ak.Array,
        weights: Type[Weights],
        year: str = "2017",
        variation: str = "nominal",
    ) -> None:
        self.electrons = events.selected_electrons
        self.variation = variation

        # flat electrons array
        self.flat_electrons, self.electrons_counts = ak.flatten(
            events.selected_electrons
        ), ak.num(events.selected_electrons)
        # weights container
        self.weights = weights

        # define correction set
        self.cset = correctionlib.CorrectionSet.from_file(
            correction_files["electron"][year]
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
        self.run_key = "Run3" if self.year_key.startswith("202") else "Run2"

        # set id working points map
        self.id_map = {
            "wp80iso": "wp80iso",
            "wp90iso": "wp90iso",
            "wp80noiso": "wp80noiso",
            "wp90noiso": "wp90noiso",
            "loose": "Loose",
            "medium": "Medium",
            "tight": "Tight",
            "veto": "Veto",
        }

        self.year_map = {
            "2016preVFP": "2016preVFP",
            "2016postVFP": "2016postVFP",
            "2017": "2017",
            "2018": "2018",
            "2022postEE": "2022Re-recoE+PromptFG",
            "2022preEE": "2022Re-recoBCD",
            "2023preBPix": "2023PromptC",
            "2023postBPix": "2023PromptD",
            "2024": "2024Prompt",
            "2025": "2025Prompt",
        }

    @staticmethod
    def _evaluate(correction, args, phi=None):
        """Append phi only when required by the payload signature."""
        inputs = correction.inputs
        if len(inputs) == len(args) + 1 and inputs[-1].name.lower() == "phi":
            if phi is None:
                raise ValueError(f"Missing phi for {correction.name}")
            args = [*args, phi]
        if len(inputs) != len(args):
            raise ValueError(
                f"Unexpected input signature for {correction.name}: "
                f"{[i.name for i in inputs]}"
            )
        return correction.evaluate(*args)

    def add_id_weight(self, id_working_point: str) -> None:
        """
        add electron identification scale factors to weights container

        Parameters:
        -----------
            id_working_point:
                Working point {'Loose', 'Medium', 'Tight', 'wp80iso', 'wp80noiso', 'wp90iso', 'wp90noiso'}
        """
        # get 'in-limits' electrons
        electron_pt_mask = (self.flat_electrons.pt > 10.0) & (
            self.flat_electrons.pt < 499.999
        )  # potential problems with pt > 500 GeV
        in_electrons_mask = electron_pt_mask
        in_electrons = self.flat_electrons.mask[in_electrons_mask]

        # get electrons transverse momentum and pseudorapidity (replace None values with some 'in-limit' value)
        electron_pt = ak.fill_none(in_electrons.pt, 10.0)
        electron_eta = ak.fill_none(in_electrons.eta + in_electrons.deltaEtaSC, 0.0)
        electron_phi = ak.fill_none(in_electrons.phi, 0)

        # get nominal scale factors
        cset_args = [
            self.year_map[self.year],
            "sf",
            self.id_map[id_working_point],
            electron_eta,
            electron_pt,
        ]

        id_key = "UL-Electron-ID-SF" if self.run_key == "Run2" else "Electron-ID-SF"
        nominal_sf = unflat_sf(
            self._evaluate(self.cset[id_key], cset_args, electron_phi),
            in_electrons_mask,
            self.electrons_counts,
        )
        if self.variation == "nominal":
            # get 'up' and 'down' scale factors
            cset_args_up = [
                self.year_map[self.year],
                "sfup",
                self.id_map[id_working_point],
                electron_eta,
                electron_pt,
            ]
            cset_args_down = [
                self.year_map[self.year],
                "sfdown",
                self.id_map[id_working_point],
                electron_eta,
                electron_pt,
            ]

            up_sf = unflat_sf(
                self._evaluate(self.cset[id_key], cset_args_up, electron_phi),
                in_electrons_mask,
                self.electrons_counts,
            )
            down_sf = unflat_sf(
                self._evaluate(self.cset[id_key], cset_args_down, electron_phi),
                in_electrons_mask,
                self.electrons_counts,
            )
            # add scale factors to weights container
            self.weights.add(
                name=f"CMS_eff_e_id_{self.year_key}",
                weight=nominal_sf,
                weightUp=up_sf,
                weightDown=down_sf,
            )
        else:
            self.weights.add(
                name=f"CMS_eff_e_id_{self.year_key}",
                weight=nominal_sf,
            )

    def add_reco_weight(self, reco: str) -> None:
        """
        add electron reconstruction scale factors to weights container

        reco: {RecoAbove20, RecoBelow20, Reco20to75, RecoAbove75}
        """
        electron_pt_mask = {
            "Run2": {
                "RecoAbove20": (self.flat_electrons.pt > 20)
                & (self.flat_electrons.pt < 499.999),
                "RecoBelow20": (self.flat_electrons.pt > 10)
                & (self.flat_electrons.pt < 20),
            },
            "Run3": {
                "RecoBelow20": (self.flat_electrons.pt > 10.0)
                & (self.flat_electrons.pt < 20.0),
                "Reco20to75": (self.flat_electrons.pt > 20.0)
                & (self.flat_electrons.pt < 75.0),
                "RecoAbove75": self.flat_electrons.pt > 75,
            },
        }
        var_naming_map = {
            "RecoBelow20": f"CMS_eff_e_reco_below20_{self.year_key}",
            "RecoAbove20": f"CMS_eff_e_reco_above20_{self.year_key}",
            "Reco20to75": f"CMS_eff_e_reco_20to75_{self.year_key}",
            "RecoAbove75": f"CMS_eff_e_reco_above75_{self.year_key}",
        }
        # get 'in-limits' electrons
        in_electrons_mask = electron_pt_mask[self.run_key][reco]
        in_electrons = self.flat_electrons.mask[in_electrons_mask]

        # get electrons transverse momentum and pseudorapidity (replace None values with some 'in-limit' value)
        electrons_pt_limits = {
            "RecoAbove20": 21,
            "RecoBelow20": 15,
            "Reco20to75": 30,
            "RecoAbove75": 80,
        }
        electron_pt = ak.fill_none(in_electrons.pt, electrons_pt_limits[reco])
        electron_eta = ak.fill_none(in_electrons.eta + in_electrons.deltaEtaSC, 0.0)
        electron_phi = ak.fill_none(in_electrons.phi, 0.0)

        # get nominal scale factors
        cset_args = [
            self.year_map[self.year],
            "sf",
            reco,
            electron_eta,
            electron_pt,
        ]

        id_key = "UL-Electron-ID-SF" if self.run_key == "Run2" else "Electron-ID-SF"
        nominal_sf = unflat_sf(
            self._evaluate(self.cset[id_key], cset_args, electron_phi),
            in_electrons_mask,
            self.electrons_counts,
        )
        if self.variation == "nominal":
            # get 'up' and 'down' scale factors
            cset_args_up = [
                self.year_map[self.year],
                "sfup",
                reco,
                electron_eta,
                electron_pt,
            ]
            cset_args_down = [
                self.year_map[self.year],
                "sfdown",
                reco,
                electron_eta,
                electron_pt,
            ]

            up_sf = unflat_sf(
                self._evaluate(self.cset[id_key], cset_args_up, electron_phi),
                in_electrons_mask,
                self.electrons_counts,
            )
            down_sf = unflat_sf(
                self._evaluate(self.cset[id_key], cset_args_down, electron_phi),
                in_electrons_mask,
                self.electrons_counts,
            )
            # add scale factors to weights container
            self.weights.add(
                name=var_naming_map[reco],
                weight=nominal_sf,
                weightUp=up_sf,
                weightDown=down_sf,
            )
        else:
            self.weights.add(
                name=var_naming_map[reco],
                weight=nominal_sf,
            )

    def add_hlt_weights(self, id_wp):
        """Single-electron trigger OR efficiency ratio for each event.

        The 2025 trigger uses the 2024 calibration provisionally.
        Assumes independent trigger responses for eligible electrons.
        """
        allowed = {"Run2": ("wp80iso",), "Run3": ("wp80iso", "loose")}
        if id_wp not in allowed[self.run_key]:
            raise ValueError(
                f"Unsupported electron trigger ID {id_wp} for {self.run_key}"
            )

        hlt_year = "2024" if self.year == "2025" else self.year
        if self.run_key == "Run3":
            threshold = 25.0  # Preserve existing calibration lower bound.
            eta = self.flat_electrons.eta
            wp = {
                "wp80iso": "HLT_SF_Ele30_MVAiso80ID",
                "loose": "HLT_SF_Ele30_LooseID",
            }[id_wp]
            cset = correctionlib.CorrectionSet.from_file(
                correction_files["electron_hlt"][hlt_year]
            )
            data_corr = cset["Electron-HLT-DataEff"]
            mc_corr = cset["Electron-HLT-McEff"]
            prefix = [self.year_map[hlt_year], "nom", wp]
        else:
            paths = {
                "2016preVFP": "Ele27_WPTight_Gsf_OR_Photon175",
                "2016postVFP": "Ele27_WPTight_Gsf_OR_Photon175",
                "2017": "Ele35_WPTight_Gsf_OR_Photon200",
                "2018": "Ele32_WPTight_Gsf",
            }
            threshold = {
                "2016preVFP": 27.0,
                "2016postVFP": 27.0,
                "2017": 35.0,
                "2018": 32.0,
            }[hlt_year]
            eta = self.flat_electrons.eta + self.flat_electrons.deltaEtaSC
            data_set = correctionlib.CorrectionSet.from_file(
                correction_files["electron_hlt_dataeff"][hlt_year]
            )
            mc_set = correctionlib.CorrectionSet.from_file(
                correction_files["electron_hlt_mceff"][hlt_year]
            )
            data_corr = data_set[f"HLT_DataEff_{paths[hlt_year]}_MVAiso80ID"]
            mc_corr = mc_set[f"HLT_MCEff_{paths[hlt_year]}_MVAiso80ID"]
            prefix = []

        pt = self.flat_electrons.pt
        eligible = (pt > threshold) & (np.abs(eta) < 2.5)
        # Preserve Run2 upper calibration bound by evaluating at its edge.
        eval_pt = np.minimum(pt, 499.9) if self.run_key == "Run2" else pt
        eval_pt = ak.where(eligible, eval_pt, threshold + 1.0)
        eval_eta = ak.where(eligible, eta, 0.0)
        eval_phi = ak.where(eligible, self.flat_electrons.phi, 0.0)

        def event_eff(correction):
            eff = self._evaluate(correction, [*prefix, eval_eta, eval_pt], eval_phi)
            eff = ak.where(eligible, eff, 0.0)
            if not ak.all(np.isfinite(eff) & (eff >= 0.0) & (eff <= 1.0)):
                raise ValueError(f"Invalid trigger efficiencies in {correction.name}")
            return 1.0 - ak.prod(1.0 - ak.unflatten(eff, self.electrons_counts), axis=1)

        data_eff = ak.to_numpy(event_eff(data_corr))
        mc_eff = ak.to_numpy(event_eff(mc_corr))
        if np.any((mc_eff == 0.0) & (data_eff > 0.0)):
            raise ValueError("Positive data trigger efficiency with zero MC efficiency")
        nominal_sf = np.divide(
            data_eff, mc_eff, out=np.ones_like(data_eff), where=mc_eff > 0.0
        )
        self.weights.add(name=f"CMS_eff_e_trigger_{self.year_key}", weight=nominal_sf)
