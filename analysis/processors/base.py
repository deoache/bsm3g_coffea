import copy
import warnings
import numpy as np
import awkward as ak
from coffea import processor
from coffea.analysis_tools import PackedSelection, Weights
from analysis.utils import dump_parquet
from analysis.workflows.config import WorkflowConfigBuilder
from analysis.histograms import HistBuilder, fill_histograms
from analysis.corrections import (
    object_corrector_manager,
    weight_manager,
)
from analysis.selections import (
    ObjectSelector,
    get_lumi_mask,
    get_trigger_mask,
    get_trigger_match_mask,
    get_metfilters_mask,
    get_stitching_mask,
    get_hemcleaning_mask,
)


def update(events, collections):
    """Return a copy of the events array with the specified collections replaced."""
    out = events
    for name, value in collections.items():
        out = ak.with_field(out, value, name)
    return out


class BaseProcessor(processor.ProcessorABC):
    def __init__(
        self,
        workflow: str,
        year: str,
        output_format: str,
        output_location: str,
        mode="virtual",
    ):
        assert mode in ["eager", "virtual", "dask"]
        self._mode = mode
        self.year = year
        self.workflow = workflow
        self.year_key = year[:4]
        self.output_format = output_format
        self.output_location = output_location
        self.run = "2" if year.startswith("201") else "3"

        config_builder = WorkflowConfigBuilder(workflow=workflow)
        self.workflow_config = config_builder.build_workflow_config()
        self.histogram_config = self.workflow_config.histogram_config
        self.histograms = HistBuilder(self.workflow_config).build_histogram()

    def add_cutflow(self, events, output, selection_manager):
        """
        Store the cumulative nominal cutflow for each analysis category.

        The initial sum of weights is computed before the jet veto,
        while subsequent entries are computed using the events remaining
        after the veto.

        For MC, the cutflow is weighted by the generator weights.
        For data, it corresponds to the number of selected events.
        """

        categories = self.workflow_config.event_selection["categories"]

        for category, category_cuts in categories.items():

            # Initialize the cutflow with the pre-veto normalization.
            cutflow = {"initial": self.sumw}

            # Apply the selection requirements cumulatively.
            selections = []

            for cut_name in category_cuts:
                selections.append(cut_name)

                current_selection = selection_manager.all(*selections)

                # Use generator weights from the current event collection
                # to preserve alignment after the jet veto.
                if self.is_mc:
                    sumw_cutflow = ak.sum(events.genWeight[current_selection])
                else:
                    sumw_cutflow = ak.sum(current_selection)

                cutflow[cut_name] = sumw_cutflow

            # Store the nominal cutflow in the category metadata.
            output["metadata"].setdefault(category, {})
            output["metadata"][category]["cutflow"] = cutflow

    def process(self, events):
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        np.seterr(divide="ignore", invalid="ignore")

        # Identify data and simulation.
        self.is_mc = hasattr(events, "genWeight")

        # Compute sumw before the jet veto for normalization.
        self.sumw = ak.sum(events.genWeight) if self.is_mc else len(events)

        # Apply object corrections, jet veto and prepare systematic variations.
        vetoed_events, shifts = object_corrector_manager(
            events=events,
            year=self.year,
            run=self.run,
            workflow_config=self.workflow_config,
            dataset=events.metadata["dataset"],
        )

        # Process the nominal and systematic object variations.
        return processor.accumulate(
            self.process_shift(update(vetoed_events, collections), shift)
            for collections, shift in shifts
        )

    def process_shift(self, events, shift_name):
        # Define variables required by workflow expressions evaluated with eval().
        year = self.year
        dataset = events.metadata["dataset"]
        hlt_paths = self.workflow_config.event_selection["hlt_paths"]

        # Initialize output metadata.
        output = {}
        output["metadata"] = {}

        # Identify the nominal object variation.
        is_nominal = shift_name is None

        if is_nominal:
            # Store the initial sum of weights only once per chunk.
            output["metadata"]["sumw"] = self.sumw

        # Object selection.
        object_selector = ObjectSelector(
            self.workflow_config.object_selection, self.year, self.run
        )
        objects = object_selector.select_objects(events)

        # Event selection.
        selection_manager = PackedSelection()
        event_selection = self.workflow_config.event_selection

        for selection, mask in event_selection["selections"].items():
            selection_manager.add(selection, eval(mask))

        # Store the cutflow only for the nominal object variation.
        # This prevents double counting when accumulating systematic shifts.
        if is_nominal:
            self.add_cutflow(events, output, selection_manager)

        # Initialize histograms for the current object variation.
        histograms = copy.deepcopy(self.histograms)

        for category, category_cuts in event_selection["categories"].items():

            # Get the selection mask for the current category.
            category_mask = selection_manager.all(*category_cuts)
            nevents_after = ak.sum(category_mask)

            # Initialize the nominal weighted yield, including empty categories.
            if is_nominal:
                output["metadata"][category]["weighted_final_nevents"] = 0.0

            if nevents_after > 0:

                # Select events passing the category requirements.
                pruned_ev = events[category_mask]

                # Add the selected object collections to the pruned events.
                for obj in objects:
                    pruned_ev[f"selected_{obj}"] = objects[obj][category_mask]

                # Compute event weights for the current variation.
                weights_container = weight_manager(
                    pruned_ev=pruned_ev,
                    year=year,
                    workflow=self.workflow,
                    category=category,
                    run=self.run,
                    workflow_config=self.workflow_config,
                    variation="nominal" if is_nominal else shift_name,
                    dataset=dataset,
                )

                # Store the weighted final yield only for the nominal variation.
                if is_nominal:
                    output["metadata"][category]["weighted_final_nevents"] = ak.sum(
                        weights_container.weight()
                    )

                # Evaluate variables required by the histogram layout.
                variables_map = {}
                layout = self.histogram_config.layout

                if layout != "individual":
                    layout_axes = {
                        variable
                        for variables in layout.values()
                        for variable in variables
                    }

                for variable, axis in self.histogram_config.axes.items():
                    if layout != "individual" and variable not in layout_axes:
                        continue

                    variables_map[variable] = eval(axis.expression)[category_mask]

                if self.output_format == "coffea":

                    # Fill histograms for the current category and
                    # systematic variation.
                    fill_histograms(
                        histogram_config=self.histogram_config,
                        weights_container=weights_container,
                        variables_map=variables_map,
                        histograms=histograms,
                        shift_name=shift_name,
                        category=category,
                        is_mc=self.is_mc,
                        flow=self.histogram_config.flow,
                    )

                elif self.output_format == "parquet":

                    # Save event-level variables and weights.
                    dump_parquet(
                        events=events,
                        weights_container=weights_container,
                        variables_map=variables_map,
                        workflow=self.workflow,
                        year=year,
                        category=category,
                        output_location=self.output_location,
                        shift=shift_name,
                    )

        if self.output_format == "coffea":
            output["histograms"] = histograms

        return output

    def postprocess(self, accumulator):
        return accumulator
