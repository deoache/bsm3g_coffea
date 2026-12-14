import logging

import awkward as ak
import numpy as np

logger = logging.getLogger(__name__)


def add_partonshower_weight(events, weights_container, variation):
    """
    Apply parton shower ISR and FSR weight variations.

    Standard NanoAOD PSWeight convention:
        0: ISR Up   (ISR=2.0, FSR=1.0)
        1: FSR Up   (ISR=1.0, FSR=2.0)
        2: ISR Down (ISR=0.5, FSR=1.0)
        3: FSR Down (ISR=1.0, FSR=0.5)

    PSWeight values are already normalized to the nominal
    parton shower weight.

    Missing, empty or dummy PS weights are treated as unity.
    Unsupported weight configurations raise an exception.

    https://github.com/cms-sw/cmssw/blob/caeae4110ddbada1cfdac195404b3c618584e8fb/PhysicsTools/NanoAOD/plugins/GenWeightsTableProducer.cc#L533-L534
    """

    # PS variations are only evaluated for nominal events.
    if variation != "nominal":
        return

    n_events = len(events)
    nominal = np.ones(n_events, dtype=np.float64)

    isr_up = nominal.copy()
    isr_down = nominal.copy()
    fsr_up = nominal.copy()
    fsr_down = nominal.copy()

    if "PSWeight" not in events.fields:
        logger.warning("PSWeight branch unavailable; using unity variations.")

    else:
        ps_weights = events.PSWeight

        counts = ak.to_numpy(ak.num(ps_weights, axis=1))

        # NanoAOD may contain empty arrays or a single
        # dummy weight instead of the four PS variations.
        unsupported = ~np.isin(counts, [0, 1, 4])

        if np.any(unsupported):
            raise ValueError(
                "Unsupported PSWeight multiplicities: "
                f"{np.unique(counts[unsupported]).tolist()}"
            )

        # Verify that single-member arrays are dummy weights.
        dummy = counts == 1

        if np.any(dummy):
            dummy_weights = ak.to_numpy(ps_weights[dummy][:, 0])

            if not np.allclose(
                dummy_weights,
                1.0,
                rtol=0.0,
                atol=1e-6,
            ):
                raise ValueError("Non-unity single-member PSWeight found.")

        # Extract the standard four-member variations.
        valid = counts == 4

        if np.any(valid):
            variations = ak.to_numpy(ps_weights[valid]).astype(np.float64)

            if not np.all(np.isfinite(variations)):
                raise ValueError("Nonfinite PSWeight values found.")

            isr_up[valid] = variations[:, 0]
            fsr_up[valid] = variations[:, 1]
            isr_down[valid] = variations[:, 2]
            fsr_down[valid] = variations[:, 3]

        if np.any(~valid):
            logger.warning(
                "Using unity PS variations for %d/%d events "
                "with empty or dummy weights.",
                np.count_nonzero(~valid),
                n_events,
            )

    # Register both components only after validating
    # all input variations.
    weights_container.add(
        name="ps_isr",
        weight=nominal.copy(),
        weightUp=isr_up,
        weightDown=isr_down,
    )

    weights_container.add(
        name="ps_fsr",
        weight=nominal.copy(),
        weightUp=fsr_up,
        weightDown=fsr_down,
    )
