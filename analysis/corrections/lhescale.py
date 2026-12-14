import logging

import awkward as ak
import numpy as np

LOGGER = logging.getLogger(__name__)


def add_scalevar_weight(events, weights_container, variation):
    """
    Register LHE renormalization and factorization scale variations.

    The nominal contribution is always unity, since the nominal
    generator weight is already included through genWeight.

    Nine-point LHE scale convention:

        Index    muR    muF
          0      0.5    0.5
          1      0.5    1.0
          2      0.5    2.0
          3      1.0    0.5
          4      1.0    1.0
          5      1.0    2.0
          6      2.0    0.5
          7      2.0    1.0
          8      2.0    2.0

    Only independent muR and muF variations are registered.

    For object-shifted events, no additional LHE scale variations
    are evaluated.

    Missing scale weights are represented by unity placeholders.
    Their physical treatment must be defined separately in the
    statistical model.
    """

    n_events = len(events)

    nominal = np.ones(
        n_events,
        dtype=np.float64,
    )

    # ----------------------------------------------------------
    # Object shifts: scale weights must not modify the nominal
    # event weight or introduce additional systematic variations.
    # ----------------------------------------------------------
    if variation != "nominal":

        weights_container.add(
            "scalevar_muR",
            nominal.copy(),
        )

        weights_container.add(
            "scalevar_muF",
            nominal.copy(),
        )

        return

    # ----------------------------------------------------------
    # Initialize variations to unity.
    # ----------------------------------------------------------
    muR_up = nominal.copy()
    muR_down = nominal.copy()

    muF_up = nominal.copy()
    muF_down = nominal.copy()

    # ----------------------------------------------------------
    # Evaluate the available nine-point LHE scale weights.
    # ----------------------------------------------------------
    if "LHEScaleWeight" in events.fields and n_events > 0:

        lhe_weights = events.LHEScaleWeight

        counts = ak.to_numpy(ak.num(lhe_weights, axis=1))

        valid = counts == 9

        unsupported = (counts != 0) & (counts != 9)

        if np.any(unsupported):

            raise ValueError(
                "Unsupported LHEScaleWeight member counts: "
                f"{np.unique(counts[unsupported]).tolist()}"
            )

        if np.any(valid):

            scale_weights = ak.to_numpy(lhe_weights[valid]).astype(np.float64)

            central = scale_weights[:, 4]

            # Reject invalid numerical inputs rather than
            # silently replacing them with unity.
            if not np.all(np.isfinite(scale_weights)):

                raise ValueError("Nonfinite LHEScaleWeight values found")

            if np.any(central == 0):

                raise ValueError("Zero central LHEScaleWeight found")

            # Renormalization scale:
            # Up   -> muR = 2.0
            # Down -> muR = 0.5
            muR_up[valid] = scale_weights[:, 7] / central

            muR_down[valid] = scale_weights[:, 1] / central

            # Factorization scale:
            # Up   -> muF = 2.0
            # Down -> muF = 0.5
            muF_up[valid] = scale_weights[:, 5] / central

            muF_down[valid] = scale_weights[:, 3] / central

        if np.any(counts == 0):

            LOGGER.debug(
                "Missing LHE scale weights for %d/%d events",
                np.count_nonzero(counts == 0),
                n_events,
            )

    # ----------------------------------------------------------
    # Register independent scale variations.
    # ----------------------------------------------------------
    weights_container.add(
        "scalevar_muR",
        nominal.copy(),
        muR_up,
        muR_down,
    )

    weights_container.add(
        "scalevar_muF",
        nominal.copy(),
        muF_up,
        muF_down,
    )
