import correctionlib


def get_btag_mask(jets, year, wp):
    """
    Return the b-tagging mask for the requested year and working point.
    """
    # Import locally to avoid circular dependencies.
    from analysis.corrections.correctionlib_files import correction_files

    wp_map = {
        "loose": "L",
        "medium": "M",
        "tight": "T",
    }

    if year.startswith("201"):
        tagger = "deepJet"
        discriminator = jets.btagDeepFlavB

    elif year in ("2024", "2025"):
        tagger = "UParTAK4"
        discriminator = jets.btagUParTAK4B

    else:
        tagger = "particleNet"
        discriminator = jets.btagPNetB

    cset = correctionlib.CorrectionSet.from_file(correction_files["btag"][year])

    btag_wp = cset[f"{tagger}_wp_values"].evaluate(wp_map[wp])

    return discriminator > btag_wp
