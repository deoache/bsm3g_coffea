import awkward as ak


def unflat_sf(
    sf: ak.Array,
    in_limit_mask: ak.Array,
    n: ak.Array,
):
    """
    Assign unity scale factors to objects outside the correction
    validity range, restore the original jagged structure, and
    multiply the scale factors event-wise.

    Parameters
    ----------
    sf : ak.Array
        Flattened array of object scale factors.
    in_limit_mask : ak.Array
        Boolean mask identifying objects within correction limits.
    n : ak.Array
        Number of objects per event.

    Returns
    -------
    ak.Array
        Event-level scale factors.
    """
    sf = ak.where(in_limit_mask, sf, ak.ones_like(sf))
    return ak.fill_none(
        ak.prod(ak.unflatten(sf, n), axis=1),
        value=1,
    )
