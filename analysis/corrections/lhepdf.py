import numpy as np
import awkward as ak


def pdf_members(events):
    """Return raw central, normalized members and explicit availability masks."""
    n = len(events)
    counts = np.zeros(n, dtype=np.int32)
    central = np.full(n, np.nan)
    ratios = np.ones((n, 100), dtype=np.float64)
    alpha = np.ones((n, 2), dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    alpha_valid = valid.copy()
    if "LHEPdfWeight" in events.fields:
        arr = events.LHEPdfWeight
        counts = ak.to_numpy(ak.num(arr, axis=1))
        nonempty = counts > 0
        central[nonempty] = ak.to_numpy(arr[nonempty, 0])
        for size in (101, 103):
            idx = np.flatnonzero(counts == size)
            if not len(idx):
                continue
            raw = ak.to_numpy(arr[idx]).astype(np.float64)
            good = np.isfinite(raw[:, :101]).all(axis=1) & (raw[:, 0] != 0)
            ii = idx[good]
            r = raw[good, 1:101] / raw[good, :1]
            finite = np.isfinite(r).all(axis=1)
            ratios[ii[finite]] = r[finite]
            valid[ii[finite]] = True
            if size == 103:
                good &= np.isfinite(raw[:, 101:103]).all(axis=1)
                ii = idx[good]
                r = raw[good, 101:103] / raw[good, :1]
                finite = np.isfinite(r).all(axis=1) & valid[ii]
                alpha[ii[finite]] = r[finite]
                alpha_valid[ii[finite]] = True
    return counts, central, ratios, valid, alpha, alpha_valid


def lhepdf_eigen_ratios(events):
    _, _, ratios, valid, _, _ = pdf_members(events)
    return ratios.astype(np.float32) if np.any(valid) else None


def add_lhepdf_weight(events, weights_container, variation):
    if variation != "nominal":
        return
    _, _, ratios, valid, alpha, alpha_valid = pdf_members(events)
    pdf = np.sqrt(np.sum((ratios - 1) ** 2, axis=1))
    alphas = np.abs(alpha[:, 1] - alpha[:, 0]) / 2
    for name, delta in (
        ("lhe_pdf", pdf),
        ("lhe_alphaS", alphas),
        ("lhe_pdf_alphaS", np.hypot(pdf, alphas)),
    ):
        weights_container.add(name, np.ones(len(events)), 1 + delta, 1 - delta)
