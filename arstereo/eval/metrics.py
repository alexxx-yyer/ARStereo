"""Per-sample metric computation for the stereo benchmarks.

Migrated verbatim from ``stereo_bench_eval_utils.py`` — same thresholds,
same formulae as StereoAnywhere's ``guided_metrics``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


_BAD_THRESHOLDS = (1.0, 2.0, 3.0, 4.0)


def _bad_avg_rms(err: np.ndarray, sq: np.ndarray) -> dict:
    out: dict = {}
    for t in _BAD_THRESHOLDS:
        out[f"bad{int(t)}"] = round(float((err > t).astype(np.float32).mean()), 6)
    out["avgerr"] = round(float(err.mean()), 6)
    out["rms"]    = round(float(np.sqrt(sq.mean())), 6)
    return out


def _d1(pred: np.ndarray, gt: np.ndarray, region: np.ndarray) -> Optional[float]:
    """Official KITTI D1 outlier rate on ``region``: err > 3px AND err > 5%·|gt|.

    Returns None (key omitted) when the region is empty.
    """
    if region.sum() == 0:
        return None
    e = np.abs(pred[region] - gt[region]).astype(np.float32)
    outlier = (e > 3.0) & (e > 0.05 * np.abs(gt[region]))
    return round(float(outlier.astype(np.float32).mean()), 6)


def sample_metrics(
    pred: np.ndarray, gt: np.ndarray, valid: np.ndarray,
    occ_mask: Optional[np.ndarray] = None,
    fg_mask: Optional[np.ndarray] = None,
) -> dict:
    """Per-sample metrics with all/noc/occ splits.

    ``fg_mask`` (KITTI2015 ``obj_map`` > 0, foreground vehicles) additionally
    yields the official D1 outlier rates ``d1_all`` / ``d1_bg`` / ``d1_fg``
    (+ ``noc_``-prefixed variants when an occlusion split is available).
    """
    v = valid > 0
    if v.sum() == 0:
        # No valid pixels — signal "skip this scene" so the aggregator ignores
        # it instead of averaging in zeros (which would silently deflate metrics
        # on datasets where masking regularly empties whole scenes, e.g. Booster
        # with the max-disp mask).
        return {}
    err = np.abs(pred[v] - gt[v]).astype(np.float32)
    sq  = (pred[v] - gt[v]).astype(np.float32) ** 2
    out = _bad_avg_rms(err, sq)

    if fg_mask is not None:
        fg = fg_mask > 0
        for name, region in (("all", v), ("bg", v & ~fg), ("fg", v & fg)):
            d1 = _d1(pred, gt, region)
            if d1 is not None:
                out[f"d1_{name}"] = d1

    if occ_mask is not None and occ_mask.sum() > 0:
        occ = (occ_mask > 0) & v
        noc = (occ_mask == 0) & v
        if occ.sum() > 0:
            err_o = np.abs(pred[occ] - gt[occ]).astype(np.float32)
            sq_o  = (pred[occ] - gt[occ]).astype(np.float32) ** 2
            for k, val in _bad_avg_rms(err_o, sq_o).items():
                out[f"occ_{k}"] = val
        if noc.sum() > 0:
            err_n = np.abs(pred[noc] - gt[noc]).astype(np.float32)
            sq_n  = (pred[noc] - gt[noc]).astype(np.float32) ** 2
            for k, val in _bad_avg_rms(err_n, sq_n).items():
                out[f"noc_{k}"] = val
            if fg_mask is not None:
                fg = fg_mask > 0
                for name, region in (("all", noc), ("bg", noc & ~fg), ("fg", noc & fg)):
                    d1 = _d1(pred, gt, region)
                    if d1 is not None:
                        out[f"noc_d1_{name}"] = d1
    return out
