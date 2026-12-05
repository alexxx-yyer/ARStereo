"""Save per-sample visualisations for the stereo benchmarks.

Colour helpers (spectral disparity, KITTI error bands, bad-N maps) are
vendored from the shared ``booster_eval_utils.py`` so the eval has no
out-of-repo dependency.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import matplotlib as _mpl
import matplotlib.cm as _mpl_cm
import numpy as np


try:
    _SPECTRAL_R = _mpl.colormaps["Spectral_r"]
except AttributeError:
    _SPECTRAL_R = _mpl_cm.get_cmap("Spectral_r")

_KITTI_ERROR_BANDS = np.array([
    [0,       0.1875, 149,  54,  49],
    [0.1875,  0.375,  180, 117,  69],
    [0.375,   0.75,   209, 173, 116],
    [0.75,    1.5,    233, 217, 171],
    [1.5,     3,      248, 243, 224],
    [3,       6,      144, 224, 254],
    [6,      12,       97, 174, 253],
    [12,     24,       67, 109, 244],
    [24,     48,       39,  48, 215],
    [48, np.inf,       38,   0, 165],
], dtype=float)


def colorize_spectral(disp: np.ndarray, vmax: float) -> np.ndarray:
    norm = np.clip(disp / max(vmax, 1e-6), 0.0, 1.0)
    rgba = (_SPECTRAL_R(norm) * 255).astype(np.uint8)
    return cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2BGR)


def color_error_image_kitti(
    errors: np.ndarray,
    mask: Optional[np.ndarray] = None,
    dilation: int = 1,
) -> np.ndarray:
    flat = errors.flatten()
    colored = np.zeros((flat.shape[0], 3), dtype=float)
    for band in _KITTI_ERROR_BANDS:
        sel = (flat >= band[0]) & (flat <= band[1])
        colored[sel] = band[2:]
    if mask is not None:
        colored[mask.flatten() == 0] = 0
    img = colored.reshape(*errors.shape[:2], 3).astype(np.uint8)
    if dilation > 0:
        img = cv2.dilate(img, np.ones((dilation, dilation), np.uint8))
    return img


def guided_visualize(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
    dilation: int = 1,
) -> dict:
    H, W = pred.shape[:2]
    error = np.abs(pred - gt)
    error[valid == 0] = 0

    def _bad(thresh: float) -> np.ndarray:
        img = np.zeros((H, W, 3), dtype=np.uint8)
        img[error > thresh] = (49, 54, 149)
        img[error <= thresh] = (165, 0, 38)
        img[valid == 0] = (0, 0, 0)
        if dilation > 0:
            img = cv2.dilate(img, np.ones((dilation, dilation), np.uint8))
        return img

    return {
        "bad 1.0": _bad(1.0),
        "bad 2.0": _bad(2.0),
        "bad 3.0": _bad(3.0),
        "bad 4.0": _bad(4.0),
        "avgerr": color_error_image_kitti(error, mask=valid, dilation=dilation),
        "rms":    color_error_image_kitti(np.sqrt((pred - gt) ** 2), mask=valid, dilation=dilation),
    }


_OUT_SUBDIRS = ("left", "right", "dmap", "gt", "maemap", "metricmap", "raw")


def make_out_dirs(output_root: Path, scene: str) -> dict[str, Path]:
    paths = {}
    for name in _OUT_SUBDIRS:
        p = output_root / name / scene
        p.mkdir(parents=True, exist_ok=True)
        paths[name] = p
    return paths


def save_visualisations(
    out_dirs: dict[str, Path], key: str,
    left_bgr: np.ndarray, right_bgr: np.ndarray,
    pred: np.ndarray, gt: np.ndarray, valid: np.ndarray,
    errormetric: str = "bad 2.0", dilation: int = 1,
) -> None:
    ph, pw = pred.shape[:2]
    l_q = cv2.resize(left_bgr,  (pw, ph), interpolation=cv2.INTER_AREA)
    r_q = cv2.resize(right_bgr, (pw, ph), interpolation=cv2.INTER_AREA)

    cv2.imwrite(str(out_dirs["left"]  / f"{key}.png"), l_q)
    cv2.imwrite(str(out_dirs["right"] / f"{key}.png"), r_q)
    cv2.imwrite(
        str(out_dirs["raw"] / f"{key}.png"),
        (np.clip(pred, 0, None) * 256.0).clip(0, 65535).astype(np.uint16),
    )

    pred_vmax = (
        float(np.percentile(pred[pred > 0], 99)) if (pred > 0).any() else 1.0
    )
    if valid.any():
        gt_vmax = float(np.percentile(gt[valid > 0], 99))
        cur_vmax = max(pred_vmax, gt_vmax)
    else:
        cur_vmax = pred_vmax

    cv2.imwrite(str(out_dirs["dmap"] / f"{key}.png"), colorize_spectral(pred, cur_vmax))
    cv2.imwrite(str(out_dirs["gt"]   / f"{key}.png"), colorize_spectral(gt,   cur_vmax))

    valid_u8 = (valid > 0).astype(np.uint8)
    abs_err = np.abs(pred - gt)
    cv2.imwrite(
        str(out_dirs["maemap"] / f"{key}.png"),
        color_error_image_kitti(abs_err, mask=valid_u8, dilation=dilation),
    )
    vis_maps = guided_visualize(pred, gt, valid_u8, dilation=dilation)
    cv2.imwrite(str(out_dirs["metricmap"] / f"{key}.png"), vis_maps[errormetric])
