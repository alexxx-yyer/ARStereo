"""Stereo benchmark dataset loaders + the shared eval loop.

Migrated verbatim from ``stereo_bench_eval_utils.py`` (the original
working reference). Only the module split and imports differ.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, TypedDict

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# File readers
# ---------------------------------------------------------------------------

def read_pfm(path: Path) -> np.ndarray:
    """Read a PFM file as a float32 numpy array (H, W)."""
    with open(path, "rb") as f:
        header = f.readline().rstrip()
        if header == b"PF":
            color = True
        elif header == b"Pf":
            color = False
        else:
            raise ValueError(f"Not a PFM file: {path}")
        dim = re.match(rb"^(\d+)\s(\d+)\s$", f.readline())
        if dim is None:
            raise ValueError(f"Malformed PFM header: {path}")
        width, height = map(int, dim.groups())
        scale = float(f.readline().rstrip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, endian + "f")
    shape = (height, width, 3) if color else (height, width)
    data = np.reshape(data, shape)
    data = np.flipud(data).astype(np.float32)
    if color:
        data = data[..., 0]
    data = np.where(np.isfinite(data), data, 0.0).astype(np.float32)
    return data


def read_kitti_disp(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)
    if img is None:
        raise FileNotFoundError(f"Cannot read KITTI disp: {path}")
    return img.astype(np.float32) / 256.0


def load_gt_disp(
    gt_path: Path, gt_loader: str, gt_max_disp: float
) -> tuple[np.ndarray, np.ndarray]:
    if gt_loader == "pfm":
        disp = read_pfm(gt_path)
    elif gt_loader == "kitti":
        disp = read_kitti_disp(gt_path)
    elif gt_loader == "booster_npy":
        disp = np.load(gt_path).astype(np.float32)
        disp = np.where(np.isfinite(disp), disp, 0.0).astype(np.float32)
    elif gt_loader == "drivingstereo_half":
        # DrivingStereo half-size PNG disparity: value / 256.0
        img = cv2.imread(str(gt_path), cv2.IMREAD_ANYDEPTH)
        if img is None:
            raise FileNotFoundError(f"Cannot read DrivingStereo disp: {gt_path}")
        disp = img.astype(np.float32) / 256.0
    else:
        raise ValueError(f"Unknown gt_loader: {gt_loader}")
    valid = ((disp > 0) & (disp < gt_max_disp)).astype(np.uint8)
    return disp.astype(np.float32), valid


def load_occlusion_mask(
    sample_occ: Optional[Path],
    sample_noc: Optional[Path],
    loader: str,
    valid: np.ndarray,
) -> np.ndarray:
    H, W = valid.shape[:2]
    if loader == "pfm":
        if sample_occ is None or not sample_occ.exists():
            return np.zeros((H, W), dtype=np.uint8)
        m = cv2.imread(str(sample_occ), cv2.IMREAD_GRAYSCALE)
        if m is None:
            return np.zeros((H, W), dtype=np.uint8)
        return (m == 128).astype(np.uint8)
    elif loader == "booster_npy":
        # Booster mask_00.png: 255 = valid non-occluded eval pixel, 0 =
        # occluded / unreliable. The framework convention (see the noc/occ split
        # in sample_metrics) is that occ_mask>0 marks OCCLUDED pixels, so flag
        # the (valid & mask==0) pixels — mirrors the KITTI loader above. This
        # yields noc_* = the mask_00==255 region.
        if sample_occ is None or not sample_occ.exists():
            return np.zeros((H, W), dtype=np.uint8)
        m = cv2.imread(str(sample_occ), cv2.IMREAD_GRAYSCALE)
        if m is None:
            return np.zeros((H, W), dtype=np.uint8)
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        return ((valid > 0) & (m == 0)).astype(np.uint8)
    elif loader == "kitti":
        if sample_noc is None or not sample_noc.exists():
            return np.zeros((H, W), dtype=np.uint8)
        noc_img = cv2.imread(str(sample_noc), cv2.IMREAD_ANYDEPTH)
        if noc_img is None:
            return np.zeros((H, W), dtype=np.uint8)
        noc_valid = (noc_img > 0).astype(np.uint8)
        return ((valid > 0) & (noc_valid == 0)).astype(np.uint8)
    else:
        return np.zeros((H, W), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Sample collection
# ---------------------------------------------------------------------------

class StereoSample(TypedDict, total=False):
    scene: str
    left_path: Path
    right_path: Path
    gt_path: Path
    occ_mask_path: Optional[Path]
    noc_gt_path: Optional[Path]
    # KITTI2015 obj_map (foreground-vehicle mask) → D1-bg/fg/all metrics.
    fg_mask_path: Optional[Path]
    gt_loader: str
    gt_max_disp: float


def collect_middlebury_h(input_root: Path, res: str = "H") -> List[StereoSample]:
    """MiddEval3 training split at resolution ``res`` ("H" half / "Q" quarter /
    "F" full — same directory layout, only the suffix differs)."""
    assert res in ("H", "Q", "F"), res
    candidates = [
        input_root,
        input_root / f"training{res}",
        input_root / "MiddEval3" / f"training{res}",
        input_root / f"MiddEval3-data-{res}" / "MiddEval3" / f"training{res}",
    ]
    base: Optional[Path] = None
    for c in candidates:
        if (c).is_dir() and sorted(c.glob("*/im0.png")):
            base = c
            break
    if base is None:
        raise FileNotFoundError(
            f"Cannot locate MiddEval3 training{res} under {input_root}. "
            f"Expected one of: training{res}/, MiddEval3/training{res}/, "
            f"MiddEval3-data-{res}/MiddEval3/training{res}/."
        )
    gt_base: Optional[Path] = None
    first_scene = sorted(base.glob("*/im0.png"))[0].parent
    if not (first_scene / "disp0GT.pfm").exists():
        sibling_gt = (
            input_root / f"MiddEval3-GT0-{res}" / "MiddEval3" / f"training{res}"
            if (input_root / f"MiddEval3-GT0-{res}").exists()
            else None
        )
        if sibling_gt is not None and sibling_gt.is_dir():
            gt_base = sibling_gt
        else:
            raise FileNotFoundError(
                f"disp0GT.pfm missing next to {first_scene} and no sibling "
                f"MiddEval3-GT0-{res} tree found under {input_root}."
            )

    samples: List[StereoSample] = []
    for im0 in sorted(base.glob("*/im0.png")):
        scene = im0.parent.name
        gt_dir = (gt_base / scene) if gt_base is not None else im0.parent
        gt = gt_dir / "disp0GT.pfm"
        if not gt.exists():
            continue
        im1 = im0.parent / "im1.png"
        if not im1.exists():
            for alt in ("im1E.png", "im1L.png"):
                if (im0.parent / alt).exists():
                    im1 = im0.parent / alt
                    break
        if not im1.exists():
            continue
        occ = gt_dir / "mask0nocc.png"
        samples.append({
            "scene": scene,
            "left_path": im0,
            "right_path": im1,
            "gt_path": gt,
            "occ_mask_path": occ if occ.exists() else None,
            "noc_gt_path": None,
            "gt_loader": "pfm",
            "gt_max_disp": 5000.0,
        })
    return samples


def collect_middlebury2021(input_root: Path) -> List[StereoSample]:
    samples: List[StereoSample] = []
    for im0 in sorted(input_root.glob("*/im0.png")):
        scene = im0.parent.name
        gt = im0.parent / "disp0GT.pfm"
        if not gt.exists():
            gt = im0.parent / "disp0.pfm"
        if not gt.exists():
            continue
        im1 = im0.parent / "im1.png"
        if not im1.exists():
            continue
        occ = im0.parent / "mask0nocc.png"
        samples.append({
            "scene": scene,
            "left_path": im0,
            "right_path": im1,
            "gt_path": gt,
            "occ_mask_path": occ if occ.exists() else None,
            "noc_gt_path": None,
            "gt_loader": "pfm",
            "gt_max_disp": 5000.0,
        })
    return samples


def collect_eth3d(input_root: Path) -> List[StereoSample]:
    samples: List[StereoSample] = []
    for im0 in sorted(input_root.glob("*/im0.png")):
        scene = im0.parent.name
        gt = im0.parent / "disp0GT.pfm"
        if not gt.exists():
            continue
        im1 = im0.parent / "im1.png"
        if not im1.exists():
            continue
        occ = im0.parent / "mask0nocc.png"
        samples.append({
            "scene": scene,
            "left_path": im0,
            "right_path": im1,
            "gt_path": gt,
            "occ_mask_path": occ if occ.exists() else None,
            "noc_gt_path": None,
            "gt_loader": "pfm",
            "gt_max_disp": 1000.0,
        })
    return samples


def collect_kitti(
    input_root: Path, which: str, reflective: bool = False
) -> List[StereoSample]:
    assert which in ("kitti2012", "kitti2015"), which
    # Reflective-surface GT (disp_refl_*) only ships with KITTI 2012. The maps
    # carry disparity ONLY inside the annotated reflective regions, so scenes
    # without reflective surfaces have all-zero GT and drop out naturally
    # (sample_metrics returns {} on an empty valid mask).
    assert not (reflective and which != "kitti2012"), \
        "reflective GT only exists for kitti2012"
    train_root = input_root
    if (input_root / "training").is_dir():
        train_root = input_root / "training"

    image_l_dir: Optional[Path] = None
    image_r_dir: Optional[Path] = None
    disp_occ_dir: Optional[Path] = None
    disp_noc_dir: Optional[Path] = None

    for l, r in [("image_2", "image_3"), ("colored_0", "colored_1")]:
        if (train_root / l).is_dir() and (train_root / r).is_dir():
            image_l_dir, image_r_dir = train_root / l, train_root / r
            break
    if image_l_dir is None:
        raise FileNotFoundError(
            f"Cannot locate KITTI images under {train_root}. "
            "Expected image_2/image_3 or colored_0/colored_1."
        )

    occ_candidates = ("disp_refl_occ",) if reflective else ("disp_occ_0", "disp_occ")
    noc_candidates = ("disp_refl_noc",) if reflective else ("disp_noc_0", "disp_noc")
    for d in occ_candidates:
        if (train_root / d).is_dir():
            disp_occ_dir = train_root / d
            break
    for d in noc_candidates:
        if (train_root / d).is_dir():
            disp_noc_dir = train_root / d
            break
    if disp_occ_dir is None:
        raise FileNotFoundError(
            f"Cannot locate KITTI {occ_candidates} under {train_root}."
        )

    samples: List[StereoSample] = []
    for left in sorted(image_l_dir.glob("*_10.png")):
        scene = left.stem
        right = image_r_dir / left.name
        if not right.exists():
            continue
        gt = disp_occ_dir / left.name
        if not gt.exists():
            continue
        noc = (disp_noc_dir / left.name) if disp_noc_dir is not None else None
        # KITTI2015 ships obj_map (0=bg, >0=foreground vehicle) → D1-bg/fg.
        fg = train_root / "obj_map" / left.name
        samples.append({
            "scene": scene,
            "left_path": left,
            "right_path": right,
            "gt_path": gt,
            "occ_mask_path": None,
            "noc_gt_path": noc if (noc is not None and noc.exists()) else None,
            "fg_mask_path": fg if (which == "kitti2015" and fg.exists()) else None,
            "gt_loader": "kitti",
            "gt_max_disp": 1000.0,
        })
    return samples


def collect_booster(input_root: Path) -> List[StereoSample]:
    """Booster GT layout: <root>/(train|test)/(balanced|unbalanced)/<Scene>/
    with camera_00/imN.png + camera_02 (balanced) or camera_01 (unbalanced)
    + disp_00.npy (single GT, shared across all lighting conditions per scene).

    Each scene has a variable number of lighting variants (the ``N`` in
    ``imN.png`` runs from 0 up to 9, depending on the scene). This loader
    emits one StereoSample per (scene, light_idx) for *every* light that has
    both camera_00/imN.png and right_cam/imN.png — not just the first three.

    Scene key: ``<scene_tag>__light<idx>``.
    """
    _IM_RE = re.compile(r"^im(\d+)\.png$")
    samples: List[StereoSample] = []
    seen: set[Path] = set()
    for cam00 in sorted(input_root.rglob("camera_00")):
        if not cam00.is_dir():
            continue
        scene_dir = cam00.parent
        if scene_dir in seen:
            continue
        # Resolve right camera: camera_02 (balanced) preferred, fallback camera_01.
        right_cam: Optional[Path] = None
        for name in ("camera_02", "camera_01"):
            if (scene_dir / name).is_dir():
                right_cam = scene_dir / name
                break
        if right_cam is None:
            continue
        gt = scene_dir / "disp_00.npy"
        if not gt.exists():
            continue
        seen.add(scene_dir)

        # Scene name: relative path from input_root (e.g. "train/balanced/Bathroom").
        try:
            rel = scene_dir.relative_to(input_root)
        except ValueError:
            rel = Path(scene_dir.name)
        scene_tag = str(rel).replace("/", "__")

        occ = scene_dir / "mask_00.png"
        # Enumerate every imN.png under camera_00 and keep the ones that also
        # exist on the right camera — covers the variable 2..10 lights per scene.
        light_indices: List[int] = []
        for entry in cam00.iterdir():
            m = _IM_RE.match(entry.name)
            if m is not None:
                light_indices.append(int(m.group(1)))
        for light_idx in sorted(set(light_indices)):
            left = cam00 / f"im{light_idx}.png"
            right = right_cam / f"im{light_idx}.png"
            if not (left.exists() and right.exists()):
                continue
            samples.append({
                "scene": f"{scene_tag}__light{light_idx}",
                "left_path": left,
                "right_path": right,
                "gt_path": gt,
                "occ_mask_path": occ if occ.exists() else None,
                "noc_gt_path": None,
                "gt_loader": "booster_npy",
                "gt_max_disp": 5000.0,
            })
    return samples


def collect_drivingstereo(input_root: Path, split: str) -> List[StereoSample]:
    """DrivingStereo layout: <root>/<split>/(left|right)-image-half-size/*.jpg
    + disparity-map-half-size/*.png. No occlusion mask.
    """
    base = input_root / split if (input_root / split).is_dir() else input_root
    left_dir  = base / "left-image-half-size"
    right_dir = base / "right-image-half-size"
    disp_dir  = base / "disparity-map-half-size"
    if not (left_dir.is_dir() and right_dir.is_dir() and disp_dir.is_dir()):
        raise FileNotFoundError(
            f"DrivingStereo split {split!r} missing one of "
            f"{left_dir.name}/{right_dir.name}/{disp_dir.name} under {base}."
        )
    samples: List[StereoSample] = []
    for left in sorted(left_dir.glob("*.jpg")):
        right = right_dir / left.name
        disp  = disp_dir  / (left.stem + ".png")
        if not (right.exists() and disp.exists()):
            continue
        samples.append({
            "scene": left.stem,
            "left_path": left,
            "right_path": right,
            "gt_path": disp,
            "occ_mask_path": None,
            "noc_gt_path": None,
            "gt_loader": "drivingstereo_half",
            "gt_max_disp": 1000.0,
        })
    return samples


DATASET_LOADERS = {
    "middlebury":             collect_middlebury_h,
    "middlebury_q":           lambda p: collect_middlebury_h(p, res="Q"),
    "middlebury2021":         collect_middlebury2021,
    "eth3d":                  collect_eth3d,
    "kitti2012":              lambda p: collect_kitti(p, "kitti2012"),
    "kitti2012_reflective":   lambda p: collect_kitti(p, "kitti2012", reflective=True),
    "kitti2015":              lambda p: collect_kitti(p, "kitti2015"),
    "booster":                collect_booster,
    "drivingstereo_cloudy":   lambda p: collect_drivingstereo(p, "cloudy"),
    "drivingstereo_foggy":    lambda p: collect_drivingstereo(p, "foggy"),
    "drivingstereo_rainy":    lambda p: collect_drivingstereo(p, "rainy"),
    "drivingstereo_sunny":    lambda p: collect_drivingstereo(p, "sunny"),
}


def collect_samples(dataset: str, input_root: Path) -> List[StereoSample]:
    if dataset not in DATASET_LOADERS:
        raise ValueError(
            f"Unknown dataset {dataset!r}. "
            f"Expected one of: {sorted(DATASET_LOADERS)}"
        )
    if not input_root.exists():
        raise FileNotFoundError(f"input-root does not exist: {input_root}")
    return DATASET_LOADERS[dataset](input_root)


# ---------------------------------------------------------------------------
# Inference-resolution handling
# ---------------------------------------------------------------------------

def resize_for_inference(
    left_rgb: np.ndarray, right_rgb: np.ndarray, input_scale: float
) -> tuple[np.ndarray, np.ndarray]:
    if abs(input_scale - 1.0) < 1e-3:
        return left_rgb, right_rgb
    h, w = left_rgb.shape[:2]
    new_w = int(round(w * input_scale))
    new_h = int(round(h * input_scale))
    l = cv2.resize(left_rgb,  (new_w, new_h), interpolation=cv2.INTER_AREA)
    r = cv2.resize(right_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return l, r


def align_gt_to_pred(
    gt: np.ndarray, valid: np.ndarray, occ_mask: Optional[np.ndarray],
    pred_shape: tuple[int, int], orig_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    ph, pw = pred_shape
    oh, ow = orig_shape
    if (ph, pw) == (oh, ow):
        return gt, valid, occ_mask
    scale_x = pw / max(ow, 1)
    gt_r    = cv2.resize(gt, (pw, ph), interpolation=cv2.INTER_NEAREST) * scale_x
    valid_r = cv2.resize(valid.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST)
    occ_r = None
    if occ_mask is not None:
        occ_r = cv2.resize(occ_mask.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST)
    return gt_r.astype(np.float32), valid_r, occ_r


# ---------------------------------------------------------------------------
# Consistency metric: RICE_log = mean_x std_l( log D_l(x) ) over lights l per
# (booster) scene. Cross-lighting consistency (RICE_log); ported
# here so bench_standard.py can attach RICE_log to Booster's metrics.json without an
# extra script. log space is scale-free, no ε dependence; D<=0 / non-finite
# pixels are dropped.
# ---------------------------------------------------------------------------

_BOOSTER_LIGHT_RE = re.compile(r"__light\d+$")


def _consistency_for_group(
    preds: list[np.ndarray],
    valid_q: np.ndarray,
    occ_q: Optional[np.ndarray] = None,
) -> dict:
    L = len(preds)
    if L < 2:
        return {}
    stack = np.stack(preds, axis=0).astype(np.float32)
    preds_valid = np.all(np.isfinite(stack) & (stack > 0), axis=0)
    mask = preds_valid & (valid_q > 0)
    num = int(mask.sum())
    if num == 0:
        return {"L": L, "num_valid_px": 0}
    with np.errstate(invalid="ignore", divide="ignore"):
        log_stack = np.log(stack)
    per_px_std = log_stack.std(axis=0, ddof=0)
    out = {
        "L": L,
        "num_valid_px": num,
        "rice_log": round(float(per_px_std[mask].mean()), 6),
    }
    # Noc split: same convention as sample_metrics — occ_q>0 marks OCCLUDED
    # pixels, so noc = mask & occ_q==0. Occluded pixels have no stereo
    # evidence (lighting-sensitive hallucination), so rice_log_noc isolates
    # the matching consistency proper.
    if occ_q is not None and occ_q.shape[:2] == mask.shape[:2]:
        mask_noc = mask & (occ_q == 0)
        num_noc = int(mask_noc.sum())
        out["num_valid_px_noc"] = num_noc
        if num_noc > 0:
            out["rice_log_noc"] = round(float(per_px_std[mask_noc].mean()), 6)
    return out


# ---------------------------------------------------------------------------
# Generic eval loop used by the unified CLI
# ---------------------------------------------------------------------------

def run_eval_loop(
    dataset: str,
    input_root: Path,
    output_root: Path,
    infer_fn,
    input_scale: float = 1.0,
    overwrite: bool = False,
    max_scenes: int = 0,
    errormetric: str = "bad 2.0",
    dilation: int = 1,
    desc: Optional[str] = None,
    save_vis: bool = True,
    mask_max_disp: float = 192.0,
    consistency_out: Optional[dict] = None,
) -> dict[str, dict]:
    """Run per-sample inference + metric loop.

    ``infer_fn(left_rgb, right_rgb) -> pred_disp`` (float32 HxW). Inputs are
    HxWx3 RGB arrays already resized to inference resolution.
    """
    from tqdm import tqdm

    from .metrics import sample_metrics
    from .visualise import make_out_dirs, save_visualisations

    samples = collect_samples(dataset, input_root)
    if max_scenes > 0:
        samples = samples[:max_scenes]
    if not samples:
        raise RuntimeError(f"No samples found for dataset={dataset} under {input_root}")

    output_root.mkdir(parents=True, exist_ok=True)
    all_metrics: dict[str, dict] = {}

    # Per-booster-scene RICE_log bookkeeping. Only active when the caller asked
    # for it AND we're on the booster dataset (its scene keys carry "__lightN"
    # so we can split (booster_scene, light) pairs into consistency groups).
    do_cons = (consistency_out is not None) and (dataset == "booster")
    preds_per_group: dict[str, list[np.ndarray]] = {}
    valid_per_group: dict[str, np.ndarray] = {}
    occ_per_group: dict[str, Optional[np.ndarray]] = {}

    for s in tqdm(samples, desc=desc or f"eval {dataset}"):
        scene = s["scene"]
        out_dirs = make_out_dirs(output_root, scene) if save_vis else None
        key = "main"

        left_bgr = cv2.imread(str(s["left_path"]))
        right_bgr = cv2.imread(str(s["right_path"]))
        if left_bgr is None or right_bgr is None:
            print(f"[skip] cannot read images for scene {scene}")
            continue
        left_rgb  = cv2.cvtColor(left_bgr,  cv2.COLOR_BGR2RGB)
        right_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = left_rgb.shape[:2]

        left_inf, right_inf = resize_for_inference(left_rgb, right_rgb, input_scale)
        pred_disp_inf = infer_fn(left_inf, right_inf)
        if pred_disp_inf.ndim != 2:
            pred_disp_inf = pred_disp_inf.squeeze()
        pred_disp_inf = pred_disp_inf.astype(np.float32)

        gt_disp, valid = load_gt_disp(s["gt_path"], s["gt_loader"], s["gt_max_disp"])
        occ_mask = load_occlusion_mask(
            s.get("occ_mask_path"), s.get("noc_gt_path"),
            s["gt_loader"], valid,
        )

        gt_q, valid_q, occ_q = align_gt_to_pred(
            gt_disp, valid, occ_mask,
            pred_disp_inf.shape[:2], (orig_h, orig_w),
        )

        # KITTI2015 obj_map → foreground mask for D1-bg/fg (aligned like occ).
        fg_q = None
        fg_path = s.get("fg_mask_path")
        if fg_path is not None and fg_path.exists():
            fg_img = cv2.imread(str(fg_path), cv2.IMREAD_ANYDEPTH)
            if fg_img is not None:
                fg_q = (fg_img > 0).astype(np.uint8)
                ph, pw = pred_disp_inf.shape[:2]
                if fg_q.shape[:2] != (ph, pw):
                    fg_q = cv2.resize(fg_q, (pw, ph), interpolation=cv2.INTER_NEAREST)

        # Always exclude gt >= mask_max_disp (default 192, the paper's Tab. 1
        # setting). The threshold is expressed in the model's own inference
        # coordinate (pred / gt_q share that coord after align_gt_to_pred). Do
        # NOT multiply by input_scale — that was an over-filter for datasets
        # with input_scale != 1 (Booster), silently masking almost all pixels
        # out and leaving per-scene valid masks empty.
        valid_q = (valid_q & (gt_q < mask_max_disp).astype(valid_q.dtype))

        if save_vis:
            save_visualisations(
                out_dirs, key,
                left_bgr, right_bgr,
                pred_disp_inf, gt_q, valid_q,
                errormetric=errormetric, dilation=dilation,
            )

        all_metrics[scene] = sample_metrics(
            pred_disp_inf, gt_q, valid_q,
            occ_mask=occ_q if occ_q is not None and occ_q.sum() > 0 else None,
            fg_mask=fg_q,
        )

        if do_cons:
            # Booster scene key "<scene_tag>__lightN" → group by scene_tag.
            group_key = _BOOSTER_LIGHT_RE.sub("", scene)
            preds_per_group.setdefault(group_key, []).append(
                pred_disp_inf.astype(np.float32, copy=True))
            if group_key not in valid_per_group:
                valid_per_group[group_key] = valid_q
                occ_per_group[group_key] = occ_q

    if do_cons:
        for group_key, preds in preds_per_group.items():
            vq = valid_per_group.get(group_key)
            if vq is None or len(preds) < 2:
                continue
            c = _consistency_for_group(preds, vq, occ_per_group.get(group_key))
            if c:
                consistency_out[group_key] = c

    return all_metrics


# ---------------------------------------------------------------------------
# metrics.json writer
# ---------------------------------------------------------------------------

_OVERALL_KEYS = ("bad1", "bad2", "bad3", "bad4", "avgerr", "rms")


def _mean_over(per_scene: dict, key: str) -> float:
    vals = [v[key] for v in per_scene.values() if key in v]
    return round(float(np.mean(vals)), 6) if vals else 0.0


def write_metrics_json(
    all_metrics: dict[str, dict],
    output_root: Path,
    dataset: str,
    model_info: dict,
    dataset_path: str = "",
    output_filename: str = "metrics.json",
    consistency: Optional[dict] = None,
) -> dict:
    import json

    # Count only scenes that actually produced metrics (sample_metrics returns
    # {} when the valid mask is empty, e.g. after the max-disp mask wipes out a
    # high-disparity Booster scene). Counting all scenes would be misleading
    # since those empty scenes don't contribute to the averages below.
    overall: dict = {
        "num_scenes": sum(1 for v in all_metrics.values() if v),
    }
    for k in _OVERALL_KEYS:
        overall[k] = _mean_over(all_metrics, k)

    for split in ("noc", "occ"):
        for k in _OVERALL_KEYS:
            scene_vals = [
                v[f"{split}_{k}"] for v in all_metrics.values()
                if f"{split}_{k}" in v
            ]
            if scene_vals:
                overall[f"{split}_{k}"] = round(float(np.mean(scene_vals)), 6)

    # KITTI2015 D1 outlier rates (per-scene macro average, present only when
    # the dataset provided a foreground obj_map).
    for k in ("d1_all", "d1_bg", "d1_fg",
              "noc_d1_all", "noc_d1_bg", "noc_d1_fg"):
        scene_vals = [v[k] for v in all_metrics.values() if k in v]
        if scene_vals:
            overall[k] = round(float(np.mean(scene_vals)), 6)

    # RICE_log consistency (Booster only — keyed by booster_scene with the
    # "__lightN" suffix already stripped by run_eval_loop).
    overall_rice_log: Optional[float] = None
    if consistency:
        valid_cons = [c for c in consistency.values() if "rice_log" in c]
        if valid_cons:
            overall_rice_log = round(
                float(np.mean([c["rice_log"] for c in valid_cons])), 6)
        overall["consistency"] = {
            "num_groups": len(valid_cons),
            "rice_log":   overall_rice_log,
        }
        # Noc split (per-group macro average over the groups that have it —
        # same subset for every model, so cross-model comparison stays fair).
        valid_cons_noc = [c for c in consistency.values() if "rice_log_noc" in c]
        if valid_cons_noc:
            overall["consistency"]["num_groups_noc"] = len(valid_cons_noc)
            overall["consistency"]["rice_log_noc"] = round(
                float(np.mean([c["rice_log_noc"] for c in valid_cons_noc])), 6)

    out = {
        "dataset": dataset,
        "dataset_path": dataset_path,
        "model": model_info,
        "overall": overall,
        "per_scene": all_metrics,
    }
    if consistency:
        out["per_scene_consistency"] = consistency
    output_root.mkdir(parents=True, exist_ok=True)
    out_path = output_root / output_filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Wrote {out_path}")
    summary = (
        f"[overall] {len(all_metrics)} scenes: "
        f"bad2={overall['bad2']*100:.2f}%  bad4={overall['bad4']*100:.2f}%  "
        f"avgerr={overall['avgerr']:.3f}  rms={overall['rms']:.3f}"
    )
    if consistency:
        rl_str = f"{overall_rice_log:.4f}" if overall_rice_log is not None else "n/a"
        summary += f"  RICE_log={rl_str}"
    print(summary)
    return out
