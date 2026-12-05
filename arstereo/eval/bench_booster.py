#!/usr/bin/env python3
"""Booster transparent / per-class evaluation.

复刻 Booster 论文 "More Results" 里的两张表：
    Table 1: ALL  /  Trans (mask_cat==3)  /  No_Trans (mask_cat in {0,1,2})
    Table 2: Class 0 / Class 1 / Class 2 / Class 3   (mask_cat==i)

每张表的指标列：EPE  RMSE  bad{2,3,4,5,6,8} (单位 %)。

每个 region 同时给出 all / noc 两套指标（与 bench_standard 的 Booster 约定一致）：
noc = region ∩ valid ∩ (mask_00.png == 255)，即非遮挡像素子集，指标键带
``noc_`` 前缀。没有 mask_00 或 noc 像素 < --min-pixels 的样本不产生 noc 键，
聚合时只在拥有该键的样本上取均值（子集与模型无关 → 跨模型可比）。

数据集复用 YAML 里的 ``datasets.booster``（含 input_scale），样本枚举完全等价
``arstereo/eval/datasets.py::collect_booster``：每个场景下所有 ``imN.png`` 都算
一个独立 (scene, light) 样本，多光照共享同一份 GT + mask_cat。

聚合方式：scene-level mean。每个样本里某个 region 有效像素 < ``--min-pixels``
(默认 100) 时，该 sample 在该 region 不计入均值，避免拖偏。

用法:
    cd ARStereo/
    CUDA_VISIBLE_DEVICES=0 python evaluate.py --bench booster
    CUDA_VISIBLE_DEVICES=0 python evaluate.py --bench booster --models arstereo
    CUDA_VISIBLE_DEVICES=0 python evaluate.py --bench booster --max-samples 4 --vis
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arstereo.eval.registry import DEFAULT_CONFIG, build_model, load_config  # noqa: E402

DATASET_KEY = "booster"  # 复用同一份 YAML 项

# ---------------------------------------------------------------------------
# Region definitions: name -> (lambda mask_cat -> bool array)
# ---------------------------------------------------------------------------
REGIONS: dict[str, "callable[[np.ndarray], np.ndarray]"] = {
    "all":      lambda m: np.ones_like(m, dtype=bool),
    "trans":    lambda m: m == 3,
    "no_trans": lambda m: (m == 0) | (m == 1) | (m == 2),
    "class0":   lambda m: m == 0,
    "class1":   lambda m: m == 1,
    "class2":   lambda m: m == 2,
    "class3":   lambda m: m == 3,
}

BAD_THRESHOLDS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
METRIC_KEYS = ("epe", "rms", "bad2", "bad3", "bad4", "bad5", "bad6", "bad8")

# ---------------------------------------------------------------------------
# Sample collection: (scene_dir_relpath, light_idx) → paths
# ---------------------------------------------------------------------------

_IM_RE = re.compile(r"^im(\d+)\.png$")


def collect_booster_with_mask(input_root: Path) -> list[dict]:
    """Same enumeration as ``collect_booster`` but additionally records
    ``mask_cat_path`` for each sample. One entry per (scene, light_idx)."""
    if not input_root.exists():
        raise FileNotFoundError(f"input-root does not exist: {input_root}")
    samples: list[dict] = []
    seen: set[Path] = set()
    for cam00 in sorted(input_root.rglob("camera_00")):
        if not cam00.is_dir():
            continue
        scene_dir = cam00.parent
        if scene_dir in seen:
            continue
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

        try:
            rel = scene_dir.relative_to(input_root)
        except ValueError:
            rel = Path(scene_dir.name)
        scene_tag = str(rel).replace("/", "__")

        mask_cat = scene_dir / "mask_cat.png"
        if not mask_cat.exists():
            # 没有 category 标注的场景跳过——它在 booster_tran 里没有意义。
            continue

        # Booster occlusion mask (255 = valid non-occluded) → noc split,
        # same file bench_standard's booster dataset uses for its noc_* metrics.
        occ_mask = scene_dir / "mask_00.png"

        light_indices: list[int] = []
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
                "scene_dir": scene_tag,
                "light": light_idx,
                "left_path": left,
                "right_path": right,
                "gt_path": gt,
                "mask_cat_path": mask_cat,
                "occ_mask_path": occ_mask if occ_mask.exists() else None,
            })
    return samples


# ---------------------------------------------------------------------------
# Per-region metrics
# ---------------------------------------------------------------------------

def _region_metrics(diff: np.ndarray) -> dict:
    """diff = pred - gt, 1-D array over the region's valid pixels."""
    abs_e = np.abs(diff).astype(np.float32)
    sq    = (diff.astype(np.float32)) ** 2
    out: dict = {
        "epe": round(float(abs_e.mean()), 6),
        "rms": round(float(np.sqrt(sq.mean())), 6),
    }
    for t in BAD_THRESHOLDS:
        out[f"bad{int(t)}"] = round(float((abs_e > t).astype(np.float32).mean()), 6)
    return out


def sample_region_metrics(
    pred: np.ndarray, gt: np.ndarray, valid: np.ndarray,
    mask_cat: np.ndarray, min_pixels: int,
    occ: Optional[np.ndarray] = None,
) -> dict[str, dict]:
    """Returns {region_name: metric_dict} for every region with >= min_pixels.

    ``occ`` follows the framework convention (see ``sample_metrics``): occ>0
    marks OCCLUDED pixels, so noc = region & occ==0. When the noc subset of a
    region has >= min_pixels, ``noc_``-prefixed metrics are added alongside.
    """
    v = valid > 0
    has_occ = occ is not None and occ.shape[:2] == v.shape[:2] and occ.sum() > 0
    out: dict[str, dict] = {}
    for name, fn in REGIONS.items():
        m = v & fn(mask_cat)
        n = int(m.sum())
        if n < min_pixels:
            continue
        d = pred[m] - gt[m]
        r = _region_metrics(d)
        r["num_valid_px"] = n
        if has_occ:
            m_noc = m & (occ == 0)
            n_noc = int(m_noc.sum())
            if n_noc >= min_pixels:
                d_noc = pred[m_noc] - gt[m_noc]
                for k, val in _region_metrics(d_noc).items():
                    r[f"noc_{k}"] = val
                r["noc_num_valid_px"] = n_noc
        out[name] = r
    return out


# ---------------------------------------------------------------------------
# Main eval loop
# ---------------------------------------------------------------------------

def run_eval(
    input_root: Path,
    output_root: Path,
    infer_fn,
    input_scale: float = 1.0,
    max_scenes: int = 0,
    desc: Optional[str] = None,
    save_vis: bool = False,
    min_pixels: int = 100,
    mask_max_disp: float = 192.0,
) -> dict[str, dict]:
    """Returns per-sample dict: {scene_key: {region: metric_dict, ...}}."""
    from tqdm import tqdm

    from arstereo.eval.datasets import (
        align_gt_to_pred, load_gt_disp, load_occlusion_mask, resize_for_inference,
    )

    samples = collect_booster_with_mask(input_root)
    if max_scenes > 0:
        # 'scene' here means a (scene_dir, light) combo; cap on N samples.
        samples = samples[:max_scenes]
    if not samples:
        raise RuntimeError(f"No samples found under {input_root}")

    output_root.mkdir(parents=True, exist_ok=True)
    all_metrics: dict[str, dict] = {}

    if save_vis:
        from arstereo.eval.visualise import make_out_dirs, save_visualisations

    # 同一 (scene_dir) 下多个 light 共享 GT + mask_cat + occ：缓存以避免重复读盘。
    gt_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}

    with tqdm(total=len(samples), desc=desc or "eval booster_tran") as pbar:
        for s in samples:
            scene = s["scene"]
            left_bgr = cv2.imread(str(s["left_path"]))
            right_bgr = cv2.imread(str(s["right_path"]))
            if left_bgr is None or right_bgr is None:
                print(f"[skip] cannot read images for {scene}")
                pbar.update(1); continue
            left_rgb  = cv2.cvtColor(left_bgr,  cv2.COLOR_BGR2RGB)
            right_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)
            orig_h, orig_w = left_rgb.shape[:2]

            left_inf, right_inf = resize_for_inference(left_rgb, right_rgb, input_scale)
            pred = infer_fn(left_inf, right_inf)
            if pred.ndim != 2:
                pred = pred.squeeze()
            pred = pred.astype(np.float32)

            sd = s["scene_dir"]
            cached = gt_cache.get(sd)
            if cached is None or cached[0].shape != pred.shape:
                gt_full, valid_full = load_gt_disp(s["gt_path"], "booster_npy", 5000.0)
                mask_cat_full = cv2.imread(str(s["mask_cat_path"]), cv2.IMREAD_UNCHANGED)
                if mask_cat_full is None:
                    print(f"[skip] cannot read mask_cat for {scene}")
                    pbar.update(1); continue
                # mask_00 → occ mask (occ>0 = occluded), bench_standard booster 约定。
                occ_full = load_occlusion_mask(
                    s.get("occ_mask_path"), None, "booster_npy", valid_full,
                )
                # GT/valid resize: NEAREST + scale_x for disp; mask_cat: NEAREST only.
                gt_q, valid_q, occ_q = align_gt_to_pred(
                    gt_full, valid_full, occ_full,
                    pred.shape[:2], (orig_h, orig_w),
                )
                valid_q = (valid_q & (gt_q < mask_max_disp).astype(valid_q.dtype))
                ph, pw = pred.shape[:2]
                if mask_cat_full.shape[:2] != (ph, pw):
                    mask_cat_q = cv2.resize(
                        mask_cat_full.astype(np.uint8),
                        (pw, ph), interpolation=cv2.INTER_NEAREST,
                    )
                else:
                    mask_cat_q = mask_cat_full.astype(np.uint8)
                gt_cache[sd] = (gt_q, valid_q, mask_cat_q, occ_q)
            gt_q, valid_q, mask_cat_q, occ_q = gt_cache[sd]

            if save_vis:
                out_dirs = make_out_dirs(output_root, scene)
                save_visualisations(
                    out_dirs, "main",
                    left_bgr, right_bgr, pred, gt_q, valid_q,
                    errormetric="bad 2.0", dilation=1,
                )

            regs = sample_region_metrics(pred, gt_q, valid_q, mask_cat_q, min_pixels, occ=occ_q)
            if regs:
                regs["_scene_dir"] = s["scene_dir"]
                regs["_light"]     = s["light"]
            all_metrics[scene] = regs
            pbar.update(1)

    return all_metrics


# ---------------------------------------------------------------------------
# Aggregation + JSON writer
# ---------------------------------------------------------------------------

def _aggregate_region(samples: list[dict], region: str) -> dict:
    vals = [s[region] for s in samples if region in s]
    out: dict = {"num_samples": len(vals)}
    if not vals:
        return out
    for k in METRIC_KEYS:
        kv = [v[k] for v in vals if k in v]
        if kv:
            out[k] = round(float(np.mean(kv)), 6)
        # noc 子集：只在拥有 noc 键的样本上取均值（子集与模型无关 → 跨模型可比）。
        nk = f"noc_{k}"
        nkv = [v[nk] for v in vals if nk in v]
        if nkv:
            out[nk] = round(float(np.mean(nkv)), 6)
    out["num_samples_noc"] = sum(1 for v in vals if "noc_epe" in v)
    return out


def write_metrics_json(
    all_metrics: dict[str, dict],
    output_root: Path,
    model_info: dict,
    dataset_path: str,
    output_filename: str = "metrics.json",
) -> dict:
    populated = [v for v in all_metrics.values() if v]

    overall = {r: _aggregate_region(populated, r) for r in REGIONS}

    per_scene: dict[str, dict] = {}
    by_dir: "dict[str, list]" = defaultdict(list)
    for v in populated:
        by_dir[v["_scene_dir"]].append(v)
    for sd, bucket in sorted(by_dir.items()):
        per_scene[sd] = {r: _aggregate_region(bucket, r) for r in REGIONS}

    per_sample_clean = {
        scene: {k: vv for k, vv in v.items() if not k.startswith("_")}
        for scene, v in all_metrics.items() if v
    }

    out = {
        "dataset": "booster_tran",
        "dataset_path": dataset_path,
        "model": model_info,
        "regions": list(REGIONS),
        "bad_thresholds_px": list(BAD_THRESHOLDS),
        "overall": overall,
        "per_scene": per_scene,
        "per_sample": per_sample_clean,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    out_path = output_root / output_filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Wrote {out_path}")
    return out


# ---------------------------------------------------------------------------
# Pretty-print the two tables (Booster paper layout)
# ---------------------------------------------------------------------------

def _row(name: str, agg: dict, prefix: str = "") -> str:
    if not agg or f"{prefix}epe" not in agg:
        return f"{name:<14}{'(empty)':<8}"
    epe   = agg[f"{prefix}epe"]
    rms   = agg[f"{prefix}rms"]
    bads  = [agg.get(f"{prefix}bad{int(t)}", 0.0) * 100 for t in BAD_THRESHOLDS]
    return (
        f"{name:<14}"
        f"{epe:>8.2f}{rms:>8.2f}"
        + "".join(f"{b:>8.2f}" for b in bads)
    )


def _hdr(title: str) -> str:
    cols = ["Region", "EPE", "RMSE"] + [f"{int(t)}px" for t in BAD_THRESHOLDS]
    line = (
        f"{cols[0]:<14}"
        + f"{cols[1]:>8}"
        + f"{cols[2]:>8}"
        + "".join(f"{c:>8}" for c in cols[3:])
    )
    return f"{title}\n" + "-" * len(line) + "\n" + line + "\n" + "-" * len(line)


def print_tables(model_name: str, overall: dict) -> None:
    width = 14 + 8 * (2 + len(BAD_THRESHOLDS))
    print("\n" + "=" * width)
    print(f"  Model: {model_name}")
    print("=" * width)
    print(_hdr("Table 1 — ALL / Trans / No_Trans"))
    for r in ("all", "trans", "no_trans"):
        print(_row(r, overall.get(r, {})))
        if "noc_epe" in overall.get(r, {}):
            print(_row(f"{r} (noc)", overall[r], prefix="noc_"))
    print(_hdr("Table 2 — per Class (mask_cat == i)"))
    for r in ("class0", "class1", "class2", "class3"):
        print(_row(r, overall.get(r, {})))
        if "noc_epe" in overall.get(r, {}):
            print(_row(f"{r} (noc)", overall[r], prefix="noc_"))
    print("=" * width)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Booster transparent / per-class eval")
    p.add_argument("--config", default=str(DEFAULT_CONFIG),
                   help=f"路径/参数 YAML (默认 {DEFAULT_CONFIG.relative_to(REPO_ROOT)})")
    p.add_argument("--models", nargs="+", default=None,
                   help="模型列表 (默认: YAML 里的全部)")
    p.add_argument("--input-root", default=None,
                   help=f"数据集根 (默认读 YAML datasets.{DATASET_KEY}.input_root)")
    p.add_argument("--input-scale", type=float, default=None,
                   help=f"输入降采样比例 (默认读 YAML datasets.{DATASET_KEY}.input_scale)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-samples", type=int, default=0,
                   help="最多评测 N 个 (scene, light) 样本 (0=全部)")
    p.add_argument("--output-dir", default=None,
                   help="结果输出目录 (默认: ARStereo/output_booster_tran_masked<max_disp>)")
    p.add_argument("--vis", action="store_true",
                   help="保存可视化 (dmap/gt/maemap/metricmap/left/right/raw)")
    p.add_argument("--min-pixels", type=int, default=100,
                   help="某 region 有效像素 < 阈值时该样本不参与该 region 均值")
    p.add_argument("--max-disp", type=int, default=192,
                   help="评测 mask 阈值：始终排除 gt >= max_disp 的像素 (默认 192，与论文 Tab. 1 对齐)")
    return p.parse_args()


def main():
    args = parse_args()

    datasets_cfg, models_cfg = load_config(Path(args.config))
    if DATASET_KEY not in datasets_cfg and args.input_root is None:
        raise SystemExit(
            f"YAML 里没有 datasets.{DATASET_KEY}，也没传 --input-root"
        )
    ds_cfg = datasets_cfg.get(DATASET_KEY, {})
    input_root = Path(args.input_root or ds_cfg["input_root"])
    input_scale = float(args.input_scale
                        if args.input_scale is not None
                        else ds_cfg.get("input_scale", 1.0))

    models = args.models or list(models_cfg)
    for m in models:
        if m not in models_cfg:
            raise SystemExit(f"YAML 里没有 {m!r} 的配置")

    if args.output_dir is None:
        args.output_dir = str(REPO_ROOT / f"output_booster_tran_masked{args.max_disp}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"  Config:      {args.config}")
    print(f"  Models:      {', '.join(models)}")
    print(f"  Dataset:     {DATASET_KEY}  ({input_root})")
    print(f"  InputScale:  {input_scale}")
    print(f"  Output:      {output_dir}")
    print(f"  Device:      {args.device}")
    print("=" * 70)
    if not input_root.exists():
        raise SystemExit(f"input_root 不存在: {input_root}")

    summary: dict = {}
    for m_name in models:
        print(f"\n===== [{m_name}] 加载中 =====")
        baseline = build_model(m_name, models_cfg, args.device)

        out = output_dir / m_name / DATASET_KEY
        out.mkdir(parents=True, exist_ok=True)
        print(f"  --- {DATASET_KEY}  input={input_root}  scale={input_scale} ---")

        metrics = run_eval(
            input_root=input_root, output_root=out,
            infer_fn=baseline.infer, input_scale=input_scale,
            max_scenes=args.max_samples, save_vis=args.vis,
            desc=f"{m_name}:booster_tran",
            min_pixels=args.min_pixels,
            mask_max_disp=args.max_disp,
        )
        res = write_metrics_json(
            all_metrics=metrics, output_root=out,
            model_info={"name": baseline.name, **baseline.info()},
            dataset_path=str(input_root),
        )
        summary[m_name] = res["overall"]
        print_tables(m_name, res["overall"])

        per_model_dir = output_dir / m_name
        per_model_dir.mkdir(parents=True, exist_ok=True)
        (per_model_dir / "eval_booster_tran_results.json").write_text(
            json.dumps(res["overall"], indent=2, ensure_ascii=False))

        del baseline
        import torch; torch.cuda.empty_cache()

    # Final cross-model summary (Table 1 + Table 2 stacked)
    if len(models) > 1:
        for table_name, regs in (
            ("Cross-model — Table 1 (ALL/Trans/No_Trans)", ("all", "trans", "no_trans")),
            ("Cross-model — Table 2 (Class 0..3)",         ("class0", "class1", "class2", "class3")),
        ):
            width = 24 + 14 + 8 * (2 + len(BAD_THRESHOLDS))
            print("\n" + "=" * width)
            print(table_name)
            cols = ["Model", "Region", "EPE", "RMSE"] + [f"{int(t)}px" for t in BAD_THRESHOLDS]
            print(
                f"{cols[0]:<24}{cols[1]:<14}"
                + f"{cols[2]:>8}{cols[3]:>8}"
                + "".join(f"{c:>8}" for c in cols[4:])
            )
            print("-" * width)
            for m_name, ov in summary.items():
                for r in regs:
                    print(f"{m_name:<24}" + _row(r, ov.get(r, {})))
            print("=" * width)


if __name__ == "__main__":
    main()
