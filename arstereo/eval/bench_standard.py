#!/usr/bin/env python3
"""一键评测：ARStereo 模型 × 所有数据集。

路径与可选项全部写在 YAML 里：
    arstereo/eval/configs.yaml
模型注册表：arstereo/eval/registry.py

用法 (在仓库根目录 ARStereo/ 下):
    CUDA_VISIBLE_DEVICES=0 python evaluate.py --bench standard                      # 全部
    CUDA_VISIBLE_DEVICES=0 python evaluate.py --bench standard --models arstereo
    CUDA_VISIBLE_DEVICES=0 python evaluate.py --bench standard --datasets eth3d --max-samples 1
    CUDA_VISIBLE_DEVICES=0 python evaluate.py --bench standard --config my_paths.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arstereo.eval.registry import DEFAULT_CONFIG, build_model, load_config  # noqa: E402


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="一键评测所有数据集 (YAML-driven)")
    p.add_argument("--config", default=str(DEFAULT_CONFIG),
                   help=f"路径/参数 YAML (默认 {DEFAULT_CONFIG.relative_to(REPO_ROOT)})")
    p.add_argument("--models", nargs="+", default=None,
                   help="模型列表 (默认: YAML 里的全部)")
    p.add_argument("--datasets", nargs="+", default=None,
                   help="数据集列表 (默认: YAML 里的全部)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-samples", type=int, default=0,
                   help="每个数据集最多评测 N 个场景 (0=全部, 调试用)")
    p.add_argument("--output-dir", default=None,
                   help="结果输出目录 (默认: ARStereo/output_masked<max_disp>)")
    p.add_argument("--vis", action="store_true",
                   help="保存可视化 (dmap/gt/maemap/metricmap/left/right/raw)")
    p.add_argument("--max-disp", type=int, default=192,
                   help="评测 mask 阈值：始终排除 gt >= max_disp 的像素 (默认 192，与论文 Tab. 1 对齐)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    from arstereo.eval.datasets import DATASET_LOADERS, run_eval_loop, write_metrics_json

    datasets_cfg, models_cfg = load_config(Path(args.config))
    models   = args.models   or list(models_cfg)
    datasets = args.datasets or [d for d in datasets_cfg if d in DATASET_LOADERS]

    for m in models:
        if m not in models_cfg:
            raise SystemExit(f"YAML 里没有 {m!r} 的配置")
    for d in datasets:
        if d not in datasets_cfg:
            raise SystemExit(f"YAML 里没有 {d!r} 的数据集配置")

    if args.output_dir is None:
        args.output_dir = str(REPO_ROOT / f"output_masked{args.max_disp}")
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"  Config:    {args.config}")
    print(f"  Models:    {', '.join(models)}")
    print(f"  Datasets:  {', '.join(datasets)}")
    print(f"  Output:    {output_dir}")
    print(f"  Device:    {args.device}")
    print("=" * 70)

    summary: dict = {}
    for m_name in models:
        print(f"\n===== [{m_name}] 加载中 =====")
        baseline = build_model(m_name, models_cfg, args.device)
        summary[m_name] = {}

        for ds_name in datasets:
            ds = datasets_cfg[ds_name]
            root = Path(ds["input_root"]); scale = float(ds.get("input_scale", 1.0))
            if not root.exists():
                print(f"  [跳过] {ds_name}: {root} 不存在"); continue

            out = output_dir / m_name / ds_name
            out.mkdir(parents=True, exist_ok=True)
            print(f"  --- {ds_name}  input={root}  scale={scale} ---")

            # RICE_log is only meaningful for Booster (multiple lights / GT).
            # Side-channel kwarg leaves all other datasets and third-party
            # callers of run_eval_loop untouched.
            consistency_out: dict = {} if ds_name == "booster" else None
            metrics = run_eval_loop(
                dataset=ds_name, input_root=root, output_root=out,
                infer_fn=baseline.infer, input_scale=scale,
                max_scenes=args.max_samples, save_vis=args.vis,
                desc=f"{m_name}:{ds_name}",
                mask_max_disp=args.max_disp,
                consistency_out=consistency_out,
            )
            res = write_metrics_json(
                all_metrics=metrics, output_root=out, dataset=ds_name,
                model_info={"name": baseline.name, **baseline.info()},
                dataset_path=str(root),
                consistency=(consistency_out or None) if consistency_out else None,
            )
            summary[m_name][ds_name] = res["overall"]

        # Per-model aggregated results live next to the per-dataset metrics.json,
        # so parallel runs on different models don't overwrite each other.
        # MERGE into any existing aggregate (don't clobber): a single-dataset
        # re-run (e.g. `--datasets booster` to add the noc split) must preserve
        # the other datasets' numbers already recorded here.
        per_model_dir = output_dir / m_name
        per_model_dir.mkdir(parents=True, exist_ok=True)
        agg_path = per_model_dir / "eval_all_results.json"
        merged: dict = {}
        if agg_path.exists():
            try:
                merged = json.loads(agg_path.read_text())
            except (json.JSONDecodeError, OSError):
                merged = {}
        merged.update(summary[m_name])
        agg_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False))

        del baseline
        import torch; torch.cuda.empty_cache()

    # Summary table
    hdr_w = 134
    print("\n" + "=" * hdr_w)
    print(f"{'Model':<18}{'Dataset':<24}{'Mask':<6}"
          f"{'bad1%':>8}{'bad2%':>8}{'bad3%':>8}{'bad4%':>8}"
          f"{'EPE':>10}{'RMSE':>10}{'N':>6}{'RICE_log':>12}")
    print("-" * hdr_w)

    def _row(model, dataset, mask, o, prefix=""):
        def g(k): return o.get(f"{prefix}{k}", None)
        vals = [g("bad1"), g("bad2"), g("bad3"), g("bad4"), g("avgerr"), g("rms")]
        if any(v is None for v in vals):
            return
        b1, b2, b3, b4, epe, rmse = vals
        n = o.get(f"{prefix}num_scenes", o.get("num_scenes", 0))
        # RICE_log is only attached for Booster runs (others leave it n/a).
        rl = (o.get("consistency") or {}).get("rice_log") if prefix == "" else None
        rl_str = f"{rl:>12.4f}" if rl is not None else f"{'n/a':>12}"
        print(f"{model:<18}{dataset:<24}{mask:<6}"
              f"{b1*100:>8.2f}{b2*100:>8.2f}{b3*100:>8.2f}{b4*100:>8.2f}"
              f"{epe:>10.4f}{rmse:>10.4f}{n:>6d}{rl_str}")

    for m_name, ds_res in summary.items():
        for ds_name, o in ds_res.items():
            _row(m_name, ds_name, "all", o, prefix="")
            _row(m_name, ds_name, "noc", o, prefix="noc_")
    print("=" * hdr_w)

    for m_name in summary:
        p = output_dir / m_name / "eval_all_results.json"
        print(f"  {m_name:<18} -> {p}")
    print("(每个模型的汇总各自落在 output/<model>/eval_all_results.json；"
          "不再写顶层 eval_all_results.json 避免并行覆盖)")


if __name__ == "__main__":
    main()
