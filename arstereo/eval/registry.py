"""Model registry + YAML loading shared by every eval entry script.

``bench_standard.py`` / ``bench_booster.py`` both read
the same ``configs.yaml`` and the same ``MODEL_CLASSES``; add a new model key
here once and every script picks it up.
"""

from __future__ import annotations

import importlib
import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]                    # .../ARStereo
DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs.yaml"


# key -> (adapter module, class). Each model's YAML section is passed to the
# class constructor as keyword arguments (``device`` is injected at runtime).
MODEL_CLASSES = {
    # final model (train_mix_v4)
    "arstereo":           ("arstereo.eval.arstereo_baseline", "Baseline"),
}


def build_model(name: str, models_cfg: dict, device: str):
    if name not in MODEL_CLASSES:
        raise SystemExit(f"未知模型 {name!r}; 已知: {list(MODEL_CLASSES)}")
    mod_name, cls_name = MODEL_CLASSES[name]
    cls = getattr(importlib.import_module(mod_name), cls_name)
    return cls(device=device, **models_cfg[name])


# ---------------------------------------------------------------------------
# YAML loading with ${var} substitution + relative-path resolution
# ---------------------------------------------------------------------------
_VAR_RE = re.compile(r"\$\{([^}]+)\}")


def _substitute(value, vars_map):
    if isinstance(value, str):
        prev = None
        while prev != value and "${" in value:
            prev = value
            value = _VAR_RE.sub(lambda m: str(vars_map.get(m.group(1), m.group(0))), value)
        return value
    if isinstance(value, dict):
        return {k: _substitute(v, vars_map) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, vars_map) for v in value]
    return value


def _resolve_path(value, anchor):
    """Resolve a filesystem-like string value against ``anchor`` if it is not absolute."""
    if not isinstance(value, str):
        return value
    # Heuristic: treat as path iff it contains a slash or looks like a .pth/.yaml/.safetensors path.
    if "/" not in value and not any(value.endswith(ext) for ext in (".pth", ".yaml", ".safetensors")):
        return value
    p = Path(value)
    if not p.is_absolute():
        p = (anchor / p).resolve()
    return str(p)


def _resolve_paths_in_dict(d, anchor):
    return {k: _resolve_path(v, anchor) if isinstance(v, str) else v for k, v in d.items()}


def load_config(config_path: Path):
    import yaml
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    paths = raw.get("paths", {})
    # ${DATA_ROOT} comes from the environment (default: <repo>/datasets).
    paths = {"DATA_ROOT": os.environ.get("DATA_ROOT", "datasets"), **paths}
    # Resolve paths section itself (two-pass — the values may reference each other).
    paths = _substitute(paths, paths)

    # Every other section sees the fully-substituted `paths` as the var map.
    datasets = _substitute(raw.get("datasets", {}), paths)
    models   = _substitute(raw.get("models",   {}), paths)

    # Resolve relative paths against REPO_ROOT.
    datasets = {k: _resolve_paths_in_dict(v, REPO_ROOT) for k, v in datasets.items()}
    models   = {k: _resolve_paths_in_dict(v, REPO_ROOT) for k, v in models.items()}
    return datasets, models
