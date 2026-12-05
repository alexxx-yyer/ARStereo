"""Abstract interface every stereo baseline implements.

Adapted from MoGe's ``MGEBaselineInterface`` but specialised for stereo:
adapters take a left/right image pair and return a disparity map.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class StereoBaseline:
    """Interface every baseline adapter in ``baselines/`` must implement."""

    #: Human-readable name used in output directory naming and ``metrics.json``.
    name: str = "stereo_baseline"

    #: Device the baseline runs on (``torch.device`` once torch is imported).
    device: Any = "cuda"

    @classmethod
    def from_config(cls, cfg) -> "StereoBaseline":
        """Hydra entry point. Subclasses accept their own cfg schema."""
        raise NotImplementedError

    def infer(self, left_rgb: np.ndarray, right_rgb: np.ndarray) -> np.ndarray:
        """Run inference.

        ``left_rgb``/``right_rgb`` are ``HxWx3`` arrays in RGB order with
        values already in the [0, 255] range (the same convention the
        original ``run_eval_loop`` hands to per-model infer_fns).
        Returns a ``HxW`` float32 disparity map.
        """
        raise NotImplementedError

    def info(self) -> dict:
        """Extra model metadata embedded in ``metrics.json``."""
        return {}
