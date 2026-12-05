"""ARStereo eval adapter.

The architecture is built from ``configs/model/arstereo.yaml`` — the exact
config ``train.py`` instantiates — so train and eval cannot drift apart.
Only the DAv3 backbone checkpoint path is overridden (it is relative to the
repo root in the training config).
"""

from __future__ import annotations

import numpy as np
import torch

from arstereo.eval.baseline import StereoBaseline
from arstereo.eval.registry import REPO_ROOT
from arstereo.utils.padder import InputPadder

MODEL_CFG = REPO_ROOT / "configs" / "model" / "arstereo.yaml"


def build_arstereo(dav3_ckpt: str):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(MODEL_CFG)
    cfg.instance.cfg.pretrained_model.checkpoint = str(dav3_ckpt)
    return instantiate(cfg.instance)


def load_state_dict(path: str) -> dict:
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(path)
    else:
        raw = torch.load(path, map_location="cpu")
        state_dict = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    return {
        (k[len("module."):] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


class Baseline(StereoBaseline):
    name = "ARStereo"

    def __init__(
        self,
        restore_ckpt: str,
        dav3_ckpt: str,
        valid_iters: int = 32,
        device: str = "cuda",
    ):
        self.restore_ckpt = restore_ckpt
        self.dav3_ckpt = dav3_ckpt
        self.valid_iters = int(valid_iters)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        model = build_arstereo(dav3_ckpt)
        missing, unexpected = model.load_state_dict(load_state_dict(restore_ckpt), strict=False)
        if missing or unexpected:
            print(f"  [ARStereo] missing={missing[:8]} unexpected={unexpected[:8]}")
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def infer(self, left_rgb: np.ndarray, right_rgb: np.ndarray) -> np.ndarray:
        img1 = torch.from_numpy(left_rgb).permute(2, 0, 1).float().unsqueeze(0).to(self.device)
        img2 = torch.from_numpy(right_rgb).permute(2, 0, 1).float().unsqueeze(0).to(self.device)
        padder = InputPadder(img1.shape, divis_by=32)
        img1_p, img2_p = padder.pad(img1, img2)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            disp = self.model(img1_p, img2_p, iters=self.valid_iters, test_mode=True)
        return padder.unpad(disp).squeeze().cpu().numpy().astype(np.float32)

    def info(self) -> dict:
        return {
            "restore_ckpt": self.restore_ckpt,
            "dav3_ckpt": self.dav3_ckpt,
            "valid_iters": self.valid_iters,
        }
