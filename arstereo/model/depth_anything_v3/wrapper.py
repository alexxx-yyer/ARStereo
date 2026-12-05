"""Native DA3MONO wrapper, exposing the attribute layout PromptStereo's
extractor expects (``pretrained``, ``depth_head``, ``encoder``,
``intermediate_layer_idx``).

This replaces the previous DAv2-facade approach.  Internally it instantiates
DA3's own DinoV2 backbone and DPT head, so the trained weights from
``DA3MONO-LARGE/model.safetensors`` produce numerically correct outputs
(``exp`` activation, ``refinenet4`` with ``has_residual=False``, full-image
output_conv2 receptive field).
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch
import torch.nn as nn
from safetensors.torch import load_file

from .adapter import DA3BackboneAdapter, DA3DPTHead
from .dinov2.dinov2 import DinoV2 as _DA3DinoV2


# DA3MONO ships with these intermediate layer indices for DPT.
_DA3MONO_OUT_LAYERS: Mapping[str, list[int]] = {
    "vits": [2, 5, 8, 11],
    "vitb": [2, 5, 8, 11],
    "vitl": [4, 11, 17, 23],
    "vitg": [9, 19, 29, 39],
}

_EMBED_DIM: Mapping[str, int] = {
    "vits": 384,
    "vitb": 768,
    "vitl": 1024,
    "vitg": 1536,
}


class DepthAnythingV3(nn.Module):
    """DA3MONO backbone + DPT head, in DAv2-compatible attribute layout."""

    def __init__(
        self,
        encoder: str = "vitl",
        features: int = 256,
        out_channels=(256, 512, 1024, 1024),
        use_bn: bool = False,            # kept for cfg parity; DA3 DPT has no BN
        use_clstoken: bool = False,      # kept for cfg parity; DA3 doesn't gate on this
    ):
        super().__init__()
        if encoder not in _EMBED_DIM:
            raise ValueError(f"unknown encoder {encoder!r}")

        out_layers = _DA3MONO_OUT_LAYERS[encoder]

        backbone = _DA3DinoV2(
            name=encoder,
            out_layers=out_layers,
            alt_start=-1,
            qknorm_start=-1,
            rope_start=-1,
            cat_token=False,
        )
        self.pretrained = DA3BackboneAdapter(backbone)

        self.depth_head = DA3DPTHead(
            dim_in=_EMBED_DIM[encoder],
            output_dim=1,
            activation="exp",
            features=features,
            out_channels=tuple(out_channels),
            patch_size=14,
            pos_embed=False,
            down_ratio=1,
            head_name="depth",
            use_sky_head=True,   # constructed so DA3 ckpt loads strict-clean
        )

        self.encoder = encoder
        self.intermediate_layer_idx = {encoder: out_layers}

    # ------------------------------------------------------------------
    # Pretrained-weight loading (DA3 native ckpt format)
    # ------------------------------------------------------------------
    def load_pretrained(self, ckpt_path):
        """Load a DA3MONO safetensors ckpt directly; no key remapping."""
        ckpt_path = str(ckpt_path)
        sd = load_file(ckpt_path)

        backbone_state = {}
        head_state = {}
        for k, v in sd.items():
            k = k.removeprefix("model.")
            if k.startswith("backbone.pretrained."):
                backbone_state[k[len("backbone.pretrained.") :]] = v
            elif k.startswith("head."):
                head_state[k[len("head.") :]] = v
            # any other top-level keys (e.g. metric branch) are ignored.

        m1, u1 = self.pretrained.dinov2.pretrained.load_state_dict(
            backbone_state, strict=False
        )
        m2, u2 = self.depth_head.load_state_dict(head_state, strict=False)
        return {"backbone_missing": m1, "backbone_unexpected": u1,
                "head_missing": m2, "head_unexpected": u2}
