"""DAv3-native stereo feature encoder for cost-volume matching.

Replaces the DPT-style ``stereo_head = copy.deepcopy(mono_head)`` pattern
used in the original DAv3-with-fusion variant. The previous design
shoehorned DAv3 features through a DAv2-shaped DPT decoder (intended for
dense depth regression), then projected back down via ``Feat_transfer``.

This module instead:

  * Takes raw ViT intermediate patch features (no DPT refinenet).
  * Per-scale independent projection (no top-down fusion across scales).
  * Outputs at PromptStereo's native ``cfg.feat_dim`` widths directly so
    ``Feat_transfer`` is no longer needed.
  * Scale convention: with ``normalize_image`` applying a 14/16 pre-scale,
    the patch grid is at H/16; ``resize_layers`` ratios (4, 2, 1, 1/2) align
    the four outputs to (H/4, H/8, H/16, H/32) matching ``stem_list[1..4]``.

Trained from scratch (no warm-start from depth_head); the goal is to learn
matching-discriminative features rather than depth-regression features.
"""
from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn


class DAv3StereoMatchHead(nn.Module):
    def __init__(
        self,
        dim_in: int,
        out_channels: Sequence[int],
        patch_size: int = 14,
        intermediate_layer_idx: Sequence[int] = (0, 1, 2, 3),
    ):
        super().__init__()
        if len(out_channels) != 4:
            raise ValueError(f"expects 4 multi-scale outputs, got {len(out_channels)}")
        self.patch_size = patch_size
        self.intermediate_layer_idx = list(intermediate_layer_idx)

        oc0, oc1, oc2, oc3 = out_channels

        # Per-layer 1x1 projection: ViT hidden dim -> target channels
        self.projects = nn.ModuleList(
            [
                nn.Conv2d(dim_in, oc, kernel_size=1, stride=1, padding=0)
                for oc in out_channels
            ]
        )

        # Spatial resize aligns each scale to PromptStereo's stem resolutions.
        # Matches the DPT convention (4x, 2x, identity, /2 on the patch grid).
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(oc0, oc0, kernel_size=4, stride=4, padding=0),
                nn.ConvTranspose2d(oc1, oc1, kernel_size=2, stride=2, padding=0),
                nn.Identity(),
                nn.Conv2d(oc3, oc3, kernel_size=3, stride=2, padding=1),
            ]
        )

        # Residual refinement per scale. InstanceNorm chosen for consistency
        # with PromptStereo's existing Feat_transfer / desc / hourglass style.
        self.refine = nn.ModuleList(
            [self._make_refine_block(oc) for oc in out_channels]
        )

    @staticmethod
    def _make_refine_block(c: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(c),
        )

    @staticmethod
    def _unpack(vit_feat) -> List[torch.Tensor]:
        feats: List[torch.Tensor] = []
        for item in vit_feat:
            if isinstance(item, (tuple, list)):
                feats.append(item[0])
            else:
                feats.append(item)
        return feats

    def forward(self, vit_feat, patch_h: int, patch_w: int) -> List[torch.Tensor]:
        feats = self._unpack(vit_feat)
        out: List[torch.Tensor] = []
        for i, take_idx in enumerate(self.intermediate_layer_idx):
            x = feats[take_idx]
            B, _, C = x.shape
            x = x.permute(0, 2, 1).contiguous().reshape(B, C, patch_h, patch_w)
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            x = x + self.refine[i](x)  # residual matching refinement
            out.append(x)
        return out
