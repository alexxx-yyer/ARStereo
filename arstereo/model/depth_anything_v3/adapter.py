"""Adapters that bridge DA3's native modules and PromptStereo's call sites.

PromptStereo's FeatureExtractor (model/promptstereo/extractor.py) was written
against DAv2 and expects:

  pretrained.get_intermediate_layers(x, layer_idx, return_class_token=True)
      -> tuple of (patch_features [B, N, C], cls_token [B, C]) per layer

  depth_head(vit_feat, patch_h, patch_w, return_mono=True)
      -> (mono_feat, depth)
  depth_head(vit_feat, patch_h, patch_w, return_stereo=True)
      -> [path_1, path_2, path_3, path_4]

DA3's modules use 5D input (B, S, 3, H, W) and a different DPT forward
signature.  The two adapters here translate the API while preserving DA3's
original numerical behaviour (exp activation, refinenet4 has_residual=False,
output_conv1 -> upsample -> output_conv2 ordering).
"""
from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dinov2.dinov2 import DinoV2 as _DA3DinoV2
from .dpt import DPT as _DA3DPT
from .head_utils import custom_interpolate


# ---------------------------------------------------------------------------
# Backbone adapter
# ---------------------------------------------------------------------------
class DA3BackboneAdapter(nn.Module):
    """Wrap DA3 DinoV2 so that ``get_intermediate_layers(x, n,
    return_class_token=True)`` matches DAv2's signature.

    DA3's DinoVisionTransformer expects 5D input ``(B, S, 3, H, W)`` and
    returns features and camera tokens of shape ``(B, S, ...)``.  We squeeze
    the singleton ``S`` dimension on the way in/out so PromptStereo, which
    works with 4D ``(B, 3, H, W)`` images, can keep using the DAv2 calling
    convention.
    """

    def __init__(self, dinov2: _DA3DinoV2):
        super().__init__()
        self.dinov2 = dinov2

    @property
    def embed_dim(self) -> int:
        return self.dinov2.pretrained.embed_dim

    @property
    def patch_size(self) -> int:
        return self.dinov2.pretrained.patch_size

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n,
        return_class_token: bool = False,
        **kwargs,
    ):
        if x.dim() == 4:
            x = x.unsqueeze(1)  # (B, 1, 3, H, W)
        elif x.dim() != 5:
            raise ValueError(f"expected 4D or 5D input, got {tuple(x.shape)}")

        outputs, _aux = self.dinov2.pretrained.get_intermediate_layers(
            x, n, **kwargs
        )

        ret = []
        for feat, cam_tok in outputs:
            # feat:    (B, S, N_patch, C) -> (B, N_patch, C)  (S=1)
            # cam_tok: (B, S, C)          -> (B, C)
            feat = feat.squeeze(1)
            if cam_tok.dim() == 3:
                cam_tok = cam_tok.squeeze(1)
            if return_class_token:
                ret.append((feat, cam_tok))
            else:
                ret.append(feat)
        return tuple(ret)

    def forward(self, x):  # parity with nn.Module convention
        return self.get_intermediate_layers(
            x, self.dinov2.out_layers, return_class_token=True
        )


# ---------------------------------------------------------------------------
# DPT head adapter
# ---------------------------------------------------------------------------
class DA3DPTHead(_DA3DPT):
    """DA3 DPT with PromptStereo's ``return_mono`` / ``return_stereo`` calling
    convention.

    Numerical behaviour:
      * Backbone -> 4 stage projections + resize_layers (DA3 native).
      * 4-level top-down fusion via ``refinenet4..1`` (refinenet4 has
        ``has_residual=False`` to match DA3).
      * Mono head: ``mono_feat = output_conv1_v3(path_1)`` at ``mono_feat_dim``
        channels (default 256, DAv3-native; replaces the 128-ch DAv2-compat
        output_conv1 used in the dav3-with-fusion variant).  Depth is computed
        by DA3's own pipeline (``output_conv1 -> custom_interpolate(H, W) ->
        output_conv2 -> exp``) at full resolution, then resized back to
        ``mono_feat``'s spatial shape so the downstream PromptStereo blocks
        (which expect mono_feat and depth to share spatial size) keep
        working.
    """

    INTERMEDIATE_LAYER_IDX_LOCAL: Sequence[int] = (0, 1, 2, 3)

    def __init__(
        self,
        dim_in: int,
        *,
        mono_feat_dim: int = 256,
        **kwargs,
    ) -> None:
        super().__init__(dim_in, **kwargs)
        # DAv3-native wide mono_feat projection used by the redesigned
        # context encoder (replaces the DAv2-compat 128-ch output_conv1 path).
        # The 128-ch output_conv1 / output_conv2 are still present and still
        # drive the depth output for normalize_disparity downstream.
        features = kwargs.get("features", 256)
        self.scratch.output_conv1_v3 = nn.Conv2d(
            features, mono_feat_dim, kernel_size=3, stride=1, padding=1
        )
        self._mono_feat_dim = mono_feat_dim

    def forward(  # type: ignore[override]
        self,
        vit_feat,
        patch_h: int,
        patch_w: int,
        return_mono: bool = False,
        return_stereo: bool = False,
        **kwargs,
    ):
        if return_mono == return_stereo:
            raise ValueError(
                "exactly one of return_mono / return_stereo must be True"
            )

        feats = self._unpack_vit_feat(vit_feat)

        if return_mono:
            B_full = feats[0].shape[0]
            B = B_full // 2  # PromptStereo always passes left+right concatenated
            feats_left = [f[:B] for f in feats]
            return self._forward_mono(feats_left, patch_h, patch_w)
        else:
            return self._forward_stereo(feats, patch_h, patch_w)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _unpack_vit_feat(vit_feat) -> List[torch.Tensor]:
        """Accept either a list of patch-only tensors or a list of
        ``(patch_features, cls_token)`` tuples (DAv2 style with
        ``return_class_token=True``)."""
        feats: List[torch.Tensor] = []
        for item in vit_feat:
            if isinstance(item, (tuple, list)):
                feats.append(item[0])
            else:
                feats.append(item)
        return feats

    def _build_resized_feats(
        self, feats: List[torch.Tensor], patch_h: int, patch_w: int
    ) -> List[torch.Tensor]:
        """Mirror of DA3 ``DPT._forward_impl``'s stage 1 (project + resize)."""
        ph, pw = patch_h, patch_w
        B, _, C = feats[0].shape
        resized = []
        for stage_idx, take_idx in enumerate(self.INTERMEDIATE_LAYER_IDX_LOCAL):
            x = feats[take_idx]
            x = self.norm(x)
            x = x.permute(0, 2, 1).contiguous().reshape(B, C, ph, pw)
            x = self.projects[stage_idx](x)
            if self.pos_embed:
                x = self._add_pos_embed(x, pw * self.patch_size, ph * self.patch_size)
            x = self.resize_layers[stage_idx](x)
            resized.append(x)
        return resized

    def _fuse_all_levels(self, resized: List[torch.Tensor]):
        """Like DA3 ``DPT._fuse`` but exposes all four path levels.

        refinenet4 has ``has_residual=False`` so its forward only consumes the
        deepest feature; refinenet1..3 take (top, lateral) just like DA3.

        Output sizes are locked to the ``layerN_rn`` resolutions so each
        ``path_N`` matches the corresponding ``stem_list[N]`` after
        PromptStereo's ``normalize_image`` 14/16 pre-scale (DAv2 uses the
        same convention in its ``return_stereo`` branch).
        """
        l1, l2, l3, l4 = resized

        l1_rn = self.scratch.layer1_rn(l1)
        l2_rn = self.scratch.layer2_rn(l2)
        l3_rn = self.scratch.layer3_rn(l3)
        l4_rn = self.scratch.layer4_rn(l4)

        path_4 = self.scratch.refinenet4(l4_rn, size=l4_rn.shape[2:])
        up_path_4 = F.interpolate(path_4, size=l3_rn.shape[2:],
                                   mode="bilinear", align_corners=True)
        path_3 = self.scratch.refinenet3(up_path_4, l3_rn, size=l3_rn.shape[2:])
        up_path_3 = F.interpolate(path_3, size=l2_rn.shape[2:],
                                   mode="bilinear", align_corners=True)
        path_2 = self.scratch.refinenet2(up_path_3, l2_rn, size=l2_rn.shape[2:])
        up_path_2 = F.interpolate(path_2, size=l1_rn.shape[2:],
                                   mode="bilinear", align_corners=True)
        path_1 = self.scratch.refinenet1(up_path_2, l1_rn, size=l1_rn.shape[2:])
        return path_1, path_2, path_3, path_4

    # ------------------------------------------------------------------
    # Branch implementations
    # ------------------------------------------------------------------
    def _forward_mono(self, feats, patch_h, patch_w):
        ph, pw = patch_h, patch_w
        resized = self._build_resized_feats(feats, ph, pw)
        path_1, _, _, _ = self._fuse_all_levels(resized)

        # DAv3-native wide mono_feat (default 256 ch) for the context encoder
        mono_feat = self.scratch.output_conv1_v3(path_1)

        # DA3's depth path: depth still uses the original 128-ch output_conv1 +
        # output_conv2 pipeline (DA3 pretrained weights flow through here).
        # mono_feat_for_depth here is a separate 128-ch tensor; do NOT reuse
        # mono_feat above (different channel widths).
        depth_path1 = self.scratch.output_conv1(path_1)
        h_out = int(ph * self.patch_size / self.down_ratio)
        w_out = int(pw * self.patch_size / self.down_ratio)
        fused_full = custom_interpolate(
            depth_path1, (h_out, w_out), mode="bilinear", align_corners=True
        )
        if self.pos_embed:
            fused_full = self._add_pos_embed(
                fused_full, pw * self.patch_size, ph * self.patch_size
            )
        main_logits = self.scratch.output_conv2(fused_full)
        # DA3MONO has output_dim=1 (no conf channel).
        depth_full = self._apply_activation_single(main_logits, self.activation)
        # depth_full: (B, 1, H, W)

        # Resize depth back to mono_feat spatial shape so downstream PromptStereo
        # blocks (StructureEncoder, normalize_disparity + lstsq fuse) keep
        # operating at a single resolution as they did with DAv2.
        depth = F.interpolate(
            depth_full,
            size=mono_feat.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        return mono_feat, depth

    def _forward_stereo(self, feats, patch_h, patch_w):
        resized = self._build_resized_feats(feats, patch_h, patch_w)
        path_1, path_2, path_3, path_4 = self._fuse_all_levels(resized)
        return [path_1, path_2, path_3, path_4]
