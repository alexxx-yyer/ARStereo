<div align="center">

# ARStereo: Rethinking Monocular Geometry Priors for Zero-Shot Non-Lambertian Stereo Matching

**Zhiyue Zhang**<sup>\*</sup> · **Muxin Liu**<sup>\*</sup> · **Xiaoyang Lyu** · **Xiaojuan Qi**<sup>†</sup>

The University of Hong Kong

<sup>\*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author

### AAAI 2027

Paper (coming soon) · arXiv (coming soon) · ARS Dataset (coming soon)

</div>

<p align="center">
  <img src="assets/teaser.png" width="480" alt="ARStereo teaser: accuracy comparison with state-of-the-art stereo methods and visual results on Booster">
</p>

> [!NOTE]
> This repository is a placeholder. Code, pretrained models, and the ARS dataset will be released here. Watch this repository to get notified.

## News

- **[2026-12]** ARStereo is accepted to AAAI 2027. Repository created.

## Abstract

Recent stereo foundation models, enabled by large-scale training data and pretrained visual representations, have demonstrated strong zero-shot generalization across diverse scenes. Nevertheless, they remain unreliable on non-Lambertian surfaces, such as reflective and transparent objects, where view-dependent appearance makes binocular correspondence inherently ambiguous. Although targeted training data can improve performance in these challenging regions, excessive specialization may compromise the general matching capability of stereo foundation models. To address this challenge, we propose **ARStereo**, a framework that combines complementary model-level and data-level designs. At the model level, we introduce a Monocular-to-Stereo Adapter (M2SA), which transforms intermediate representations from a frozen monocular depth foundation model into multi-scale, matching-aware structural features before cost-volume construction. We further incorporate surface-consistency guidance into recurrent refinement, leveraging local geometric discrepancies between monocular and stereo estimates to guide disparity updates. Together, these designs enable the stereo network to exploit hierarchical geometric priors as effective complementary cues when binocular evidence is unreliable. At the data level, we construct the Ambiguous Regions Stereo (ARS) dataset, comprising 25K synthetic stereo pairs with diverse objects, non-Lambertian materials, and illumination conditions. By balancing ARS with general stereo training data, ARStereo improves matching in challenging regions while preserving broad zero-shot generalization. Experiments show that ARStereo achieves state-of-the-art performance on Booster and substantial improvements on reflective and transparent regions, while maintaining leading or competitive zero-shot accuracy on KITTI and Middlebury. Qualitative results further demonstrate robust generalization to in-the-wild non-Lambertian scenes.

## Method

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="ARStereo architecture overview">
</p>

**(a)** Overview of ARStereo. The Monocular-to-Stereo Adapter (M2SA) converts the frozen encoder features (the DINOv2 ViT of DA3-Mono) into multi-scale matching-aware stereo features for cost-volume construction and initial disparity prediction, and the GRU refines the disparity under Surface-Consistency Guidance (SCG).
**(b)** M2SA performs stereo channel adaptation, pyramid scale alignment, and local matching refinement on multi-level DA3-Mono features.
**(c)** SCG fuses the normal discrepancy between the monocular and stereo branches into the context feature to guide each recurrent update.

## Release Plan

- [ ] Inference code and pretrained checkpoints
- [ ] Evaluation scripts (KITTI 2012 / 2015, Middlebury, Booster)
- [ ] Training code
- [ ] ARS dataset (25K synthetic stereo pairs)

## Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{zhang2027arstereo,
  title     = {ARStereo: Rethinking Monocular Geometry Priors for Zero-Shot Non-Lambertian Stereo Matching},
  author    = {Zhang, Zhiyue and Liu, Muxin and Lyu, Xiaoyang and Qi, Xiaojuan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
