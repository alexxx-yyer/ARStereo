#!/usr/bin/env python3
"""Training script for PromptStereo (entropy injection) with mixed dataset support."""

import os
import hydra
import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import wandb
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from omegaconf import OmegaConf
from hydra.utils import instantiate
from accelerate import Accelerator
from accelerate.utils import set_seed
from accelerate.logging import get_logger
from accelerate import DataLoaderConfiguration
from accelerate.utils import DistributedDataParallelKwargs

from arstereo.model import fetch_model
from arstereo.data import fetch_dataloader
from arstereo.data.stereo_dataset import SceneFlow, SceneFlowSubset, SceneFlowFull
from arstereo.utils.padder import InputPadder


def disp_to_normal(disp):
    """Compute surface normals from disparity map (scale & shift invariant).

    Args:
        disp: [B, 1, H, W] disparity map

    Returns:
        normals: [B, 3, H, W] unit surface normals
    """
    # Sobel-like finite differences for gradients dz/dx, dz/dy where z = disp.
    pad_disp = F.pad(disp, (1, 1, 1, 1), mode='replicate')
    dz_dx = (pad_disp[:, :, 1:-1, 2:] - pad_disp[:, :, 1:-1, :-2]) / 2.0  # [B,1,H,W]
    dz_dy = (pad_disp[:, :, 2:, 1:-1] - pad_disp[:, :, :-2, 1:-1]) / 2.0  # [B,1,H,W]

    # Normal = (-dz/dx, -dz/dy, 1), then normalize.
    ones = torch.ones_like(dz_dx)
    normals = torch.cat([-dz_dx, -dz_dy, ones], dim=1)  # [B, 3, H, W]
    normals = F.normalize(normals, dim=1, p=2)
    return normals


def shape_loss(disp_pred, disp_gt, valid):
    """Surface normal (1 - cosine) loss between predicted and GT disparity.

    Structure-domain supervision: penalizes local gradient/normal mismatch, which
    stays reliable even where the absolute metric scale is off. Returns a graph-
    connected zero when no valid pixel is present so backward never crashes.
    """
    normal_pred = disp_to_normal(disp_pred)
    normal_gt = disp_to_normal(disp_gt)

    cos_sim = (normal_pred * normal_gt).sum(dim=1, keepdim=True)  # [B, 1, H, W]
    loss_map = 1.0 - cos_sim  # [B, 1, H, W], range [0, 2]

    valid_mask = valid.bool()
    if valid_mask.sum() == 0:
        return disp_pred.sum() * 0.0
    return loss_map[valid_mask].mean()


def gray_2_colormap_np(img, cmap='rainbow', max_val=None):
    img = img.cpu().detach().numpy().squeeze()
    assert img.ndim == 2
    img[img < 0] = 0
    mask_invalid = img < 1e-10
    if max_val is None:
        img = img / (img.max() + 1e-8)
    else:
        img = img / (max_val + 1e-8)
    norm = matplotlib.colors.Normalize(vmin=0, vmax=1.1)
    cmap_m = matplotlib.cm.get_cmap(cmap)
    smap = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap_m)
    colormap = (smap.to_rgba(img)[:, :, :3] * 255).astype(np.uint8)
    colormap[mask_invalid] = 0
    return colormap


def sequence_loss(disp_preds, disp_init_pred, disp_gt, valid, loss_gamma=0.9, max_disp=192):
    """Loss function over sequence of disparity predictions."""
    n_predictions = len(disp_preds)
    assert n_predictions >= 1
    disp_loss = 0.0

    mag = disp_gt.abs()
    valid = (valid >= 0.5) & (mag < max_disp)
    assert valid.shape == disp_gt.shape, [valid.shape, disp_gt.shape]
    assert not torch.isinf(disp_gt[valid.bool()]).any()

    # Init disparity loss (smooth L1)
    init_valid = valid.bool() & ~torch.isnan(disp_init_pred)
    if init_valid.any():
        disp_loss += 1.0 * F.smooth_l1_loss(disp_init_pred[init_valid], disp_gt[init_valid], reduction='mean')

    # GRU iteration losses (exponentially weighted L1)
    for i in range(n_predictions):
        adjusted_loss_gamma = loss_gamma ** (15 / (n_predictions - 1)) if n_predictions > 1 else loss_gamma
        i_weight = adjusted_loss_gamma ** (n_predictions - i - 1)
        i_loss = (disp_preds[i] - disp_gt).abs()
        assert i_loss.shape == valid.shape, [i_loss.shape, valid.shape]
        i_valid = valid.bool() & ~torch.isnan(i_loss)
        if i_valid.any():
            disp_loss += i_weight * i_loss[i_valid].mean()

    # If every prediction was NaN (or no valid pixel landed in this crop),
    # disp_loss stayed a Python float. Emit a graph-connected zero so backward
    # doesn't crash; the step becomes a no-op for the optimizer.
    if not isinstance(disp_loss, torch.Tensor):
        disp_loss = sum(p.sum() for p in disp_preds) * 0.0 + disp_init_pred.sum() * 0.0

    # Metrics
    epe = (disp_preds[-1] - disp_gt).abs()
    epe = epe.view(-1)[valid.view(-1)]

    if valid.bool().sum() == 0:
        epe = torch.tensor([0.0], device=disp_gt.device)

    metrics = {
        'train/epe': epe.mean(),
        'train/1px': (epe < 1).float().mean(),
        'train/3px': (epe < 3).float().mean(),
        'train/5px': (epe < 5).float().mean(),
    }
    return disp_loss, metrics


def fetch_optimizer(cfg, model):
    """Create optimizer with differential LR for pretrained vs trainable modules."""
    lower_lr_params = []
    full_lr_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'fnet.stereo_head' in name or 'fnet.feat_transfer' in name:
            lower_lr_params.append(param)
        else:
            full_lr_params.append(param)

    params_dict = [
        {'params': lower_lr_params, 'lr': cfg.lr / 2.0},
        {'params': full_lr_params, 'lr': cfg.lr},
    ]
    optimizer = optim.AdamW(params_dict, lr=cfg.lr, weight_decay=cfg.wdecay, eps=1e-8)

    pct_start = float(getattr(cfg, 'pct_start', 0.01))
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, [cfg.lr / 2.0, cfg.lr], cfg.total_step + 100,
        pct_start=pct_start, cycle_momentum=False, anneal_strategy='linear'
    )

    return optimizer, scheduler


@hydra.main(version_base=None, config_path='configs', config_name='train_mix_v4')
def main(cfg):
    set_seed(cfg.seed)
    logger = get_logger(__name__)
    Path(cfg.save_path).mkdir(exist_ok=True, parents=True)

    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        mixed_precision='bf16',
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True),
        log_with='wandb',
        kwargs_handlers=[kwargs],
        step_scheduler_with_optimizer=False,
    )
    accelerator.init_trackers(
        project_name=cfg.project_name,
        config=OmegaConf.to_container(cfg, resolve=True),
        init_kwargs={'wandb': cfg.wandb},
    )

    # Training dataset
    if cfg.get('train_dataset', None):
        # Config-driven: supports arbitrary dataset combinations with ratio-based sampling
        train_dataset, train_loader = fetch_dataloader(
            cfg, cfg.train_dataset, cfg.train_dataloader, logger, return_dataset=True)
    else:
        # Legacy: SceneFlow-only (backward compatible)
        DatasetCls = SceneFlowSubset if cfg.sceneflow_subset else SceneFlow
        dataset_kwargs = dict(aug_params=cfg.aug_params, root=cfg.sceneflow_root, things_test=False)
        if not cfg.sceneflow_subset:
            dataset_kwargs['dstype'] = cfg.sceneflow_dstype
        train_dataset = DatasetCls(**dataset_kwargs)
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=cfg.batch_size // cfg.num_gpu,
            pin_memory=True, shuffle=True, num_workers=4, drop_last=True,
        )
    logger.info(f"Training samples: {len(train_dataset)}")

    # Validation dataset
    if cfg.get('val_dataset', None):
        val_datasets = []
        for name in cfg.val_dataset:
            ds = instantiate(cfg.val_dataset[name].instance)
            logger.info(f'Validation: reading {len(ds)} samples from {name}.')
            val_datasets.append(ds)
        from torch.utils.data import ConcatDataset
        val_dataset = ConcatDataset(val_datasets) if len(val_datasets) > 1 else val_datasets[0]
    else:
        DatasetCls = SceneFlowSubset if cfg.sceneflow_subset else SceneFlow
        val_kwargs = dict(root=cfg.sceneflow_root, things_test=True)
        if not cfg.sceneflow_subset:
            val_kwargs['dstype'] = cfg.sceneflow_dstype
        val_dataset = DatasetCls(**val_kwargs)
    logger.info(f"Validation samples: {len(val_dataset)}")
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=8,
        pin_memory=True, shuffle=False, num_workers=4, drop_last=False,
    )

    # Model
    model = fetch_model(cfg, logger)

    # Optionally restore checkpoint (model weights only, for fine-tuning)
    if cfg.restore_ckpt is not None:
        logger.info(f"Loading checkpoint from {cfg.restore_ckpt}")
        if cfg.restore_ckpt.endswith('.safetensors'):
            from safetensors.torch import load_file
            state = load_file(cfg.restore_ckpt)
        else:
            ckpt = torch.load(cfg.restore_ckpt, map_location='cpu')
            state = ckpt.get('state_dict', ckpt)
        clean = {k.replace('module.', '', 1) if k.startswith('module.') else k: v
                 for k, v in state.items()}
        model.load_state_dict(clean, strict=True)
        logger.info("Checkpoint loaded successfully")

    # Log trainable params
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total params: {total_params / 1e6:.1f}M, Trainable: {trainable_params / 1e6:.1f}M")

    optimizer, lr_scheduler = fetch_optimizer(cfg, model)
    train_loader, model, optimizer, lr_scheduler, val_loader = accelerator.prepare(
        train_loader, model, optimizer, lr_scheduler, val_loader
    )
    model.to(accelerator.device)

    # Resume full training state (model + optimizer + scheduler + step)
    initial_step = 0
    resume_ckpt = cfg.get('resume_ckpt', None)
    if resume_ckpt is not None:
        if resume_ckpt == 'latest':
            resume_path = Path(cfg.save_path) / 'latest.pth'
        else:
            resume_path = Path(resume_ckpt)
        if resume_path.exists():
            logger.info(f"Resuming training from {resume_path}")
            ckpt = torch.load(resume_path, map_location='cpu')
            accelerator.unwrap_model(model).load_state_dict(ckpt['model'], strict=True)
            optimizer.load_state_dict(ckpt['optimizer'])
            lr_scheduler.load_state_dict(ckpt['lr_scheduler'])
            initial_step = ckpt['step'] + 1
            del ckpt
            set_seed(cfg.seed + initial_step)
            logger.info(f"Resumed from step {initial_step}")
        else:
            logger.warning(f"Resume checkpoint not found: {resume_path}, training from scratch")

    total_step = initial_step
    should_keep_training = True
    current_epoch = 0

    while should_keep_training:
        # Resample indices for ratio-based EpochMixDataset
        if hasattr(train_dataset, 'set_epoch'):
            train_dataset.set_epoch(current_epoch)
            if accelerator.is_main_process:
                logger.info(f"Epoch {current_epoch}: resampled {len(train_dataset)} training samples")

        model.train()
        accelerator.unwrap_model(model).freeze_bn()

        for data in tqdm(train_loader, dynamic_ncols=True, disable=not accelerator.is_main_process):
            _, left, right, disp_gt, valid = [x for x in data]

            with accelerator.autocast():
                init_disp, disp_preds = model(left, right, iters=cfg.train_iters, test_mode=False)

            loss, metrics = sequence_loss(
                disp_preds, init_disp, disp_gt, valid,
                loss_gamma=cfg.loss_gamma, max_disp=cfg.max_disp,
            )

            # Shape loss (surface-normal / structure-domain consistency).
            # Normals from early-iteration disparity are noise, so the term is
            # linearly warmed in over `shape_loss_warmup` steps (0 = no warmup).
            shape_loss_weight = float(cfg.get('shape_loss_weight', 0.0))
            if shape_loss_weight > 0:
                warmup = float(cfg.get('shape_loss_warmup', 0))
                ramp = min(1.0, total_step / warmup) if warmup > 0 else 1.0
                cur_shape_w = shape_loss_weight * ramp
                mag = disp_gt.abs()
                shape_valid = (valid >= 0.5) & (mag < cfg.max_disp)
                loss_shape = shape_loss(disp_preds[-1], disp_gt, shape_valid)
                loss = loss + cur_shape_w * loss_shape
                metrics['train/shape_loss'] = loss_shape.detach()
                metrics['train/shape_w'] = torch.as_tensor(cur_shape_w, device=loss.device)

            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            total_step += 1
            loss = accelerator.reduce(loss.detach(), reduction='mean')
            metrics = accelerator.reduce(metrics, reduction='mean')
            accelerator.log({'train/loss': loss, 'train/lr': optimizer.param_groups[0]['lr']}, total_step)
            accelerator.log(metrics, total_step)

            # Visualize
            if total_step % 50 == 0 and accelerator.is_main_process:
                disp_pred_np = gray_2_colormap_np(disp_preds[-1][0].squeeze())
                disp_gt_np = gray_2_colormap_np(disp_gt[0].squeeze())
                accelerator.log({
                    "disp_pred": wandb.Image(disp_pred_np, caption=f"step:{total_step}"),
                    "disp_gt": wandb.Image(disp_gt_np, caption=f"step:{total_step}"),
                }, total_step)

            # Save checkpoint
            if total_step > 0 and total_step % cfg.save_frequency == 0:
                if accelerator.is_main_process:
                    model_state = accelerator.unwrap_model(model).state_dict()
                    # Model-only checkpoint (for inference / restore_ckpt)
                    torch.save(model_state, Path(cfg.save_path) / f'{total_step}.pth')
                    # Full training state (for resume_ckpt)
                    full_state = {
                        'step': total_step,
                        'model': model_state,
                        'optimizer': optimizer.state_dict(),
                        'lr_scheduler': lr_scheduler.state_dict(),
                    }
                    torch.save(full_state, Path(cfg.save_path) / f'{total_step}_full.pth')
                    torch.save(full_state, Path(cfg.save_path) / 'latest.pth')
                    del model_state, full_state
                    logger.info(f"Saved checkpoint at step {total_step}")

            # Validation
            if total_step > 0 and total_step % cfg.val_frequency == 0:
                model.eval()
                elem_num, total_epe, total_out = 0, 0, 0

                for val_data in tqdm(val_loader, dynamic_ncols=True, disable=not accelerator.is_main_process, desc="Val"):
                    _, left_v, right_v, disp_gt_v, valid_v = [x for x in val_data]
                    padder = InputPadder(left_v.shape, divis_by=32)
                    left_v, right_v = padder.pad(left_v, right_v)

                    with torch.no_grad():
                        disp_pred_v = model(left_v, right_v, iters=cfg.valid_iters, test_mode=True)
                    disp_pred_v = padder.unpad(disp_pred_v)

                    assert disp_pred_v.shape == disp_gt_v.shape, (disp_pred_v.shape, disp_gt_v.shape)
                    epe = torch.abs(disp_pred_v - disp_gt_v)
                    out = (epe > 1.0).float()
                    epe = epe.squeeze(1)
                    out = out.squeeze(1)
                    disp_gt_v = disp_gt_v.squeeze(1)
                    valid_v = valid_v.squeeze(1)
                    valid_mask = (valid_v >= 0.5) & (disp_gt_v.abs() < cfg.max_disp)

                    epe, out = accelerator.gather_for_metrics((
                        epe[valid_mask].mean(), out[valid_mask].mean()
                    ))
                    elem_num += epe.shape[0]
                    for i in range(epe.shape[0]):
                        total_epe += epe[i]
                        total_out += out[i]

                accelerator.log({
                    'val/epe': total_epe / elem_num,
                    'val/d1': 100 * total_out / elem_num,
                }, total_step)
                accelerator.print(f"[Step {total_step}] Val EPE: {total_epe / elem_num:.3f}, D1: {100 * total_out / elem_num:.2f}%")

                model.train()
                accelerator.unwrap_model(model).freeze_bn()

            if total_step >= cfg.total_step:
                should_keep_training = False
                break

        current_epoch += 1

    # Save final checkpoint
    if accelerator.is_main_process:
        save_path = Path(cfg.save_path) / 'final.pth'
        model_save = accelerator.unwrap_model(model)
        torch.save(model_save.state_dict(), save_path)
        del model_save
        logger.info(f"Saved final checkpoint to {save_path}")

    accelerator.end_training()


if __name__ == '__main__':
    main()
