import argparse
import json
import os
import random
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.data_loader import FusionDataset
from models.fr_mamba import FRMambaFuse
from utils.loss_funcs import (
    AlphaTotalVariationLoss,
    DeltaRegularizationLoss,
    EndpointImageLoss,
    ImageReconstructionLoss,
    TotalLoss,
)
from utils.metrics import average_metrics, compute_pair_metrics, validation_score


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {'true', '1', 'yes', 'y', 'on'}:
        return True
    if value in {'false', '0', 'no', 'n', 'off'}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def build_parser():
    parser = argparse.ArgumentParser(description='FR-Mamba mainline training')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--val-batch-size', type=int, default=1)
    parser.add_argument('--patch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--save-dir', default='./checkpoints')
    parser.add_argument('--ir-dir', default='./datasets/MSRS/ir')
    parser.add_argument('--vis-dir', default='./datasets/MSRS/vis')
    parser.add_argument('--val-ir-dir', default=None, help='可选：显式验证集红外图像目录')
    parser.add_argument('--val-vis-dir', default=None, help='可选：显式验证集可见光图像目录')
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--gate-floor', type=float, default=0.15)
    parser.add_argument('--low-mode', choices=['mamba', 'cnn'], default='mamba')
    parser.add_argument('--hf-endpoint', choices=['learned', 'max_rule'], default='learned')
    parser.add_argument('--use-rf', type=str2bool, default=True)

    parser.add_argument('--rollout-steps', type=int, default=5)
    parser.add_argument('--inference-steps', type=int, default=8)
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--val-every', type=int, default=5)
    parser.add_argument('--max-val-samples', type=int, default=48)

    parser.add_argument('--image-ssim', type=float, default=3.0)
    parser.add_argument('--image-grad', type=float, default=2.0)
    parser.add_argument('--image-int', type=float, default=0.6)
    parser.add_argument('--image-corr', type=float, default=0.0)
    parser.add_argument('--image-sat', type=float, default=0.0)
    parser.add_argument('--rf-flow', type=float, default=1.5)
    parser.add_argument('--rf-hf', type=float, default=5.0)
    parser.add_argument('--lf-target-weight', type=float, default=0.1)
    parser.add_argument('--endpoint-img-weight', type=float, default=0.05)
    parser.add_argument('--endpoint-grad', type=float, default=1.0)
    parser.add_argument('--endpoint-ssim', type=float, default=1.0)
    parser.add_argument('--alpha-tv-weight', type=float, default=0.001)
    parser.add_argument('--delta-reg-weight', type=float, default=0.01)
    parser.add_argument('--intensity-max-ratio', type=float, default=0.5)
    return parser


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_split(sample_names, val_ratio, seed):
    names = list(sample_names)
    rng = random.Random(seed)
    rng.shuffle(names)
    if len(names) < 2 or val_ratio <= 0:
        return sorted(names), []
    val_count = max(1, int(len(names) * val_ratio))
    val_count = min(val_count, len(names) - 1)
    return sorted(names[val_count:]), sorted(names[:val_count])


def tensor_to_uint8_image(tensor):
    image = tensor.squeeze().detach().cpu().numpy()
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def tensor_stats(tensor):
    tensor = tensor.detach()
    return {
        'mean': tensor.mean().item(),
        'std': tensor.std(unbiased=False).item(),
        'min': tensor.min().item(),
        'max': tensor.max().item(),
    }


def pad_to_multiple(tensor, multiple=16):
    _, _, height, width = tensor.shape
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, (height, width)

    mode = 'reflect' if height > 1 and width > 1 else 'replicate'
    padded = F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)
    return padded, (height, width)


def checkpoint_payload(epoch, avg_loss, model, optimizer, args, val_metrics=None):
    return {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_loss,
        'val_metrics': val_metrics,
        'config': vars(args),
    }


def save_history(path, payload):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(payload, ensure_ascii=False) + '\n')


def build_model(args):
    return FRMambaFuse(
        gate_floor=args.gate_floor,
        low_mode=args.low_mode,
        hf_endpoint=args.hf_endpoint,
        use_rf=args.use_rf,
    )


def validate(model, val_loader, inference_steps, max_val_samples):
    model.eval()
    metric_items = []
    with torch.no_grad():
        for index, (ir_imgs, vis_imgs) in enumerate(val_loader):
            if max_val_samples > 0 and index >= max_val_samples:
                break
            device = next(model.parameters()).device
            ir_imgs = ir_imgs.to(device)
            vis_imgs = vis_imgs.to(device)
            padded_ir, original_size = pad_to_multiple(ir_imgs, multiple=16)
            padded_vis, _ = pad_to_multiple(vis_imgs, multiple=16)
            fused_imgs = model.inference(padded_ir, padded_vis, steps=inference_steps)
            original_h, original_w = original_size
            fused_imgs = fused_imgs[..., :original_h, :original_w]
            for fused_img, ir_img, vis_img in zip(fused_imgs, ir_imgs, vis_imgs):
                metric_items.append(
                    compute_pair_metrics(
                        tensor_to_uint8_image(fused_img),
                        tensor_to_uint8_image(ir_img),
                        tensor_to_uint8_image(vis_img),
                    )
                )
    mean_metrics = average_metrics(metric_items)
    if not mean_metrics:
        return None
    mean_metrics['score'] = validation_score(mean_metrics)
    return mean_metrics


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError("当前项目依赖 mamba_ssm，训练需要可用的 CUDA 设备。")

    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    print("🚀 启动 FR-Mamba 主线重构版训练")
    print(
        f"   epochs={args.epochs}, batch={args.batch_size}, patch={args.patch_size}, "
        f"rollout={args.rollout_steps}, inference={args.inference_steps}, gate_floor={args.gate_floor}"
    )
    print(
        f"   ablation={args.low_mode}/{args.hf_endpoint}/"
        f"{'rf' if args.use_rf else 'no_rf'}"
    )

    if (args.val_ir_dir is None) != (args.val_vis_dir is None):
        raise ValueError("--val-ir-dir 和 --val-vis-dir 需要同时提供，或同时不提供。")

    full_dataset = FusionDataset(args.ir_dir, args.vis_dir, patch_size=args.patch_size, is_train=True)
    use_external_val = args.val_ir_dir is not None and args.val_vis_dir is not None
    if use_external_val:
        train_names = sorted(full_dataset.sample_names)
        val_names = []
    else:
        train_names, val_names = create_split(full_dataset.sample_names, args.val_ratio, args.seed)

    train_dataset = FusionDataset(
        args.ir_dir,
        args.vis_dir,
        patch_size=args.patch_size,
        is_train=True,
        sample_names=train_names,
        return_color=False,
    )
    val_dataset = None
    external_val_names = []
    if use_external_val:
        val_dataset = FusionDataset(
            args.val_ir_dir,
            args.val_vis_dir,
            patch_size=args.patch_size,
            is_train=False,
            return_color=False,
        )
        external_val_names = sorted(val_dataset.sample_names)
    elif val_names:
        val_dataset = FusionDataset(
            args.ir_dir,
            args.vis_dir,
            patch_size=args.patch_size,
            is_train=False,
            sample_names=val_names,
            return_color=False,
        )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(val_dataset, batch_size=args.val_batch_size, shuffle=False)

    with open(os.path.join(args.save_dir, 'data_split.json'), 'w', encoding='utf-8') as f:
        json.dump(
            {
                'train': train_names,
                'val': external_val_names if use_external_val else val_names,
                'train_ir_dir': args.ir_dir,
                'train_vis_dir': args.vis_dir,
                'val_ir_dir': args.val_ir_dir if use_external_val else args.ir_dir,
                'val_vis_dir': args.val_vis_dir if use_external_val else args.vis_dir,
                'external_val': use_external_val,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    model = build_model(args).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    image_criterion = ImageReconstructionLoss(
        lambda_int=args.image_int,
        lambda_grad=args.image_grad,
        lambda_ssim=args.image_ssim,
        lambda_corr=args.image_corr,
        lambda_sat=args.image_sat,
        intensity_max_ratio=args.intensity_max_ratio,
    ).to(device)
    rf_criterion = TotalLoss(lambda_flow=args.rf_flow, lambda_hf=args.rf_hf).to(device)
    endpoint_criterion = EndpointImageLoss(
        lambda_grad=args.endpoint_grad,
        lambda_ssim=args.endpoint_ssim,
    ).to(device)
    alpha_tv_criterion = AlphaTotalVariationLoss().to(device)
    delta_reg_criterion = DeltaRegularizationLoss().to(device)

    history_path = os.path.join(args.save_dir, 'train_history.jsonl')
    with open(history_path, 'w', encoding='utf-8'):
        pass

    best_loss = float('inf')
    best_score = float('-inf')

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        last = {}
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{args.epochs}]")

        for ir_imgs, vis_imgs in pbar:
            ir_imgs = ir_imgs.to(device)
            vis_imgs = vis_imgs.to(device)
            optimizer.zero_grad()

            outputs = model.forward_train(ir_imgs, vis_imgs)
            ll_fused = outputs['ll_fused']
            hf_ir = outputs['hf_ir']
            hf_vis = outputs['hf_vis']
            hf_target = outputs['hf_target']

            z_0 = hf_vis
            z_1 = hf_target.detach()
            if model.use_rf:
                batch_size = z_1.shape[0]
                t_rand = torch.rand(batch_size, device=device)
                t_view = t_rand.view(batch_size, 1, 1, 1)
                z_t_rand = t_view * z_1 + (1.0 - t_view) * z_0
                delta_rand, gate_logits_rand = model.rf_unet(z_t_rand, t_rand, hf_ir, hf_vis)
                velocity_rand, _ = model.apply_rf_gate(delta_rand, gate_logits_rand)
                pred_hf, gate_stats = model.rollout_hf(
                    hf_ir,
                    hf_vis,
                    steps=args.rollout_steps,
                    return_stats=True,
                )
            else:
                velocity_rand = torch.zeros_like(hf_target)
                pred_hf = hf_target
                gate_stats = {'gate_mean': 0.0, 'gate_std': 0.0, 'gate_min': 0.0, 'gate_max': 0.0}
            fused_img = model.wavelet.forward_iwt(ll_fused, pred_hf)

            loss_img, image_parts, image_weighted = image_criterion(fused_img, ir_imgs, vis_imgs)
            ll_target = model.get_low_frequency_target(ir_imgs, vis_imgs, max_ratio=args.intensity_max_ratio).detach()
            loss_lf = F.l1_loss(ll_fused, ll_target)
            if model.use_rf:
                loss_rf, rf_parts, rf_weighted = rf_criterion(
                    pred_velocity=velocity_rand,
                    z_0=z_0,
                    z_1=z_1,
                    pred_hf=pred_hf,
                    hf_target=z_1,
                )
            else:
                zero = torch.zeros((), device=device)
                loss_rf = zero
                rf_parts = {'flow': zero, 'hf': zero}
                rf_weighted = {'flow': zero, 'hf': zero}

            endpoint_img = model.wavelet.forward_iwt(ll_fused.detach(), hf_target)
            loss_endpoint, endpoint_parts, endpoint_weighted = endpoint_criterion(endpoint_img, ir_imgs, vis_imgs)
            loss_alpha_tv = alpha_tv_criterion(outputs['hf_alpha'])
            loss_delta_reg = delta_reg_criterion(outputs['hf_delta_logits'])

            loss = (
                loss_img
                + loss_rf
                + args.lf_target_weight * loss_lf
                + args.endpoint_img_weight * loss_endpoint
                + args.alpha_tv_weight * loss_alpha_tv
                + args.delta_reg_weight * loss_delta_reg
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

            last = {
                'loss': loss.detach(),
                'image_parts': image_parts,
                'image_weighted': image_weighted,
                'rf_parts': rf_parts,
                'rf_weighted': rf_weighted,
                'endpoint_parts': endpoint_parts,
                'endpoint_weighted': endpoint_weighted,
                'lf': loss_lf.detach(),
                'endpoint': loss_endpoint.detach(),
                'alpha_tv': loss_alpha_tv.detach(),
                'delta_reg': loss_delta_reg.detach(),
                'alpha_stats': tensor_stats(outputs['hf_alpha']),
                'low_alpha_stats': tensor_stats(outputs['low_alpha']),
                'alpha_prior_stats': tensor_stats(outputs['hf_alpha_prior']),
                'gate': gate_stats,
            }

            pbar.set_postfix(
                {
                    'L': f"{loss.item():.3f}",
                    'Img': f"{loss_img.item():.3f}",
                    'Flow': f"{rf_parts['flow'].item():.3f}",
                    'HF': f"{rf_parts['hf'].item():.3f}",
                    'LF': f"{loss_lf.item():.3f}",
                    'A': f"{last['alpha_stats']['mean']:.3f}",
                    'Gate': f"{gate_stats['gate_mean']:.3f}",
                }
            )

        scheduler.step()
        avg_loss = epoch_loss / max(len(train_loader), 1)
        print(f"👉 Epoch [{epoch + 1}/{args.epochs}] 平均 Loss: {avg_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
        print(
            "   alpha | "
            f"hf_mean={last['alpha_stats']['mean']:.4f}, hf_std={last['alpha_stats']['std']:.4f}, "
            f"hf_min={last['alpha_stats']['min']:.4f}, hf_max={last['alpha_stats']['max']:.4f}, "
            f"prior_mean={last['alpha_prior_stats']['mean']:.4f}, low_mean={last['low_alpha_stats']['mean']:.4f}"
        )
        print(
            "   raw losses | "
            f"IMG[int={last['image_parts']['int'].item():.4f}, grad={last['image_parts']['grad'].item():.4f}, "
            f"ssim={last['image_parts']['ssim'].item():.4f}, corr={last['image_parts']['corr'].item():.4f}, "
            f"sat={last['image_parts']['sat'].item():.4f}] "
            f"RF[flow={last['rf_parts']['flow'].item():.4f}, hf={last['rf_parts']['hf'].item():.4f}] "
            f"LF={last['lf'].item():.4f}, endpoint={last['endpoint'].item():.4f}, "
            f"alpha_tv={last['alpha_tv'].item():.6f}, delta_reg={last['delta_reg'].item():.4f}"
        )
        print(
            "   weighted | "
            f"IMG={sum(last['image_weighted'].values()).item():.4f}, "
            f"RF={sum(last['rf_weighted'].values()).item():.4f}, "
            f"LF={(args.lf_target_weight * last['lf']).item():.4f}, "
            f"endpoint={(args.endpoint_img_weight * last['endpoint']).item():.4f}, "
            f"alpha_tv={(args.alpha_tv_weight * last['alpha_tv']).item():.6f}, "
            f"delta_reg={(args.delta_reg_weight * last['delta_reg']).item():.4f}, "
            f"gate_mean={last['gate']['gate_mean']:.4f}"
        )

        val_metrics = None
        should_validate = val_loader is not None and ((epoch + 1) % args.val_every == 0 or epoch == args.epochs - 1)
        if should_validate:
            val_metrics = validate(model, val_loader, args.inference_steps, args.max_val_samples)
            if val_metrics is not None:
                print(
                    "   val metrics | "
                    f"score={val_metrics['score']:.4f}, SSIM={val_metrics['SSIM']:.4f}, "
                    f"VIF={val_metrics['VIF']:.4f}, Qabf_Edge={val_metrics['Qabf_Edge']:.4f}, "
                    f"SCD={val_metrics['SCD']:.4f}, EN={val_metrics['EN']:.4f}, "
                    f"SF={val_metrics['SF']:.4f}, SD={val_metrics['SD']:.4f}"
                )

        payload = checkpoint_payload(epoch, avg_loss, model, optimizer, args, val_metrics=val_metrics)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(payload, os.path.join(args.save_dir, 'frmamba_best_loss.pth'))
            print("💾 最佳训练损失模型已保存")
        if val_metrics is not None and val_metrics['score'] > best_score:
            best_score = val_metrics['score']
            torch.save(payload, os.path.join(args.save_dir, 'frmamba_best_metric.pth'))
            torch.save(payload, os.path.join(args.save_dir, 'frmamba_best.pth'))
            print("🏆 最佳验证指标模型已保存")
        if (epoch + 1) % 5 == 0:
            save_path = os.path.join(args.save_dir, f"frmamba_epoch_{epoch + 1}.pth")
            torch.save(payload, save_path)
            print(f"💾 周期模型已保存至: {save_path}")

        save_history(
            history_path,
            {
                'epoch': epoch + 1,
                'loss': avg_loss,
                'lr': scheduler.get_last_lr()[0],
                'alpha': last['alpha_stats'],
                'alpha_prior': last['alpha_prior_stats'],
                'low_alpha': last['low_alpha_stats'],
                'gate': last['gate'],
                'image': {key: float(value.item()) for key, value in last['image_parts'].items()},
                'rf': {key: float(value.item()) for key, value in last['rf_parts'].items()},
                'lf': float(last['lf'].item()),
                'endpoint': {
                    'loss': float(last['endpoint'].item()),
                    'parts': {key: float(value.item()) for key, value in last['endpoint_parts'].items()},
                },
                'alpha_tv': float(last['alpha_tv'].item()),
                'delta_reg': float(last['delta_reg'].item()),
                'val_metrics': val_metrics,
                'config': vars(args),
            },
        )


if __name__ == '__main__':
    train(build_parser().parse_args())
