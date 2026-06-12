import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from datasets.data_loader import FusionDataset
from models.fr_mamba import FRMambaFuse


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {'true', '1', 'yes', 'y', 'on'}:
        return True
    if value in {'false', '0', 'no', 'n', 'off'}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def resolve_weights_path(checkpoint_dir):
    if not os.path.isdir(checkpoint_dir):
        return None
    for filename in ['frmamba_best_metric.pth', 'frmamba_best.pth', 'frmamba_best_loss.pth']:
        path = os.path.join(checkpoint_dir, filename)
        if os.path.exists(path):
            return path

    epoch_candidates = []
    for filename in os.listdir(checkpoint_dir):
        if filename.startswith('frmamba_epoch_') and filename.endswith('.pth'):
            try:
                epoch = int(filename[len('frmamba_epoch_'):-4])
            except ValueError:
                continue
            epoch_candidates.append((epoch, filename))
    if epoch_candidates:
        _, latest = max(epoch_candidates, key=lambda item: item[0])
        return os.path.join(checkpoint_dir, latest)
    return None


def build_parser():
    parser = argparse.ArgumentParser(description='FR-Mamba mainline inference')
    parser.add_argument('--checkpoint-dir', default='./checkpoints')
    parser.add_argument('--weights', default=None, help='显式指定权重路径；为空时自动寻找 best/latest')
    parser.add_argument('--test-ir-dir', default='./datasets/Test/ir')
    parser.add_argument('--test-vis-dir', default='./datasets/Test/vis')
    parser.add_argument('--output-dir', default='./results/fused_images')
    parser.add_argument('--output-y-dir', default='./results/fused_y')
    parser.add_argument('--diagnostic-dir', default=None, help='可选：保存 low_alpha/hf_alpha/gate 诊断热力图')
    parser.add_argument('--diagnostic-limit', type=int, default=10)
    parser.add_argument('--inference-steps', type=int, default=8)
    parser.add_argument('--timing-json', default=None)
    parser.add_argument('--gate-floor', type=float, default=None)
    parser.add_argument('--low-mode', choices=['mamba', 'cnn'], default=None)
    parser.add_argument('--hf-endpoint', choices=['learned', 'max_rule'], default=None)
    parser.add_argument('--use-rf', type=str2bool, default=None)
    return parser


def build_model(args, checkpoint):
    config = checkpoint.get('config', {}) if isinstance(checkpoint, dict) else {}
    gate_floor = args.gate_floor if args.gate_floor is not None else config.get('gate_floor', 0.15)
    low_mode = args.low_mode if args.low_mode is not None else config.get('low_mode', 'mamba')
    hf_endpoint = args.hf_endpoint if args.hf_endpoint is not None else config.get('hf_endpoint', 'learned')
    use_rf = args.use_rf if args.use_rf is not None else config.get('use_rf', True)
    print(
        "🧩 模型结构配置: "
        f"low_mode={low_mode}, hf_endpoint={hf_endpoint}, use_rf={use_rf}, gate_floor={gate_floor}"
    )
    return FRMambaFuse(
        gate_floor=gate_floor,
        low_mode=low_mode,
        hf_endpoint=hf_endpoint,
        use_rf=use_rf,
    )


def normalize_heatmap(tensor):
    array = tensor.squeeze().detach().cpu().numpy().astype(np.float32)
    array = (array - array.min()) / (array.max() - array.min() + 1e-6)
    array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(array, cv2.COLORMAP_JET)


def pad_to_multiple(tensor, multiple=16):
    _, _, height, width = tensor.shape
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, (height, width)

    mode = 'reflect' if height > 1 and width > 1 else 'replicate'
    padded = F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)
    return padded, (height, width)


def save_diagnostics(model, ir_tensor, vis_y_tensor, steps, diagnostic_dir, filename):
    if diagnostic_dir is None:
        return
    os.makedirs(diagnostic_dir, exist_ok=True)
    stem, _ = os.path.splitext(filename)

    ll_ir, hf_ir, ll_vis, hf_vis = model.get_features(ir_tensor, vis_y_tensor)
    _, low_alpha = model.fuse_low_frequency(ll_ir, ll_vis, return_alpha=True)
    _, hf_info = model.get_high_frequency_target(hf_ir, hf_vis, return_info=True)

    cv2.imwrite(os.path.join(diagnostic_dir, f'{stem}_low_alpha.png'), normalize_heatmap(low_alpha))
    cv2.imwrite(
        os.path.join(diagnostic_dir, f'{stem}_hf_alpha.png'),
        normalize_heatmap(hf_info['alpha'].mean(dim=1, keepdim=True)),
    )
    if model.use_rf:
        _, gate_map = model.rollout_hf(hf_ir, hf_vis, steps=steps, return_gate_map=True)
        cv2.imwrite(os.path.join(diagnostic_dir, f'{stem}_gate.png'), normalize_heatmap(gate_map))


def test(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError("当前项目依赖 mamba_ssm，推理需要可用的 CUDA 设备。")
    print(f"🌟 开始推理测试！当前使用设备: {device}")

    weights_path = args.weights or resolve_weights_path(args.checkpoint_dir)
    output_dir = args.output_dir
    output_y_dir = args.output_y_dir
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(output_y_dir, exist_ok=True)
    if args.diagnostic_dir:
        os.makedirs(args.diagnostic_dir, exist_ok=True)

    if not weights_path or not os.path.exists(weights_path):
        print(f"❌ 在 {args.checkpoint_dir} 中找不到可用权重文件，请先运行训练。")
        return

    checkpoint = torch.load(weights_path, map_location=device)
    model = build_model(args, checkpoint).to(device)
    try:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ 成功加载权重: {weights_path}")
    except RuntimeError as exc:
        print(f"❌ 权重与当前主线重构模型不兼容: {weights_path}")
        print("💡 旧版 checkpoint 不能直接复用，需要按当前代码重新训练。")
        print(f"详细报错: {exc}")
        return

    model.eval()
    test_dataset = FusionDataset(ir_dir=args.test_ir_dir, vis_dir=args.test_vis_dir, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    if model.use_rf:
        print(f"正在执行 {args.inference_steps}-Step 融合生成...")
    else:
        print("正在执行 no-RF 直接高频终点融合...")

    timing_items = []
    total_infer_time = 0.0
    with torch.no_grad():
        for ir_tensor, vis_y_tensor, cb, cr, filename in tqdm(test_loader):
            ir_tensor = ir_tensor.to(device)
            vis_y_tensor = vis_y_tensor.to(device)
            if ir_tensor.shape[-2:] != vis_y_tensor.shape[-2:]:
                raise ValueError(
                    f"{filename[0]} 的 IR/VIS 尺寸不一致: "
                    f"{tuple(ir_tensor.shape[-2:])} vs {tuple(vis_y_tensor.shape[-2:])}"
                )
            ir_tensor, original_size = pad_to_multiple(ir_tensor, multiple=16)
            vis_y_tensor, _ = pad_to_multiple(vis_y_tensor, multiple=16)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            start_time = time.perf_counter()
            fused_y_tensor = model.inference(ir_tensor, vis_y_tensor, steps=args.inference_steps)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_time
            total_infer_time += elapsed

            original_h, original_w = original_size
            fused_y_tensor = fused_y_tensor[..., :original_h, :original_w]
            fused_y = fused_y_tensor.squeeze().cpu().numpy() * 255.0
            fused_y = np.clip(fused_y, 0, 255).astype(np.uint8)
            cb = cb.squeeze().cpu().numpy().astype(np.uint8)
            cr = cr.squeeze().cpu().numpy().astype(np.uint8)
            fused_bgr = cv2.cvtColor(cv2.merge([fused_y, cr, cb]), cv2.COLOR_YCrCb2BGR)

            current_name = filename[0]
            timing_items.append({'filename': current_name, 'seconds': elapsed})
            if args.diagnostic_dir and len(timing_items) <= args.diagnostic_limit:
                save_diagnostics(model, ir_tensor, vis_y_tensor, args.inference_steps, args.diagnostic_dir, current_name)
            cv2.imwrite(os.path.join(output_dir, current_name), fused_bgr)
            cv2.imwrite(os.path.join(output_y_dir, current_name), fused_y)

    avg_time = total_infer_time / max(len(timing_items), 1)
    print(f"\n🎉 推理完成，融合图像已保存至: {output_dir}")
    print(f"🧪 原始融合亮度图已保存至: {output_y_dir}")
    print(f"⏱️ 平均纯模型推理耗时: {avg_time * 1000.0:.3f} ms/image")

    if args.timing_json:
        os.makedirs(os.path.dirname(args.timing_json) or '.', exist_ok=True)
        with open(args.timing_json, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    'inference_steps': args.inference_steps,
                    'count': len(timing_items),
                    'total_seconds': total_infer_time,
                    'time_per_image_ms': avg_time * 1000.0,
                    'items': timing_items,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"⏱️ 推理耗时 JSON 已保存至: {args.timing_json}")


if __name__ == '__main__':
    test(build_parser().parse_args())
