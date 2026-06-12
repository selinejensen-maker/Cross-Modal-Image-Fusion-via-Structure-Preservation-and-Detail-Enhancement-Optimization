import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, Optional

import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.fr_mamba import FRMambaFuse


DEFAULT_CONFIG = {
    'gate_floor': 0.15,
    'low_mode': 'mamba',
    'hf_endpoint': 'learned',
    'use_rf': True,
}


ABLATION_CONFIGS = {
    'full': {'low_mode': 'mamba', 'hf_endpoint': 'learned', 'use_rf': True},
    'lf_cnn': {'low_mode': 'cnn', 'hf_endpoint': 'learned', 'use_rf': True},
    'hf_max_rule': {'low_mode': 'mamba', 'hf_endpoint': 'max_rule', 'use_rf': True},
    'no_rf': {'low_mode': 'mamba', 'hf_endpoint': 'learned', 'use_rf': False},
}


def str2bool(value):
    if value is None or isinstance(value, bool):
        return value
    value = value.lower()
    if value in {'true', '1', 'yes', 'y', 'on'}:
        return True
    if value in {'false', '0', 'no', 'n', 'off'}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def build_parser():
    parser = argparse.ArgumentParser(description='Profile FR-Mamba params, FLOPs, size, and inference time')
    parser.add_argument('--checkpoint-dir', default=None, help='可选：自动寻找该目录下的 best/latest checkpoint')
    parser.add_argument('--weights', default=None, help='可选：指定 checkpoint 路径，自动读取其中的模型配置')
    parser.add_argument('--low-mode', choices=['mamba', 'cnn'], default=None)
    parser.add_argument('--hf-endpoint', choices=['learned', 'max_rule'], default=None)
    parser.add_argument('--use-rf', type=str2bool, default=None)
    parser.add_argument('--gate-floor', type=float, default=None)
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--steps', type=int, default=8, help='RF inference steps for FLOPs/time profiling')
    parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--timing-json', default=None, help='可选：读取 test.py 生成的真实数据集耗时')
    parser.add_argument('--timing-root', default=None, help='可选：all-variants 时读取 root/name/timing.json')
    parser.add_argument('--no-benchmark-time', action='store_true')
    parser.add_argument('--all-variants', action='store_true', help='一次性统计 full/lf_cnn/hf_max_rule/no_rf')
    parser.add_argument('--json', default=None, help='可选：保存统计结果为 JSON')
    parser.add_argument('--csv', default=None, help='可选：保存复杂度表为 CSV')
    return parser


def resolve_weights_path(checkpoint_dir):
    if not os.path.isdir(checkpoint_dir):
        return None
    for filename in ['frmamba_best_metric.pth', 'frmamba_best.pth', 'frmamba_best_loss.pth']:
        path = os.path.join(checkpoint_dir, filename)
        if os.path.exists(path):
            return path

    epoch_candidates = []
    for filename in os.listdir(checkpoint_dir):
        if not (filename.startswith('frmamba_epoch_') and filename.endswith('.pth')):
            continue
        try:
            epoch = int(filename[len('frmamba_epoch_'):-4])
        except ValueError:
            continue
        epoch_candidates.append((epoch, filename))
    if epoch_candidates:
        _, latest = max(epoch_candidates, key=lambda item: item[0])
        return os.path.join(checkpoint_dir, latest)
    return None


def load_checkpoint_config(weights_path: Optional[str]) -> Dict:
    if not weights_path or not os.path.exists(weights_path):
        return {}
    checkpoint = torch.load(weights_path, map_location='cpu')
    return checkpoint.get('config', {}) if isinstance(checkpoint, dict) else {}


def effective_config(args, checkpoint_config=None, override=None):
    config = dict(DEFAULT_CONFIG)
    if checkpoint_config:
        for key in DEFAULT_CONFIG:
            if key in checkpoint_config:
                config[key] = checkpoint_config[key]
    if override:
        config.update(override)
    for key in DEFAULT_CONFIG:
        value = getattr(args, key.replace('-', '_'), None)
        if value is not None:
            config[key] = value
    return config


def count_parameters(model):
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return {
        'total_params': int(total),
        'trainable_params': int(trainable),
        'non_trainable_params': int(total - trainable),
    }


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def state_dict_size_bytes(model):
    return sum(tensor_bytes(tensor) for tensor in model.state_dict().values())


def module_breakdown(model):
    rows = []
    for name, module in model.named_children():
        params = sum(param.numel() for param in module.parameters())
        buffers = sum(buffer.numel() for buffer in module.buffers())
        bytes_ = sum(tensor_bytes(tensor) for tensor in module.state_dict().values())
        rows.append(
            {
                'module': name,
                'params': int(params),
                'buffers': int(buffers),
                'state_dict_mb': bytes_ / (1024 ** 2),
            }
        )
    return rows


def select_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def format_device_warning(device):
    if device.type == 'cpu':
        return 'CPU timing may be slow and is not comparable with CUDA timing.'
    return None


def conv2d_flops(module, inputs, output):
    if not torch.is_tensor(output):
        return 0
    batch = output.shape[0]
    out_channels = output.shape[1]
    out_h = output.shape[2]
    out_w = output.shape[3]
    kernel_h, kernel_w = module.kernel_size
    in_channels = module.in_channels // module.groups
    macs = batch * out_channels * out_h * out_w * in_channels * kernel_h * kernel_w
    bias_ops = output.numel() if module.bias is not None else 0
    return int(2 * macs + bias_ops)


def conv1d_flops(module, inputs, output):
    if not torch.is_tensor(output):
        return 0
    batch = output.shape[0]
    out_channels = output.shape[1]
    out_l = output.shape[2]
    kernel = module.kernel_size[0]
    in_channels = module.in_channels // module.groups
    macs = batch * out_channels * out_l * in_channels * kernel
    bias_ops = output.numel() if module.bias is not None else 0
    return int(2 * macs + bias_ops)


def linear_flops(module, inputs, output):
    if not torch.is_tensor(output):
        return 0
    macs = output.numel() * module.in_features
    bias_ops = output.numel() if module.bias is not None else 0
    return int(2 * macs + bias_ops)


def mamba_scan_flops(module, inputs, output):
    if not inputs or not torch.is_tensor(inputs[0]):
        return 0
    x = inputs[0]
    if x.ndim != 3:
        return 0
    batch, seq_len, _ = x.shape
    d_inner = int(getattr(module, 'd_inner', getattr(module, 'd_model', x.shape[-1]) * 2))
    d_state = int(getattr(module, 'd_state', 16))
    # Approximate selective scan arithmetic only; Linear/Conv submodules are counted by hooks.
    return int(6 * batch * seq_len * d_inner * d_state)


def add_flop_hooks(model, counter):
    handles = []

    def add_hook(module, fn, bucket):
        def hook(mod, inputs, output):
            counter[bucket] = counter.get(bucket, 0) + fn(mod, inputs, output)
        handles.append(module.register_forward_hook(hook))

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            add_hook(module, conv2d_flops, 'conv2d')
        elif isinstance(module, nn.Conv1d):
            add_hook(module, conv1d_flops, 'conv1d')
        elif isinstance(module, nn.Linear):
            add_hook(module, linear_flops, 'linear')
        elif module.__class__.__name__ == 'Mamba':
            add_hook(module, mamba_scan_flops, 'mamba_scan')
    return handles


def estimate_wavelet_flops(batch, channels, height, width):
    # Haar DWT for IR and VIS, plus one IWT. Multiply-add is counted as 2 FLOPs.
    out_h = height // 2
    out_w = width // 2
    kernel_ops = 2 * 2
    dwt_one = 2 * batch * channels * 4 * out_h * out_w * kernel_ops
    iwt_one = 2 * batch * channels * 4 * out_h * out_w * kernel_ops
    return int(2 * dwt_one + iwt_one)


def estimate_endpoint_functional_flops(config, batch, height, width):
    hf_h = height // 2
    hf_w = width // 2
    channels = 3
    energy = 2 * batch * channels * hf_h * hf_w * 9
    alpha_mix = batch * channels * hf_h * hf_w * 8
    if config['hf_endpoint'] == 'learned':
        smooth = 2 * batch * channels * hf_h * hf_w * 25
        return int(energy + smooth + alpha_mix)
    compare = batch * channels * hf_h * hf_w
    return int(energy + compare + alpha_mix)


def estimate_inference_flops(model, config, height, width, steps, device):
    model = model.to(device).eval()
    counter = {}
    handles = add_flop_hooks(model, counter)
    ir = torch.randn(1, 1, height, width, device=device)
    vis = torch.randn(1, 1, height, width, device=device)
    with torch.no_grad():
        model.inference(ir, vis, steps=steps)
    for handle in handles:
        handle.remove()
    total = sum(counter.values())
    total += estimate_wavelet_flops(1, 1, height, width)
    total += estimate_endpoint_functional_flops(config, 1, height, width)
    return int(total), {key: int(value) for key, value in counter.items()}


def benchmark_inference_time(model, height, width, steps, device, warmup, repeat):
    if repeat <= 0:
        return None
    model = model.to(device).eval()
    ir = torch.randn(1, 1, height, width, device=device)
    vis = torch.randn(1, 1, height, width, device=device)
    with torch.no_grad():
        for _ in range(max(warmup, 0)):
            model.inference(ir, vis, steps=steps)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeat):
            model.inference(ir, vis, steps=steps)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return elapsed * 1000.0 / repeat


def read_timing_json(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    value = payload.get('time_per_image_ms')
    return float(value) if value is not None else None


def profile_config(
    name,
    config,
    weights_path=None,
    height=256,
    width=256,
    steps=8,
    device=None,
    warmup=5,
    repeat=20,
    timing_json=None,
    benchmark_time=True,
):
    model = FRMambaFuse(
        gate_floor=config['gate_floor'],
        low_mode=config['low_mode'],
        hf_endpoint=config['hf_endpoint'],
        use_rf=config['use_rf'],
    )
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    flops, flop_breakdown = estimate_inference_flops(model, config, height, width, steps, device)
    timing_from_json = read_timing_json(timing_json)
    if timing_from_json is not None:
        time_ms = timing_from_json
        timing_source = 'timing_json'
    elif benchmark_time:
        time_ms = benchmark_inference_time(model, height, width, steps, device, warmup, repeat)
        timing_source = f'synthetic_{device.type}'
    else:
        time_ms = None
        timing_source = None
    stats = count_parameters(model)
    stats.update(
        {
            'name': name,
            'config': config,
            'input_size': [height, width],
            'inference_steps': int(steps),
            'flops': flops,
            'flops_g': flops / 1e9,
            'flop_breakdown': flop_breakdown,
            'time_per_image_ms': time_ms,
            'timing_source': timing_source,
            'state_dict_size_mb': state_dict_size_bytes(model) / (1024 ** 2),
            'checkpoint_file_size_mb': (
                os.path.getsize(weights_path) / (1024 ** 2)
                if weights_path and os.path.exists(weights_path)
                else None
            ),
            'breakdown': module_breakdown(model),
        }
    )
    return stats


def format_params(value):
    return f"{value:,} ({value / 1e6:.3f} M)"


def print_single(stats):
    config = stats['config']
    print("\n================ Model Profile ================")
    print(
        f"config: low_mode={config['low_mode']}, hf_endpoint={config['hf_endpoint']}, "
        f"use_rf={config['use_rf']}, gate_floor={config['gate_floor']}"
    )
    print(f"total params      : {format_params(stats['total_params'])}")
    print(f"trainable params  : {format_params(stats['trainable_params'])}")
    print(f"non-trainable     : {format_params(stats['non_trainable_params'])}")
    print(f"FLOPs             : {stats['flops_g']:.3f} G @ {stats['input_size'][0]}x{stats['input_size'][1]}, steps={stats['inference_steps']}")
    if stats['time_per_image_ms'] is not None:
        print(f"inference time    : {stats['time_per_image_ms']:.3f} ms/image ({stats['timing_source']})")
    print(f"state_dict size   : {stats['state_dict_size_mb']:.3f} MB")
    if stats['checkpoint_file_size_mb'] is not None:
        print(f"checkpoint file   : {stats['checkpoint_file_size_mb']:.3f} MB")
    print("\nmodule breakdown:")
    for row in stats['breakdown']:
        print(
            f"  {row['module']:18s} params={row['params']:,} "
            f"buffers={row['buffers']:,} size={row['state_dict_mb']:.3f} MB"
        )
    print("\nFLOPs hook breakdown:")
    for key, value in stats['flop_breakdown'].items():
        print(f"  {key:18s} {value / 1e9:.3f} G")
    print("================================================")


def print_table(results):
    print("\n================ Model Complexity Profile ================")
    header = (
        f"{'name':12s} {'low':8s} {'endpoint':10s} {'rf':5s} "
        f"{'params(M)':>10s} {'FLOPs(G)':>10s} {'time(ms)':>10s} {'size(MB)':>10s}"
    )
    print(header)
    print("-" * len(header))
    for stats in results:
        config = stats['config']
        time_ms = '' if stats['time_per_image_ms'] is None else f"{stats['time_per_image_ms']:.3f}"
        print(
            f"{stats['name']:12s} {config['low_mode']:8s} {config['hf_endpoint']:10s} "
            f"{str(config['use_rf']):5s} {stats['total_params'] / 1e6:10.3f} "
            f"{stats['flops_g']:10.3f} {time_ms:>10s} {stats['state_dict_size_mb']:10.3f}"
        )
    print("========================================================")


def save_json(path, payload):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def save_csv(path, results):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fieldnames = [
        'name',
        'low_mode',
        'hf_endpoint',
        'use_rf',
        'input_height',
        'input_width',
        'inference_steps',
        'params_m',
        'total_params',
        'flops_g',
        'time_per_image_ms',
        'timing_source',
        'state_dict_size_mb',
        'checkpoint_file_size_mb',
    ]
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for stats in results:
            config = stats['config']
            writer.writerow(
                {
                    'name': stats['name'],
                    'low_mode': config['low_mode'],
                    'hf_endpoint': config['hf_endpoint'],
                    'use_rf': config['use_rf'],
                    'input_height': stats['input_size'][0],
                    'input_width': stats['input_size'][1],
                    'inference_steps': stats['inference_steps'],
                    'params_m': stats['total_params'] / 1e6,
                    'total_params': stats['total_params'],
                    'flops_g': stats['flops_g'],
                    'time_per_image_ms': stats['time_per_image_ms'],
                    'timing_source': stats['timing_source'],
                    'state_dict_size_mb': stats['state_dict_size_mb'],
                    'checkpoint_file_size_mb': stats['checkpoint_file_size_mb'],
                }
            )


def main():
    args = build_parser().parse_args()
    weights_path = args.weights or (resolve_weights_path(args.checkpoint_dir) if args.checkpoint_dir else None)
    checkpoint_config = load_checkpoint_config(weights_path)
    device = select_device(args.device)
    warning = format_device_warning(device)
    if warning:
        print(f"Warning: {warning}")

    if args.all_variants:
        results = []
        for name, override in ABLATION_CONFIGS.items():
            config = effective_config(args, checkpoint_config={}, override={**DEFAULT_CONFIG, **override})
            timing_json = (
                os.path.join(args.timing_root, name, 'timing.json')
                if args.timing_root
                else None
            )
            results.append(
                profile_config(
                    name,
                    config,
                    height=args.height,
                    width=args.width,
                    steps=args.steps,
                    device=device,
                    warmup=args.warmup,
                    repeat=args.repeat,
                    timing_json=timing_json,
                    benchmark_time=not args.no_benchmark_time,
                )
            )
        print_table(results)
        payload = {'variants': results}
        csv_rows = results
    else:
        config = effective_config(args, checkpoint_config=checkpoint_config)
        stats = profile_config(
            'model',
            config,
            weights_path=weights_path,
            height=args.height,
            width=args.width,
            steps=args.steps,
            device=device,
            warmup=args.warmup,
            repeat=args.repeat,
            timing_json=args.timing_json,
            benchmark_time=not args.no_benchmark_time,
        )
        print_single(stats)
        payload = stats
        csv_rows = [stats]

    if args.json:
        save_json(args.json, payload)
        print(f"JSON saved to: {args.json}")
    if args.csv:
        save_csv(args.csv, csv_rows)
        print(f"CSV saved to: {args.csv}")


if __name__ == '__main__':
    main()
