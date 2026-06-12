import argparse
import os
import subprocess
import sys


BASE_TRAIN_ARGS = {
    'batch_size': 2,
    'val_batch_size': 1,
    'patch_size': 256,
    'lr': 2e-4,
    'weight_decay': 1e-4,
    'seed': 3407,
    'gate_floor': 0.15,
    'rollout_steps': 5,
    'inference_steps': 8,
    'val_ratio': 0.1,
    'val_every': 5,
    'max_val_samples': 48,
    'image_ssim': 3.0,
    'image_grad': 2.0,
    'image_int': 0.6,
    'image_corr': 0.0,
    'image_sat': 0.0,
    'rf_flow': 1.5,
    'rf_hf': 5.0,
    'lf_target_weight': 0.1,
    'endpoint_img_weight': 0.05,
    'endpoint_grad': 1.0,
    'endpoint_ssim': 1.0,
    'alpha_tv_weight': 0.001,
    'delta_reg_weight': 0.01,
    'intensity_max_ratio': 0.5,
    'low_mode': 'mamba',
    'hf_endpoint': 'learned',
    'use_rf': True,
}


EXPERIMENTS = {
    'full': {
        'train': True,
        'extra_train': {},
    },
    'lf_cnn': {
        'train': True,
        'extra_train': {'low_mode': 'cnn'},
    },
    'hf_max_rule': {
        'train': True,
        'extra_train': {'hf_endpoint': 'max_rule'},
    },
    'no_rf': {
        'train': True,
        'extra_train': {'use_rf': False},
    },
    'steps_1': {
        'train': False,
        'source': 'full',
        'inference_steps': 1,
    },
    'steps_2': {
        'train': False,
        'source': 'full',
        'inference_steps': 2,
    },
    'steps_4': {
        'train': False,
        'source': 'full',
        'inference_steps': 4,
    },
    'steps_6': {
        'train': False,
        'source': 'full',
        'inference_steps': 6,
    },
    'steps_8': {
        'train': False,
        'source': 'full',
        'inference_steps': 8,
    },
}


DEFAULT_ORDER = [
    'full',
    'lf_cnn',
    'hf_max_rule',
    'no_rf',
    'steps_1',
    'steps_2',
    'steps_4',
    'steps_6',
    'steps_8',
]


def build_parser():
    parser = argparse.ArgumentParser(description='Run compact FR-Mamba ablation experiments')
    parser.add_argument('--stage', choices=['train', 'test', 'eval', 'all'], default='all')
    parser.add_argument('--experiments', default='all', help='逗号分隔实验名，或 all')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--train-ir-dir', default='./datasets/MSRS/ir')
    parser.add_argument('--train-vis-dir', default='./datasets/MSRS/vis')
    parser.add_argument('--test-ir-dir', default='./datasets/Test/ir')
    parser.add_argument('--test-vis-dir', default='./datasets/Test/vis')
    parser.add_argument('--checkpoint-root', default='./checkpoints/ablations')
    parser.add_argument('--result-root', default='./results/ablations')
    parser.add_argument('--summary-csv', default=None)
    parser.add_argument('--dry-run', action='store_true')
    return parser


def selected_experiments(args):
    if args.experiments == 'all':
        return DEFAULT_ORDER
    names = [name.strip() for name in args.experiments.split(',') if name.strip()]
    unknown = [name for name in names if name not in EXPERIMENTS]
    if unknown:
        raise ValueError(f"未知实验名: {unknown}. 可选: {sorted(EXPERIMENTS)}")
    return names


def cli_value(value):
    if isinstance(value, bool):
        return 'true' if value else 'false'
    return str(value)


def add_cli_args(cmd, options):
    for key, value in options.items():
        cmd.extend([f"--{key.replace('_', '-')}", cli_value(value)])
    return cmd


def train_command(args, name):
    exp = EXPERIMENTS[name]
    train_args = dict(BASE_TRAIN_ARGS)
    train_args.update(exp.get('extra_train', {}))
    train_args.update(
        {
            'epochs': args.epochs,
            'ir_dir': args.train_ir_dir,
            'vis_dir': args.train_vis_dir,
            'save_dir': os.path.join(args.checkpoint_root, name),
        }
    )
    return add_cli_args([sys.executable, 'train.py'], train_args)


def test_command(args, name):
    exp = EXPERIMENTS[name]
    source = exp.get('source', name)
    inference_steps = exp.get('inference_steps', BASE_TRAIN_ARGS['inference_steps'])
    return [
        sys.executable,
        'test.py',
        '--checkpoint-dir',
        os.path.join(args.checkpoint_root, source),
        '--test-ir-dir',
        args.test_ir_dir,
        '--test-vis-dir',
        args.test_vis_dir,
        '--output-dir',
        os.path.join(args.result_root, name, 'fused_images'),
        '--output-y-dir',
        os.path.join(args.result_root, name, 'fused_y'),
        '--inference-steps',
        str(inference_steps),
        '--timing-json',
        os.path.join(args.result_root, name, 'timing.json'),
    ]


def eval_command(args, name):
    summary_csv = args.summary_csv or os.path.join(args.result_root, 'summary.csv')
    return [
        sys.executable,
        'evaluate.py',
        '--experiment',
        name,
        '--ir-dir',
        args.test_ir_dir,
        '--vis-dir',
        args.test_vis_dir,
        '--fused-dir',
        os.path.join(args.result_root, name, 'fused_y'),
        '--output-json',
        os.path.join(args.result_root, name, 'metrics.json'),
        '--output-csv',
        os.path.join(args.result_root, name, 'per_image_metrics.csv'),
        '--timing-json',
        os.path.join(args.result_root, name, 'timing.json'),
        '--append-summary',
        summary_csv,
    ]


def run_command(cmd, dry_run):
    printable = ' '.join(cmd)
    if dry_run:
        print(f"[dry-run] {printable}")
        return
    print(f"\n▶ {printable}")
    subprocess.run(cmd, check=True)


def main():
    args = build_parser().parse_args()
    names = selected_experiments(args)
    os.makedirs(args.checkpoint_root, exist_ok=True)
    os.makedirs(args.result_root, exist_ok=True)

    if args.stage in {'train', 'all'}:
        for name in names:
            if EXPERIMENTS[name].get('train', False):
                run_command(train_command(args, name), args.dry_run)

    if args.stage in {'test', 'all'}:
        for name in names:
            run_command(test_command(args, name), args.dry_run)

    if args.stage in {'eval', 'all'}:
        for name in names:
            run_command(eval_command(args, name), args.dry_run)


if __name__ == '__main__':
    main()
