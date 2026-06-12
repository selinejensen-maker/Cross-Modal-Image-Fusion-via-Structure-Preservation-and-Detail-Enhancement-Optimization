from test import build_parser, test


def main():
    parser = build_parser()
    parser.set_defaults(
        checkpoint_dir='./experiments/M3FD/checkpoints',
        test_ir_dir='./datasets/M3FD_split_copy/test/Ir',
        test_vis_dir='./datasets/M3FD_split_copy/test/Vis',
        output_dir='./experiments/M3FD/results/fused_images',
        output_y_dir='./experiments/M3FD/results/fused_y',
        diagnostic_dir='./experiments/M3FD/results/diagnostics',
        diagnostic_limit=10,
        inference_steps=8,
        timing_json='./experiments/M3FD/results/timing.json',
    )
    args = parser.parse_args()
    test(args)


if __name__ == '__main__':
    main()
