import argparse
from pathlib import Path

from omr_metrics.omr_metrics import omr_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description='Run OMR metrics evaluation CLI.')
    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
        help='Directory where program results will be saved.',
    )
    parser.add_argument(
        '--metrics',
        type=str,
        required=True,
        help='Comma-separated list of metrics that the program should compute (e.g., m1,m2).',
    )
    parser.add_argument(
        '--evaluation-format',
        type=str,
        required=True,
        help='Format in which the evaluation is performed.',
    )
    parser.add_argument(
        '--predicted-dir',
        type=Path,
        required=True,
        help='Directory where model predictions are stored.',
    )
    parser.add_argument(
        '--ground-truth-dir',
        type=Path,
        required=True,
        help='Directory where ground truth is stored.',
    )

    args = parser.parse_args()

    metrics_list = [m.strip() for m in args.metrics.split(',') if m.strip()]

    omr_metrics(
        predicted_dir=args.predicted_dir,
        ground_truth_dir=args.ground_truth_dir,
        output_dir=args.output_dir,
        evaluation_format=args.evaluation_format,
        metrics=metrics_list,
    )


if __name__ == '__main__':
    main()
