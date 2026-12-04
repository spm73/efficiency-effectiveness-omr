import argparse
from pathlib import Path

from omr_metrics.omr_metrics import omr_metrics, parse_metrics, supported_metrics
from omr_metrics.valid_formats import VALID_FORMATS


def _metrics_list(value: str) -> list[str]:
    supported = supported_metrics()
    metrics = [m.strip() for m in value.split(',') if m.strip()]

    if not metrics:
        raise argparse.ArgumentTypeError('At least one metric must be provided.')

    unsupported = [m for m in metrics if m not in supported]
    if unsupported:
        raise argparse.ArgumentTypeError(
            f'Unsupported metric(s): {", ".join(unsupported)}. '
            f'Supported metrics are: {", ".join(supported)}'
        )

    return metrics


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
        type=_metrics_list,
        required=True,
        metavar='METRIC[,METRIC...]',
        help=(
            'Comma-separated list of metrics that the program should compute '
            f'(supported: {", ".join(supported_metrics())}).'
        ),
    )
    parser.add_argument(
        '--evaluation-format',
        type=lambda value: value.strip().lower(),
        choices=sorted(VALID_FORMATS),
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

    metric_instances = parse_metrics(args.metrics, args.evaluation_format)
    omr_metrics(
        predicted_dir=args.predicted_dir,
        ground_truth_dir=args.ground_truth_dir,
        output_dir=args.output_dir,
        evaluation_format=args.evaluation_format,
        metrics=metric_instances,
    )


if __name__ == '__main__':
    main()
