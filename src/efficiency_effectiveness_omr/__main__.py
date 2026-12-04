import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from omr_metrics import omr_metrics, parse_metrics, supported_metrics, VALID_FORMATS
from report_aggregator import report_aggregator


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


def _parse_metadata(entries: list[str] | None) -> dict[str, Any] | None:
    if not entries:
        return None
    metadata: dict[str, Any] = {}
    for entry in entries:
        stripped = entry.strip()
        if stripped.startswith('{'):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid JSON metadata: {exc}') from exc
            if not isinstance(parsed, dict):
                raise ValueError('JSON metadata must be an object.')
            metadata.update(parsed)
        else:
            key, sep, value = entry.partition('=')
            key = key.strip()
            if not sep or not key:
                raise ValueError(
                    f'Invalid metadata entry {entry!r}; expected KEY=VALUE or JSON object.'
                )
            metadata[key] = value.strip()
    return metadata


def _run_script(script_path: Path, parser: argparse.ArgumentParser) -> None:
    if not script_path.is_file():
        parser.error(f'Script not found: {script_path}')
    result = subprocess.run([sys.executable, str(script_path)])
    if result.returncode != 0:
        sys.exit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run the full OMR efficiency and effectiveness evaluation pipeline.'
    )
    parser.add_argument(
        '--model-info-script',
        type=Path,
        required=True,
        help='Path to the Python script that generates the model efficiency report.',
    )
    parser.add_argument(
        '--inference-evaluation-script',
        type=Path,
        required=True,
        help='Path to the Python script that generates the model inference and resource evaluation.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
        help='Directory where stage reports, metrics, report.json, and report_viewer.html will be saved.',
    )
    parser.add_argument(
        '--metrics',
        type=_metrics_list,
        required=True,
        metavar='METRIC[,METRIC...]',
        help=(
            'Comma-separated list of metrics to compute '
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
    parser.add_argument(
        '--metadata',
        action='append',
        metavar='KEY=VALUE',
        default=None,
        help='Optional run metadata as KEY=VALUE (repeatable) or a JSON object string.',
    )

    args = parser.parse_args()

    try:
        metadata = _parse_metadata(args.metadata)
    except ValueError as exc:
        parser.error(str(exc))

    # 1. model_info
    _run_script(args.model_info_script, parser)

    # 2. inference_evaluation
    _run_script(args.inference_evaluation_script, parser)

    # 3. omr_metrics
    metric_instances = parse_metrics(args.metrics, args.evaluation_format)
    omr_metrics(
        predicted_dir=args.predicted_dir,
        ground_truth_dir=args.ground_truth_dir,
        output_dir=args.output_dir,
        evaluation_format=args.evaluation_format,
        metrics=metric_instances,
    )

    # 4. report_aggregator
    report_aggregator(output_dir=args.output_dir, metadata=metadata)


if __name__ == '__main__':
    main()
