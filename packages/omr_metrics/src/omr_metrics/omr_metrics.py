import csv
from json import dump
from pathlib import Path
from shutil import rmtree
from typing import Any

from omr_metrics.metrics import *
from omr_metrics.tokenizers import TokenizerFactory
from omr_metrics.utils import ConversionException, convert_to, pair_predictions_with_gt
from omr_metrics.valid_formats import VALID_FORMATS, VALID_TREE_FORMATS

REPORT_METRICS = Path('report_metrics.json')
CONVERSION_ERRORS_FILE = Path('conversion_errors.csv')


def _convert_directory(
    report: dict[str, Any], is_ground_truth: bool = False
) -> dict[str, Any]:
    evaluation_format = report['evaluation_format']
    dir_to_convert = Path(
        report['ground_truth_dir'] if is_ground_truth else report['predicted_dir']
    )
    converted_dir_key = (
        'converted_ground_truth_dir'
        if is_ground_truth
        else 'converted_predicted_dir'
    )
    converted_dir = Path(
        f'/tmp/omr_metrics_converted/{evaluation_format}/'
        f'{"ground_truth" if is_ground_truth else "inference"}'
    )
    if converted_dir.exists():
        rmtree(converted_dir)
    converted_dir.mkdir(parents=True, exist_ok=True)

    errors_key = (
        'n_ground_truth_failed_conversions'
        if is_ground_truth
        else 'n_predicted_failed_conversions'
    )
    errors = 0

    errors_file = Path(report['conversion_errors_file'])
    with open(errors_file, 'a', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        for p in dir_to_convert.iterdir():
            if not p.is_file():
                continue

            try:
                convert_to(evaluation_format, p, is_ground_truth=is_ground_truth)
            except ConversionException as e:
                errors += 1
                writer.writerow([str(e.path), str(e.cause or e)])

    report[errors_key] = errors
    report[converted_dir_key] = str(converted_dir.absolute())
    return report


def _convert_directories(report: dict[str, Any]) -> dict[str, Any]:
    evaluation_format = report['evaluation_format']
    if evaluation_format == 'musicxml':
        valid_exts = {'.musicxml', '.xml'}
    # elif evaluation_format == 'abc':
    #     valid_exts = {'.abc'}
    # elif evaluation_format in ('kern', 'humdrum'):
    #     valid_exts = {'.krn', '.kern', '.humdrum'}
    else:
        valid_exts = {VALID_FORMATS[evaluation_format][1]}

    def needs_conversion(directory: Path) -> bool:
        if not directory.exists():
            return False
        return any(
            p.is_file() and p.suffix.lower() not in valid_exts
            for p in directory.iterdir()
        )

    ground_truth_dir = Path(report['ground_truth_dir'])
    predicted_dir = Path(report['predicted_dir'])
    report['converted_ground_truth_dir'] = str(ground_truth_dir.absolute())
    report['converted_predicted_dir'] = str(predicted_dir.absolute())
    report['n_ground_truth_failed_conversions'] = 0
    report['n_predicted_failed_conversions'] = 0

    gt_needs_conversion = needs_conversion(ground_truth_dir)
    pred_need_conversion = needs_conversion(predicted_dir)

    if gt_needs_conversion or pred_need_conversion:
        file_path = Path(report['output_dir']) / CONVERSION_ERRORS_FILE
        report['conversion_errors_file'] = str(file_path.absolute())
        with open(file_path, 'w', encoding='utf-8', newline='') as file:
            csv.writer(file).writerow(['path', 'cause'])

    if gt_needs_conversion:
        report = _convert_directory(report, is_ground_truth=True)

    if pred_need_conversion:
        report = _convert_directory(report, is_ground_truth=False)

    return report


def supported_metrics() -> dict[str, type[OMRMetric]]:
    """Return the metrics supported by the library, keyed by their CLI name."""
    return {
        cls.__name__.removesuffix('Metric').lower(): cls
        for cls in OMRMetric.__subclasses__()
    }


def _parse_metrics(metrics: list[str], evaluation_format: str) -> list[OMRMetric]:
    supported_metrics_map = supported_metrics()

    metric_instances = []
    for m in metrics:
        if m not in supported_metrics_map:
            raise ValueError(
                f"Metric '{m}' is not supported. Supported metrics are {list(supported_metrics_map.keys())}"
            )

        cls = supported_metrics_map[m]
        if cls == SERMetric:
            tokenizer = TokenizerFactory.new(evaluation_format)
            metric_instances.append(cls(tokenizer))
        else:
            metric_instances.append(cls())

    return metric_instances


def _compute_metrics(
    metrics: list[OMRMetric],
    report: dict[str, Any],
) -> dict[str, Any]:
    ground_truth_dir = Path(report['converted_ground_truth_dir'])
    predicted_dir = Path(report['converted_predicted_dir'])
    output_dir = Path(report['output_dir'])

    total_gt = report['total_ground_truth_files']
    n_evaluated = sum(
        1 for _ in pair_predictions_with_gt(predicted_dir, ground_truth_dir)
    )
    n_failed = max(0, total_gt - n_evaluated)

    for metric in metrics:
        mean, spreadsheet_path = metric.compute_metric(
            predicted_dir, ground_truth_dir, output_dir
        )
        mean_global = (
            (mean * n_evaluated + 1.0 * n_failed) / total_gt
            if total_gt > 0
            else 0.0
        )

        report['metrics'].append(
            {
                'metric': metric.name(),
                'mean': mean,
                'mean_global': mean_global,
                'evaluated_files': n_evaluated,
                'spreadsheet_path': str(spreadsheet_path.absolute()),
            }
        )

    return report


def _write_report(report: dict[str, Any]) -> None:
    output_dir = Path(report['output_dir'])
    report_file = output_dir / REPORT_METRICS
    with open(report_file, 'w', encoding='utf-8') as f:
        dump(report, f, indent=4)


def omr_metrics(
    predicted_dir: Path,
    ground_truth_dir: Path,
    output_dir: Path,
    evaluation_format: str,
    metrics: list[str],
) -> None:
    evaluation_format = evaluation_format.lower().strip()
    if evaluation_format not in VALID_FORMATS:
        raise KeyError(
            f"Format '{evaluation_format}' is not supported. Valid formats are {list(VALID_FORMATS.keys())}"
        )

    metric_instances = _parse_metrics(metrics, evaluation_format)
    if evaluation_format not in VALID_TREE_FORMATS and any(
        isinstance(metric, TEDnMetric) for metric in metric_instances
    ):
        raise RuntimeError(
            f'TEDn metric can only be computed if evaluation format is tree-based. Tree-based supported formats are {VALID_TREE_FORMATS}'
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    total_gt = (
        sum(1 for p in ground_truth_dir.iterdir() if p.is_file())
        if ground_truth_dir.is_dir()
        else 0
    )
    total_pred = (
        sum(1 for p in predicted_dir.iterdir() if p.is_file())
        if predicted_dir.is_dir()
        else 0
    )

    report: dict[str, Any] = {
        'evaluation_format': evaluation_format,
        'predicted_dir': str(predicted_dir.absolute()),
        'ground_truth_dir': str(ground_truth_dir.absolute()),
        'output_dir': str(output_dir.absolute()),
        'total_ground_truth_files': total_gt,
        'total_predicted_files': total_pred,
        'note': (
            'All metrics are reported on a [0, 1] ratio scale (not percentages). '
            'mean_global is a macro-average penalizing failed or missing predictions with 1.0.'
        ),
        'metrics': [],
    }

    report = _convert_directories(report)
    report = _compute_metrics(metric_instances, report)
    _write_report(report)
