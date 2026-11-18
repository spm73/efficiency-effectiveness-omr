from json import dump
from pathlib import Path

from omr_metrics.metrics import *
from omr_metrics.utils import convert_to
from omr_metrics.valid_formats import VALID_FORMATS, VALID_TREE_FORMATS
from omr_metrics.tokenizers import TokenizerFactory

REPORT_METRICS = Path('report_metrics.json')


def _convert_files(
    evaluation_format: str, predicted_dir: Path, ground_truth_dir: Path
) -> tuple[Path, Path]:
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
        for p in directory.iterdir():
            if p.is_file() and p.suffix.lower() not in valid_exts:
                return True
        return False

    if needs_conversion(ground_truth_dir) or needs_conversion(predicted_dir):
        for p in ground_truth_dir.iterdir():
            if p.is_file():
                convert_to(evaluation_format, p, is_ground_truth=True)
        for p in predicted_dir.iterdir():
            if p.is_file():
                convert_to(evaluation_format, p, is_ground_truth=False)

        eval_ground_truth_dir = Path(
            f'/tmp/omr_metrics_converted/{evaluation_format}/ground_truth'
        )
        eval_predicted_dir = Path(
            f'/tmp/omr_metrics_converted/{evaluation_format}/inference'
        )
    else:
        eval_ground_truth_dir = ground_truth_dir
        eval_predicted_dir = predicted_dir

    return eval_predicted_dir, eval_ground_truth_dir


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


def _create_report(
    metrics: list[OMRMetric],
    predicted_dir: Path,
    ground_truth_dir: Path,
    output_dir: Path,
    evaluation_format: str,
) -> dict:
    results = []
    for metric in metrics:
        mean, spreadsheet_path = metric.compute_metric(
            predicted_dir, ground_truth_dir, output_dir
        )
        results.append(
            {
                'metric': metric.name(),
                'mean': mean,
                'spreadsheet_path': str(spreadsheet_path.absolute()),
            }
        )

    return {
        'evaluation_format': evaluation_format,
        'predicted_dir': str(predicted_dir.absolute()),
        'ground_truth_dir': str(ground_truth_dir.absolute()),
        'output_dir': str(output_dir.absolute()),
        'metrics': results,
    }


def _write_report(output_dir: Path, report_data: dict) -> None:
    report_file = output_dir / REPORT_METRICS
    with open(report_file, 'w', encoding='utf-8') as f:
        dump(report_data, f, indent=4)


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

    output_dir.mkdir(parents=True, exist_ok=True)

    eval_predicted_dir, eval_ground_truth_dir = _convert_files(
        evaluation_format, predicted_dir, ground_truth_dir
    )

    metric_instances = _parse_metrics(metrics, evaluation_format)

    if evaluation_format not in VALID_TREE_FORMATS and any(
        isinstance(metric, TEDnMetric) for metric in metric_instances
    ):
        raise RuntimeError(
            f'TEDn metric can only be computed if evaluation format is tree-based. Tree-based supported formats are {VALID_TREE_FORMATS}'
        )

    report_data = _create_report(
        metric_instances,
        eval_predicted_dir,
        eval_ground_truth_dir,
        output_dir,
        evaluation_format,
    )
    _write_report(output_dir, report_data)
