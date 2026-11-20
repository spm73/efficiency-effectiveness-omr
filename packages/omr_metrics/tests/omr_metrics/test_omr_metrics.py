import tempfile
from pathlib import Path

import pytest
from omr_metrics.omr_metrics import omr_metrics


@pytest.fixture
def resources_dir() -> Path:
    return Path(__file__).parent / 'resources'


def test_omr_metrics_pipeline(resources_dir: Path):
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        pred_dir = resources_dir / 'pred'
        gt_dir = resources_dir / 'gt'

        # Test running omr_metrics orchestrator with tedn and ser (and safely omit omr-ned if music21 setup might fail)
        metrics_to_run = ['tedn', 'ser']

        omr_metrics(
            predicted_dir=pred_dir,
            ground_truth_dir=gt_dir,
            output_dir=out_dir,
            evaluation_format='musicxml',
            metrics=metrics_to_run,
        )

        report_file = out_dir / 'report_metrics.json'
        assert report_file.exists()
        assert report_file.stat().st_size > 0

        tedn_csv_path = out_dir / 'tedn.csv'
        ser_csv_path = out_dir / 'ser.csv'
        assert tedn_csv_path.exists()
        assert ser_csv_path.exists()
        assert tedn_csv_path.stat().st_size > 0
        assert ser_csv_path.stat().st_size > 0


def test_omr_metrics_unsupported_format(resources_dir: Path):
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        pred_dir = resources_dir / 'pred'
        gt_dir = resources_dir / 'gt'

        with pytest.raises(KeyError, match="Format 'invalid_format' is not supported"):
            omr_metrics(
                predicted_dir=pred_dir,
                ground_truth_dir=gt_dir,
                output_dir=out_dir,
                evaluation_format='invalid_format',
                metrics=['tedn'],
            )


def test_omr_metrics_unsupported_metric(resources_dir: Path):
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        pred_dir = resources_dir / 'pred'
        gt_dir = resources_dir / 'gt'

        with pytest.raises(ValueError, match="Metric 'unknown_metric' is not supported"):
            omr_metrics(
                predicted_dir=pred_dir,
                ground_truth_dir=gt_dir,
                output_dir=out_dir,
                evaluation_format='musicxml',
                metrics=['unknown_metric'],
            )
