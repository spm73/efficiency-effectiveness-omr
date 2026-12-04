import tempfile
from pathlib import Path

import pytest
from omr_metrics.metrics import *
from omr_metrics.tokenizers import TokenizerFactory


@pytest.fixture
def resources_dir() -> Path:
    return Path(__file__).parent / 'resources'


def test_tedn_metric(resources_dir: Path):
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        metric = TEDnMetric(flavor='full')
        score, csv_path = metric.compute_metric(
            resources_dir / 'pred', resources_dir / 'gt', out_dir
        )
        assert csv_path.exists()
        assert csv_path.stat().st_size > 0
        assert 0.0 <= score <= 1.0


def test_ser_metric(resources_dir: Path):
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        tokenizer = TokenizerFactory.new('musicxml')
        metric = SERMetric(tokenizer=tokenizer)
        score, csv_path = metric.compute_metric(
            resources_dir / 'pred', resources_dir / 'gt', out_dir
        )
        assert csv_path.exists()
        assert csv_path.stat().st_size > 0
        assert 0.0 <= score <= 1.0


def test_omr_ned_metric(resources_dir: Path):
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        metric = OMRNEDMetric()
        try:
            score, csv_path = metric.compute_metric(
                resources_dir / 'pred', resources_dir / 'gt', out_dir
            )
            assert csv_path.exists()
            assert csv_path.stat().st_size > 0
            assert 0.0 <= score <= 1.0
        except Exception as e:
            print(
                '\n[WARNING] OMRNEDMetric computation failed. Please ensure music21 is properly installed and configured.'
            )
            print('For installation and setup instructions, please visit:')
            print(
                'https://music21.org/music21docs/usersGuide/usersGuide_01_installing.html'
            )
            print(f'Original error: {e}')
            raise
