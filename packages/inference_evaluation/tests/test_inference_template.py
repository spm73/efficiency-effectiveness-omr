import json
from pathlib import Path

from inference_evaluation.inference_template import REPORT_NAME, InferenceTemplate


class DummyInference(InferenceTemplate):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.calls: list[str] = []

    def preprocess(self, image: Path) -> str:
        self.calls.append('preprocess')
        return image.stem

    def forward(self, model_input: str) -> str:
        self.calls.append('forward')
        return f'raw:{model_input}'

    def sync(self) -> None:
        self.calls.append('sync')

    def postprocess(self, model_output: str) -> str:
        self.calls.append('postprocess')
        return f'pred:{model_output}'


def test_timed_infer_order_and_latencies(tmp_path: Path) -> None:
    images_dir = tmp_path / 'images'
    images_dir.mkdir()
    img = images_dir / 'sample.png'
    img.write_bytes(b'fake')

    runner = DummyInference(
        images_dir=images_dir,
        predictions_dir=tmp_path / 'preds',
        output_dir=tmp_path / 'out',
        output_suffix='.txt',
        warmup=0,
    )

    prediction, t_wall, latencies = runner._timed_infer(img)

    assert prediction == 'pred:raw:sample'
    assert isinstance(t_wall, float)
    assert runner.calls == ['preprocess', 'forward', 'sync', 'postprocess']
    assert set(latencies.keys()) == {
        'global_latency_s',
        'preprocess_s',
        'forward_s',
        'postprocess_s',
    }
    assert latencies['global_latency_s'] == (
        latencies['preprocess_s'] + latencies['forward_s'] + latencies['postprocess_s']
    )
    assert all(v > 0 for v in latencies.values())


def test_inference_report_and_jsonl_breakdown(tmp_path: Path) -> None:
    images_dir = tmp_path / 'images'
    images_dir.mkdir()
    for name in ('a.png', 'b.jpg'):
        (images_dir / name).write_bytes(b'fake')

    preds_dir = tmp_path / 'preds'
    out_dir = tmp_path / 'out'
    runner = DummyInference(
        images_dir=images_dir,
        predictions_dir=preds_dir,
        output_dir=out_dir,
        output_suffix='.txt',
        warmup=1,
    )

    report = runner.inference()

    assert report['n_images'] == 2
    assert report['n_ok'] == 2
    assert report['n_failed'] == 0
    assert report['warmup'] == 1
    assert report['global_latency_s'] is not None
    assert set(report['latency_breakdown_s'].keys()) == {
        'preprocess_s',
        'forward_s',
        'postprocess_s',
    }
    for stats in report['latency_breakdown_s'].values():
        assert stats is not None
        assert 'mean' in stats and 'p95' in stats

    saved_report = json.loads((out_dir / REPORT_NAME).read_text())
    assert saved_report['global_latency_s'] == report['global_latency_s']

    jsonl_rows = [
        json.loads(line)
        for line in (out_dir / 'latencies.jsonl').read_text().splitlines()
    ]
    assert len(jsonl_rows) == 2
    for row in jsonl_rows:
        assert row['ok'] is True
        assert 'global_latency_s' in row
        assert 'preprocess_s' in row
        assert 'forward_s' in row
        assert 'postprocess_s' in row
