import json
import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .resource_monitor import ResourceMonitor

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg'}

CUMULATIVE_KEYS = {'cpu_usage_usec', 'cpu_n_throtteled', 'cpu_throttled_usec'}
CONSTANT_KEYS = {'memory_limit_bytes'}

REPORT_NAME = Path('inference_report.json')


class InferenceTemplate(ABC):
    def __init__(
        self,
        images_dir: Path,
        predictions_dir: Path,
        output_dir: Path,
        output_suffix: str,
        warmup: int = 3,
        monitor_kwargs: dict | None = None,
    ) -> None:
        self.images_dir = images_dir
        self.output_dir = output_dir
        self.predictions_dir = predictions_dir
        self.output_suffix = (
            output_suffix if output_suffix.startswith('.') else '.' + output_suffix
        )
        self.warmup = warmup
        self.monitor_kwargs = monitor_kwargs or {}

    @abstractmethod
    def infer_image(self, image) -> str:
        """
        Run inference on a single image.
 
        The method performs the following steps:
            1. Preprocessing of the image.
            2. Model inference.
            3. Postprocessing of the results.
 
        Args:
            image: The path to the image file to process.
 
        Returns:
            The model's prediction as a string, ready to be stored for future tasks.
        """
        pass

    @abstractmethod
    def sync(self) -> None:
        """
        Hook called right after infer_image and before the clock stops.
        Override it when the model runs asynchronously on a device, e.g.:

            def sync(self):
                torch.cuda.synchronize()
        """
        pass

    def _list_images(self) -> list[Path]:
        return sorted(
            p
            for p in self.images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    def _timed_infer(self, image: Path) -> tuple[str, float, float]:
        t_wall = time.time()
        t0 = time.perf_counter()
        prediction = self.infer_image(image)
        self.sync()
        latency = time.perf_counter() - t0
        return prediction, t_wall, latency

    @staticmethod
    def _latency_stats(latencies: list[float]) -> dict | None:
        if not latencies:
            return None
        a = np.asarray(latencies, dtype=float)
        return {
            'mean': float(a.mean()),
            'std': float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            'min': float(a.min()),
            'p50': float(np.percentile(a, 50)),
            'p90': float(np.percentile(a, 90)),
            'p95': float(np.percentile(a, 95)),
            'p99': float(np.percentile(a, 99)),
            'max': float(a.max()),
        }

    @staticmethod
    def _resource_stats(rows: list[dict]) -> dict:
        summary = {}
        keys = sorted({k for row in rows for k in row})

        for key in keys:
            if (
                key == 'timestamp'
                or key in CONSTANT_KEYS
                or key.endswith('vram_total_bytes')
            ):
                continue

            values = [row[key] for row in rows if row.get(key) is not None]
            if not values:
                continue

            if key in CUMULATIVE_KEYS:
                summary[f'{key}_delta'] = values[-1] - values[0]
                continue

            a = np.asarray(values, dtype=float)
            summary[key] = {
                'mean': float(a.mean()),
                'std': float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                'min': float(a.min()),
                'p50': float(np.percentile(a, 50)),
                'p95': float(np.percentile(a, 95)),
                'max': float(a.max()),
            }
        return summary

    @staticmethod
    def _write_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open('w') as f:
            for row in rows:
                f.write(json.dumps(row) + '\n')

    def inference(self) -> dict:
        """
        Runs the model over every image in images_dir, one at a time (batch size 1),
        measuring per-image latency and container/GPU resources.

        Predictions are written to output_dir; the report, the per-image latencies and
        the raw resource samples go to output_dir/. Returns the report.
        """
        images = self._list_images()
        if not images:
            raise ValueError(f'No images found in {self.images_dir}')

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_dir.mkdir(parents=True, exist_ok=True)

        for image in images[: self.warmup]:
            self._timed_infer(image)

        records = []
        monitor = ResourceMonitor(**self.monitor_kwargs)
        monitor.start()
        t_start = time.perf_counter()

        try:
            for idx, image in enumerate(images):
                record = {'idx': idx, 'image': image.name}
                try:
                    prediction, t_wall, latency = self._timed_infer(image)
                except Exception as error:
                    record.update(ok=False, error=repr(error))
                    records.append(record)
                    continue

                record.update(ok=True, t_wall=t_wall, latency_s=latency)
                records.append(record)

                try:
                    (self.predictions_dir / f'{image.stem}{self.output_suffix}').write_text(
                        prediction,
                        encoding='utf-8'
                    )
                except OSError as error:
                    record.update(ok=False, error=f'write failed: {error!r}')
        finally:
            wall_total = time.perf_counter() - t_start
            monitor.stop()

        latencies = [r['latency_s'] for r in records if r['ok']]
        n_ok = len(latencies)
        inference_time = float(sum(latencies))
        resource_rows = monitor.get_samples_flat()

        report = {
            'n_images': len(images),
            'n_ok': n_ok,
            'n_failed': len(images) - n_ok,
            'warmup': min(self.warmup, len(images)),
            'latency_s': self._latency_stats(latencies),
            'inference_time_s': inference_time,
            'throughput_samples_per_s': n_ok / inference_time
            if inference_time > 0
            else None,
            'wall_total_s': wall_total,
            'throughput_wall_samples_per_s': n_ok / wall_total
            if wall_total > 0
            else None,
            'n_resource_samples': len(resource_rows),
            'resources': self._resource_stats(resource_rows),
            'monitor': monitor.metadata(),
            'monitor_errors': monitor.get_errors(),
        }

        (self.output_dir / REPORT_NAME).write_text(json.dumps(report, indent=4))
        self._write_jsonl(self.output_dir / 'latencies.jsonl', records)
        self._write_jsonl(self.output_dir / 'resources.jsonl', resource_rows)

        return report
