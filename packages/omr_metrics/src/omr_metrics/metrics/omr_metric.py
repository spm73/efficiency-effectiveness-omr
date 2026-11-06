from abc import ABC, abstractmethod
from pathlib import Path


class OMRMetric(ABC):
    @abstractmethod
    def compute_metric(
        self, predicted_dir: Path, ground_truth_dir: Path, output_dir: Path
    ) -> tuple[float, Path]:
        pass
