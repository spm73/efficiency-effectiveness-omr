from collections.abc import Iterator
from pathlib import Path


def pair_predictions_with_gt(
    predictions_dir: Path, ground_truth_dir: Path
) -> Iterator[tuple[Path, Path]]:
    assert predictions_dir.exists(), f'{predictions_dir} does not exists'
    assert ground_truth_dir.exists(), f'{ground_truth_dir} does not exists'

    assert predictions_dir.is_dir(), f'{predictions_dir} is not a directory'
    assert ground_truth_dir.is_dir(), f'{ground_truth_dir} is not a directory'

    for pred_path in predictions_dir.iterdir():
        if pred_path.is_file():
            gt_path = ground_truth_dir / pred_path.name
            if gt_path.is_file():
                yield pred_path, gt_path
