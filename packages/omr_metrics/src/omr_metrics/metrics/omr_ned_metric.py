from pathlib import Path

from musicdiff import diff_ml_training

from .omr_metric import OMRMetric


class OMRNEDMetric(OMRMetric):
    OUTPUT_FILE = Path('omr_ned.csv')

    def compute_metric(
        self, predicted_dir: Path, ground_truth_dir: Path, output_dir: Path
    ) -> tuple[float, Path]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        score, spreadsheet_path = diff_ml_training(
            predicted_folder=str(predicted_dir.absolute()),
            ground_truth_folder=str(ground_truth_dir.absolute()),
            output_folder=str(output_dir.absolute()),
        )
        spreadsheet_path = Path(spreadsheet_path)
        desired_path = output_dir / OMRNEDMetric.OUTPUT_FILE

        if spreadsheet_path.exists() and spreadsheet_path != desired_path:
            spreadsheet_path.rename(desired_path)

        return score, desired_path
