import csv
from pathlib import Path

from Levenshtein import distance as levenshtein

from omr_metrics.tokenizers import Tokenizer
from omr_metrics.utils import pair_predictions_with_gt

from .omr_metric import OMRMetric


class SERMetric(OMRMetric):
    OUTPUT_FILE = Path('ser.csv')

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer

    def compute_metric(
        self, predicted_dir: Path, ground_truth_dir: Path, output_dir: Path
    ) -> tuple[float, Path]:
        ser_per_prediction = []
        csv_path = output_dir / SERMetric.OUTPUT_FILE

        with open(csv_path, 'w', encoding='utf-8', newline='') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(['prediction path', 'ground truth path', 'ser'])
            for prediction, ground_truth in pair_predictions_with_gt(
                predicted_dir, ground_truth_dir
            ):
                tokens_prediction = self.tokenizer.to_tokens(prediction)
                tokens_ground_truth = self.tokenizer.to_tokens(ground_truth)
                acc_ed_dist = 0
                acc_len = 0
                for token_prediction, token_ground_truth in zip(
                    tokens_prediction, tokens_ground_truth
                ):
                    acc_ed_dist += levenshtein(token_prediction, token_ground_truth)
                    acc_len += len(token_ground_truth)
                ser = (
                    acc_ed_dist / acc_len
                    if acc_len > 0
                    else (1.0 if acc_ed_dist > 0 else 0.0)
                )
                ser_per_prediction.append(ser)
                writer.writerow([str(prediction), str(ground_truth), ser])

        mean_ser = (
            sum(ser_per_prediction) / len(ser_per_prediction)
            if len(ser_per_prediction) > 0
            else 0.0
        )
        return (mean_ser, csv_path)
