from pathlib import Path
from typing import Tuple, Literal

from .tedn_evaluation.TEDn_lmx_xml import TEDn_lmx_xml
from omr_metrics.utils import pair_predictions_with_gt
from .omr_metric import OMRMetric


class TEDnMetric(OMRMetric):
    OUTPUT_FILE = Path('tedn.csv')

    def __init__(self, flavor: Literal['full', 'lmx'] = 'full') -> None:
        self.flavor = flavor

    def compute_metric(
        self, predicted_dir: Path, ground_truth_dir: Path, output_dir: Path
    ) -> Tuple[float, Path]:
        predicted_dir = Path(predicted_dir)
        ground_truth_dir = Path(ground_truth_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / TEDnMetric.OUTPUT_FILE
        total_gold_cost = 0
        total_edit_cost = 0

        with open(csv_path, 'w', encoding='utf-8') as csv_file:
            csv_file.write("prediction path,ground truth path,edit cost,gold cost,normalized edit cost\n")

            for pred_path, gt_path in pair_predictions_with_gt(predicted_dir, ground_truth_dir):
                pred_lmx = pred_path.read_text(encoding='utf-8').strip()
                gt_musicxml = gt_path.read_text(encoding='utf-8')

                result = TEDn_lmx_xml(pred_lmx, gt_musicxml, flavor=self.flavor)

                total_gold_cost += result.gold_cost
                total_edit_cost += result.edit_cost

                csv_file.write(
                    f"{pred_path},{gt_path},{result.edit_cost},{result.gold_cost},{result.normalized_edit_cost}\n"
                )

        mean_tedn = (total_edit_cost / total_gold_cost) if total_gold_cost > 0 else 0.0
        return (mean_tedn, csv_path)
