import concurrent.futures
import csv
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

from omr_metrics.utils import pair_predictions_with_gt

from .omr_metric import OMRMetric
from .tedn_evaluation.evaluation.TEDn import TEDn
from .tedn_evaluation.evaluation.TEDn_xml_xml import TEDn_xml_xml


def _compute_single_pair(
    pred_content: str, gt_content: str, flavor: str
) -> tuple[int, int, float]:
    try:
        result = TEDn_xml_xml(pred_content, gt_content, flavor=flavor)
        return result.edit_cost, result.gold_cost, result.normalized_edit_cost
    except Exception:
        try:
            gold_root = ET.fromstring(gt_content)
            dummy_res = TEDn(gold_root, gold_root)
            gold_cost = dummy_res.gold_cost if dummy_res.gold_cost > 0 else 100
        except Exception:
            gold_cost = 100
        return gold_cost, gold_cost, 1.0


class TEDnMetric(OMRMetric):
    OUTPUT_FILE = Path('tedn.csv')

    def __init__(
        self,
        flavor: Literal['full', 'lmx'] = 'full',
        timeout: float = 300.0,
        num_workers: int = 4,
    ) -> None:
        self.flavor = flavor
        self.timeout = timeout
        self.num_workers = num_workers

    def compute_metric(
        self, predicted_dir: Path, ground_truth_dir: Path, output_dir: Path
    ) -> tuple[float, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / TEDnMetric.OUTPUT_FILE
        total_gold_cost = 0
        total_edit_cost = 0

        pairs = list(pair_predictions_with_gt(predicted_dir, ground_truth_dir))
        results_data = []

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=self.num_workers
        ) as executor:
            future_to_pair = {}
            for pred_path, gt_path in pairs:
                try:
                    pred_content = pred_path.read_text(encoding='utf-8')
                    gt_content = gt_path.read_text(encoding='utf-8')
                except Exception:
                    pred_content = ''
                    gt_content = ''

                future = executor.submit(
                    _compute_single_pair, pred_content, gt_content, self.flavor
                )
                future_to_pair[future] = (pred_path, gt_path)

            for future in concurrent.futures.as_completed(future_to_pair):
                pred_path, gt_path = future_to_pair[future]
                try:
                    edit_cost, gold_cost, norm_cost = future.result(
                        timeout=self.timeout
                    )
                except (concurrent.futures.TimeoutError, Exception):
                    try:
                        gt_content = gt_path.read_text(encoding='utf-8')
                        gold_root = ET.fromstring(gt_content)
                        dummy_res = TEDn(gold_root, gold_root)
                        gold_cost = (
                            dummy_res.gold_cost if dummy_res.gold_cost > 0 else 100
                        )
                    except Exception:
                        gold_cost = 100
                    edit_cost, gold_cost, norm_cost = gold_cost, gold_cost, 1.0

                results_data.append(
                    (pred_path, gt_path, edit_cost, gold_cost, norm_cost)
                )

        # Sort or maintain stable order if needed (here we can sort by pred_path string)
        results_data.sort(key=lambda x: str(x[0]))

        with open(csv_path, 'w', encoding='utf-8', newline='') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                [
                    'prediction path',
                    'ground truth path',
                    'edit cost',
                    'gold cost',
                    'normalized edit cost',
                ]
            )

            for pred_path, gt_path, edit_cost, gold_cost, norm_cost in results_data:
                total_gold_cost += gold_cost
                total_edit_cost += edit_cost
                writer.writerow(
                    [
                        str(pred_path),
                        str(gt_path),
                        edit_cost,
                        gold_cost,
                        norm_cost,
                    ]
                )

        mean_tedn = total_edit_cost / total_gold_cost if total_gold_cost > 0 else 0.0
        return (mean_tedn, csv_path)
