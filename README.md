# Efficiency & Effectiveness OMR

Evaluation pipeline for Optical Music Recognition (OMR) models covering model efficiency, inference resource usage and effectiveness metrics.

The pipeline consists of four sequential stages:

1. **`model_info`**: Runs a user-provided script to collect model efficiency information (the `model_info` package provides classes and helper functions to use inside the script).
2. **`inference_evaluation`**: Runs a user-provided script to evaluate inference and resource consumption (the `inference_evaluation` package provides classes and helper functions to use inside the script).
3. **`omr_metrics`**: Computes OMR effectiveness metrics (`omrned`, `ser`, `tedn`) comparing predictions against ground truth.
4. **`report_aggregator`**: Aggregates the stage reports into `report.json` and generates `report_viewer.html`.

## Installation

Using `uv` (recommended for the workspace):

```bash
uv sync
```

Using `pip` from GitHub (for example inside a Docker container):

```bash
pip install \
  "model-info @ git+https://github.com/<user>/<repo>.git#subdirectory=packages/model_info" \
  "inference-evaluation @ git+https://github.com/<user>/<repo>.git#subdirectory=packages/inference_evaluation" \
  "omr-metrics @ git+https://github.com/<user>/<repo>.git#subdirectory=packages/omr_metrics" \
  "report-aggregator @ git+https://github.com/<user>/<repo>.git#subdirectory=packages/report_aggregator" \
  "efficiency-effectiveness-omr @ git+https://github.com/<user>/<repo>.git"
```

## Running the Full Pipeline

You can run the full pipeline via the installed CLI entrypoint or as a Python module:

```bash
efficiency-effectiveness-omr \
  --model-info-script path/to/model_info_script.py \
  --inference-evaluation-script path/to/inference_script.py \
  --output-dir path/to/output \
  --metrics omrned,ser,tedn \
  --evaluation-format musicxml \
  --predicted-dir path/to/predictions \
  --ground-truth-dir path/to/ground_truth \
  --metadata model=my-model
```

Or with `python -m`:

```bash
python -m efficiency_effectiveness_omr --help
```

> **Note on formats:** `musicxml` is always supported. Additional formats (`abc`, `kern`, `humdrum`) are enabled automatically when `music21 >= 9` is installed (Python 3.11+).

## Running a Single Stage

Each stage can also be executed independently:

### 1. `model_info`

```bash
python -m model_info --script path/to/model_info_script.py
```

### 2. `inference_evaluation`

```bash
python -m inference_evaluation --script path/to/inference_script.py
```

### 3. `omr_metrics`

```bash
python -m omr_metrics \
  --output-dir path/to/output \
  --metrics omrned,ser,tedn \
  --evaluation-format musicxml \
  --predicted-dir path/to/predictions \
  --ground-truth-dir path/to/ground_truth
```

### 4. `report_aggregator`

```bash
python -m report_aggregator \
  --output-dir path/to/output \
  --metadata model=my-model
```

## Using as a Library

You can also import any stage directly in Python:

```python
from efficiency_effectiveness_omr import (
    inference_evaluation,
    model_info,
    omr_metrics,
    report_aggregator,
)
```
