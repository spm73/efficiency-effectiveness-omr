from collections.abc import Callable
from json import dump
from pathlib import Path
from typing import Any

from .flops import compute_flops
from .stats import compute_stats

REPORT_NAME = Path('efficiency_report.json')
TEST_IMAGE = Path(__file__).parent / 'data/test_image.png'
SUPPORTED_FRAMEWORKS = ('pytorch', 'keras', 'onnx', 'jax')


def _detect_framework(model) -> str:
    # Inspect the class hierarchy without importing any library
    modules = {c.__module__.split('.')[0] for c in type(model).__mro__}
    if 'torch' in modules:  # includes Hugging Face PreTrainedModel
        return 'pytorch'
    if modules & {'keras', 'tensorflow', 'tf_keras'}:  # includes TFPreTrainedModel
        return 'keras'
    if 'onnx' in modules:  # onnx.ModelProto
        return 'onnx'
    if 'equinox' in modules:
        return 'jax'
    # Hugging Face Flax models keep their weights in .params
    if 'transformers' in modules and hasattr(model, 'params'):
        return 'jax'

    supported = ', '.join(SUPPORTED_FRAMEWORKS)
    raise TypeError(
        f'Could not detect a supported framework for model of type '
        f'{type(model).__module__}.{type(model).__qualname__}. '
        f'Supported frameworks: {supported}. '
        f'For Flax Linen/Haiku, call get_jax_stats(params=...) directly.'
    )


def model_info(
    model,
    output_dir: Path,
    preprocess: Callable[[Path], Any] | None = None,
) -> dict:
    """Extract stats and FLOPs of `model` and save them as JSON in a report."""
    framework = _detect_framework(model)
    stats = compute_stats(model, framework)
    stats.update(compute_flops(model, framework, TEST_IMAGE, preprocess))

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / REPORT_NAME, 'w') as file:
        dump(stats, file, indent=4)
    return stats
