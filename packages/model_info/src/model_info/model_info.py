from collections.abc import Callable
from json import dump
from pathlib import Path
from struct import unpack
from typing import Any

from .flops import compute_flops
from .stats import compute_stats
from .load_time import measure_load, MODEL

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


def _get_image_dimensions() -> dict[str, int]:
    """Return width, height, and channels of a PNG file."""
    with open(TEST_IMAGE, 'rb') as f:
        header = f.read(26)
    width, height, _, color_type = unpack('>IIBB', header[16:26])
    color_type_to_channels = {
        0: 1,
        2: 3, 
        3: 1, 
        4: 2, 
        6: 4
    }
    channels = color_type_to_channels[color_type]
    return {'width': width, 'height': height, 'channels': channels}


def model_info(
    load_fn: Callable[..., MODEL],
    output_dir: Path,
    *args: Any,
    preprocess: Callable[[Path], Any] | None = None,
    weights_path: Path | None = None,
    sync_fn: Callable[[MODEL], None] | None = None,
    **kwargs: Any
) -> dict:
    """Extract stats and FLOPs of `model` and save them as JSON in a report."""
    model, load_time = measure_load(load_fn, sync_fn, *args, **kwargs)
    framework = _detect_framework(model)
    stats = compute_stats(model, framework, weights_path=weights_path)
    stats.update(compute_flops(model, framework, TEST_IMAGE, preprocess))
    stats['test_image_dimensions'] = _get_image_dimensions()
    stats['load_time_s'] = load_time

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / REPORT_NAME, 'w') as file:
        dump(stats, file, indent=4)
    return stats