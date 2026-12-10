import tempfile
import warnings
from pathlib import Path

import numpy as np


def _build_stats(
    framework: str,
    total: int,
    trainable: int | None,
    total_bytes: int,
    dtypes: set[str],
    disk_bytes: int,
) -> dict:
    """Build the output dictionary shared by all functions."""
    sorted_dtypes = sorted(dtypes)
    dtype = sorted_dtypes[0] if len(sorted_dtypes) == 1 else 'mixed'
    return {
        'framework': framework,
        'dtype': dtype,
        'dtypes': sorted_dtypes,
        'total_params': total,
        'trainable_params': trainable,
        'non_trainable_params': None if trainable is None else total - trainable,
        'size_bytes': total_bytes,
        'size_mb': round(total_bytes / 1024**2, 3),
        'disk_size_bytes': disk_bytes,
        'disk_size_mb': round(disk_bytes / 1024**2, 3),
    }


def _normalize_keras_dtype(dtype) -> str:
    return str(dtype).replace('<dtype: ', '').strip("'>")


def _itemsize(dtype) -> int:
    """Bytes per element for a Keras/TensorFlow dtype."""
    name = _normalize_keras_dtype(dtype)
    try:
        return np.dtype(name).itemsize
    except TypeError:
        if 'bfloat16' in name:
            return 2
        warnings.warn(
            f"Unknown dtype '{name}', assuming 4 bytes per element.", stacklevel=2
        )
        return 4


def _path_size_bytes(path: Path) -> int:
    """Return total size in bytes of a file or directory (e.g., sharded checkpoints)."""
    if not path.exists():
        raise FileNotFoundError(f'Weights path does not exist: {path}')
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob('*') if f.is_file())


def _dump_weights(model, framework: str, tmp_dir: Path, tree=None) -> Path:
    """Serialize model weights into `tmp_dir` and return the resulting path."""
    if framework == 'pytorch':
        import torch

        out = tmp_dir / 'weights.pt'
        torch.save(model.state_dict(), out)
        return out

    if framework == 'keras':
        out = tmp_dir / 'weights.weights.h5'
        model.save_weights(out)
        return out

    if framework == 'onnx':
        import onnx

        out = tmp_dir / 'model.onnx'
        onnx.save(model, out)
        return out

    if framework == 'jax':
        if model is not None and not hasattr(model, 'params') and tree is not None:
            import equinox as eqx

            out = tmp_dir / 'weights.eqx'
            eqx.tree_serialise_leaves(out, model)
            return out

        try:
            from flax import serialization

            out = tmp_dir / 'weights.msgpack'
            out.write_bytes(serialization.to_bytes(tree))
            return out
        except ImportError:
            import jax

            out = tmp_dir / 'weights.npz'
            leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(tree)]
            np.savez(out, *leaves)
            return out

    raise ValueError(f"Unsupported framework '{framework}'.")


def _get_disk_size_bytes(
    model,
    framework: str,
    weights_path: Path | None = None,
    tree=None,
) -> int:
    """Measure weight size from `weights_path` or via a temporary dump."""
    if weights_path is not None:
        return _path_size_bytes(Path(weights_path))

    with tempfile.TemporaryDirectory() as tmp_dir:
        dumped_path = _dump_weights(model, framework, Path(tmp_dir), tree=tree)
        return _path_size_bytes(dumped_path)


def get_pytorch_stats(model, weights_path: Path | None = None) -> dict:
    """Works for torch.nn.Module and Hugging Face PreTrainedModel."""
    params = list(model.parameters())
    total = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    total_bytes = sum(p.numel() * p.element_size() for p in params)
    total_bytes += sum(b.numel() * b.element_size() for b in model.buffers())

    dtypes = {str(p.dtype).replace('torch.', '') for p in params}
    if not dtypes:  # Fallback for quantized models where weights live in state_dict/buffers
        for val in model.state_dict().values():
            if hasattr(val, 'dtype'):
                dtypes.add(str(val.dtype).replace('torch.', ''))

    disk_bytes = _get_disk_size_bytes(model, 'pytorch', weights_path)
    return _build_stats('pytorch', total, trainable, total_bytes, dtypes, disk_bytes)


def get_keras_stats(model, weights_path: Path | None = None) -> dict:
    """Works for keras.Model and Hugging Face TFPreTrainedModel."""
    total = sum(int(np.prod(w.shape)) for w in model.weights)
    trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    total_bytes = sum(int(np.prod(w.shape)) * _itemsize(w.dtype) for w in model.weights)
    dtypes = {_normalize_keras_dtype(w.dtype) for w in model.weights}

    disk_bytes = _get_disk_size_bytes(model, 'keras', weights_path)
    return _build_stats('keras', total, trainable, total_bytes, dtypes, disk_bytes)


def get_onnx_stats(model, weights_path: Path | None = None) -> dict:
    """`model` is an onnx.ModelProto (the result of onnx.load)."""
    from onnx import numpy_helper

    total = total_bytes = 0
    dtypes = set()
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        total += arr.size
        total_bytes += arr.nbytes
        dtypes.add(arr.dtype.name)

    disk_bytes = _get_disk_size_bytes(model, 'onnx', weights_path)
    return _build_stats('onnx', total, None, total_bytes, dtypes, disk_bytes)


def get_jax_stats(
    model=None,
    params=None,
    weights_path: Path | None = None,
) -> dict:
    """
    Cases:
      - Equinox:           get_jax_stats(model)
      - HF Flax:           get_jax_stats(model)   (uses model.params)
      - Flax Linen/Haiku:  get_jax_stats(params=params)
    """
    import jax

    if params is not None:
        tree = params
    elif model is not None and hasattr(model, 'params'):  # HF Flax
        tree = model.params
    elif model is not None:  # Equinox: the model is a pytree holding its arrays
        import equinox as eqx

        tree = eqx.filter(model, eqx.is_array)
    else:
        raise ValueError('Pass either `model` or `params`.')

    leaves = jax.tree_util.tree_leaves(tree)
    total = sum(x.size for x in leaves)
    total_bytes = sum(x.nbytes for x in leaves)
    dtypes = {x.dtype.name for x in leaves}

    disk_bytes = _get_disk_size_bytes(model, 'jax', weights_path, tree=tree)
    # trainable is None as we cannot tell if it was used in jax.grad
    return _build_stats('jax', total, None, total_bytes, dtypes, disk_bytes)


_STATS_FUNCTIONS = {
    'pytorch': get_pytorch_stats,
    'keras': get_keras_stats,
    'onnx': get_onnx_stats,
    'jax': get_jax_stats,
}


def compute_stats(
    model,
    framework: str,
    weights_path: Path | None = None,
) -> dict:
    """Compute parameter count, precision, and memory/disk size stats for `model`."""
    stats_fn = _STATS_FUNCTIONS.get(framework)
    if stats_fn is None:
        supported = ', '.join(_STATS_FUNCTIONS)
        raise ValueError(
            f"Unsupported framework '{framework}'. Supported frameworks: {supported}."
        )
    return stats_fn(model, weights_path=weights_path)