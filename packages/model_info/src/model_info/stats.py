import warnings

import numpy as np


def _build_stats(framework, total, trainable, total_bytes) -> dict:
    """Build the output dictionary shared by all functions."""
    return {
        'framework': framework,
        'total_params': total,
        'trainable_params': trainable,
        'non_trainable_params': None if trainable is None else total - trainable,
        'size_bytes': total_bytes,
        'size_mb': round(total_bytes / 1024**2, 3),
    }


def _itemsize(dtype) -> int:
    """Bytes per element for a Keras/TensorFlow dtype."""
    name = str(dtype).replace('<dtype: ', '').strip("'>")
    try:
        return np.dtype(name).itemsize
    except TypeError:
        if 'bfloat16' in name:
            return 2
        warnings.warn(
            f"Unknown dtype '{name}', assuming 4 bytes per element.", stacklevel=2
        )
        return 4


def get_pytorch_stats(model) -> dict:
    """Works for torch.nn.Module and Hugging Face PreTrainedModel."""
    params = list(model.parameters())
    total = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    total_bytes = sum(p.numel() * p.element_size() for p in params)
    total_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
    return _build_stats('pytorch', total, trainable, total_bytes)


def get_keras_stats(model) -> dict:
    """Works for keras.Model and Hugging Face TFPreTrainedModel."""
    total = sum(int(np.prod(w.shape)) for w in model.weights)
    trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    total_bytes = sum(int(np.prod(w.shape)) * _itemsize(w.dtype) for w in model.weights)
    return _build_stats('keras', total, trainable, total_bytes)


def get_onnx_stats(model) -> dict:
    """`model` is an onnx.ModelProto (the result of onnx.load)."""
    from onnx import numpy_helper

    total = total_bytes = 0
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        total += arr.size
        total_bytes += arr.nbytes

    return _build_stats('onnx', total, None, total_bytes)


def get_jax_stats(model=None, params=None) -> dict:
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
    # trainable is None as we cannot tell if it was used in jax.grad
    return _build_stats('jax', total, None, total_bytes)


_STATS_FUNCTIONS = {
    'pytorch': get_pytorch_stats,
    'keras': get_keras_stats,
    'onnx': get_onnx_stats,
    'jax': get_jax_stats,
}


def compute_stats(model, framework: str) -> dict:
    """Compute parameter count and tensor size stats for `model`."""
    stats_fn = _STATS_FUNCTIONS.get(framework)
    if stats_fn is None:
        supported = ', '.join(_STATS_FUNCTIONS)
        raise ValueError(
            f"Unsupported framework '{framework}'. Supported frameworks: {supported}."
        )
    return stats_fn(model)
