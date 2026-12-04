import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


def get_pytorch_flops(model, inputs) -> dict:
    """`inputs` is a tensor, a tuple/list of tensors or a dict of tensors."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    device = next(model.parameters()).device

    def to_device(x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        return x.to(device) if hasattr(x, 'to') else x

    args, kwargs = [], {}
    if isinstance(inputs, dict):
        kwargs = {k: to_device(v) for k, v in inputs.items()}
    elif isinstance(inputs, (tuple, list)):
        args = [to_device(v) for v in inputs]
    else:
        args = [to_device(inputs)]

    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(*args, **kwargs)

    flops = counter.get_total_flops()
    return {'flops': flops, 'macs': flops / 2}


def get_keras_flops(model, inputs) -> dict:
    """`inputs` is an array/tensor, a list/tuple of them or a dict of them."""
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import (
        convert_variables_to_constants_v2_as_graph,
    )

    def to_spec(x):
        return tf.TensorSpec(tuple(x.shape), x.dtype)

    if isinstance(inputs, dict):
        spec = {k: to_spec(v) for k, v in inputs.items()}
    elif isinstance(inputs, (tuple, list)):
        spec = [to_spec(v) for v in inputs]
    else:
        spec = to_spec(inputs)

    @tf.function
    def forward(x):
        return model(x, training=False)

    concrete = forward.get_concrete_function(spec)
    _, graph_def = convert_variables_to_constants_v2_as_graph(concrete)

    with tf.Graph().as_default() as graph:
        tf.graph_util.import_graph_def(graph_def, name='')
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        info = tf.compat.v1.profiler.profile(graph=graph, options=opts)

    flops = info.total_float_ops
    return {'flops': flops, 'macs': flops / 2}


_FLOPS_FUNCTIONS = {
    'pytorch': get_pytorch_flops,
    'keras': get_keras_flops,
}


def compute_flops(
    model,
    framework: str,
    image_path: Path,
    preprocess: Callable[[Path], Any] | None = None,
) -> dict:
    """Run `model` on `image_path` and return its FLOPs and MACs.

    `preprocess` takes the image Path and returns the model input exactly as
    it must be fed (batch dimension included). If None, `image_path` is passed
    to the model as is, since the preprocessing is done inside the model.
    """
    flops_fn = _FLOPS_FUNCTIONS.get(framework)
    if flops_fn is None:
        warnings.warn(
            f'FLOPs are not implemented for {framework}; reporting None.', stacklevel=2
        )
        return {'flops': None, 'macs': None}

    inputs = preprocess(image_path) if preprocess else image_path
    return flops_fn(model, inputs)
