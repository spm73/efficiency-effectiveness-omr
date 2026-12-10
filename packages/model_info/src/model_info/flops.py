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


def _tensor_num_elements(x) -> int:
    import tensorflow as tf

    if isinstance(x, tf.RaggedTensor):
        return int(tf.size(x.flat_values))
    return int(tf.size(x))


def _rnn_timesteps_and_dim(x) -> tuple[int, int]:
    import tensorflow as tf

    if isinstance(x, tf.RaggedTensor):
        total_steps = int(tf.reduce_sum(x.row_lengths()))
        in_dim = int(x.flat_values.shape[-1])
    else:
        total_steps = int(x.shape[0] * x.shape[1])
        in_dim = int(x.shape[-1])
    return total_steps, in_dim


def _layer_macs(layer, inputs, outputs) -> int | None:
    """Return the MACs for a single `layer` call, or None if unsupported."""
    cls_name = type(layer).__name__

    if cls_name == 'Dense':
        in_features = int(layer.kernel.shape[0])
        return _tensor_num_elements(outputs) * in_features

    if cls_name in ('Conv1D', 'Conv2D', 'Conv3D'):
        kernel_ops = int(np.prod(layer.kernel.shape[:-1]))
        return _tensor_num_elements(outputs) * kernel_ops

    if cls_name in ('DepthwiseConv1D', 'DepthwiseConv2D'):
        kernel_ops = int(np.prod(layer.depthwise_kernel.shape[:-2]))
        return _tensor_num_elements(outputs) * kernel_ops

    cell_gates = {'LSTMCell': 4, 'GRUCell': 3, 'SimpleRNNCell': 1}
    if cls_name in cell_gates:
        x = inputs[0] if isinstance(inputs, (list, tuple)) else inputs
        batch = int(x.shape[0])
        in_dim = int(x.shape[-1])
        units = int(layer.units)
        return batch * cell_gates[cls_name] * (in_dim + units) * units

    rnn_gates = {'LSTM': 4, 'GRU': 3, 'SimpleRNN': 1}
    if cls_name in rnn_gates:
        x = inputs[0] if isinstance(inputs, (list, tuple)) else inputs
        total_steps, in_dim = _rnn_timesteps_and_dim(x)
        units = int(layer.units)
        return total_steps * rnn_gates[cls_name] * (in_dim + units) * units

    return None


def get_keras_flops(model, inputs) -> dict:
    """Compute FLOPs and MACs dynamically by running a real forward pass."""
    import tensorflow as tf

    total_macs = 0
    unhandled_layers = set()
    originals = {}

    ignored_types = {
        'BatchNormalization', 'LayerNormalization', 'GroupNormalization',
        'Embedding', 'Bidirectional', 'TimeDistributed',
    }

    def make_hook(layer, orig_call):
        def hooked_call(*args, **kwargs):
            out = orig_call(*args, **kwargs)
            inp = args[0] if args else kwargs.get('inputs')
            macs = _layer_macs(layer, inp, out)
            if macs is not None:
                nonlocal total_macs
                total_macs += macs
            elif getattr(layer, '_trainable_weights', None) and type(layer).__name__ not in ignored_types:
                unhandled_layers.add(f'{layer.name} ({type(layer).__name__})')
            return out

        return hooked_call

    for layer in model.submodules:
        if hasattr(layer, 'call') and not isinstance(layer, tf.keras.Model):
            originals[layer] = layer.call
            layer.call = make_hook(layer, layer.call)

    prev_eager = tf.config.functions_run_eagerly()
    try:
        tf.config.run_functions_eagerly(True)
        model(inputs, training=False)
    finally:
        tf.config.run_functions_eagerly(prev_eager)
        for layer, orig_call in originals.items():
            layer.call = orig_call

    if unhandled_layers:
        warnings.warn(
            f'Layers with weights not accounted for in FLOPs: {sorted(unhandled_layers)}',
            stacklevel=2,
        )

    flops = total_macs * 2
    return {'flops': flops, 'macs': float(total_macs)}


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
