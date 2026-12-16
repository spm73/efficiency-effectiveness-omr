import ctypes
import ctypes.util
import time
from typing import Callable, TypeVar, Any

MODEL = TypeVar("MODEL")


def _load_cudart():
    lib_name = ctypes.util.find_library("cudart") or "libcudart.so"
    try:
        return ctypes.CDLL(lib_name)
    except OSError:
        return None


_CUDART = _load_cudart()


def _default_sync(_model: Any = None) -> None:
    if _CUDART is not None:
        _CUDART.cudaDeviceSynchronize()


def measure_load(
    load_fn: Callable[..., MODEL],
    sync_fn: Callable[[MODEL], None] | None,
    *args: Any,
    **kwargs: Any,
) -> tuple[MODEL, float]:
    if sync_fn is None:
        sync_fn = _default_sync

    t0 = time.perf_counter()
    model = load_fn(*args, **kwargs)
    sync_fn(model)
    elapsed = time.perf_counter() - t0
    return model, elapsed