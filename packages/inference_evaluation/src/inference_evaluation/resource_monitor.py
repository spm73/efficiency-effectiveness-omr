import os
import threading
import time
from pathlib import Path

try:
    import pynvml  # pip install nvidia-ml-py
except ImportError:
    pynvml = None


class ResourceMonitor(threading.Thread):
    """
    Samples container resources (cgroup v2) and NVIDIA GPUs (NVML) in the background.

    Conventions:
      - cpu_percent: 100 == one full core (can exceed 100 with several cores).
      - cpu_percent_of_limit: 100 == all the CPU the container is allowed to use.
      - memory_percent: relative to the effective limit (cgroup limit, or host RAM
        if the container has no limit). See memory_limit_source.
      - Metrics that cannot be computed are None, never 0.0.
    """

    MAX_ERRORS = 100

    def __init__(
        self,
        interval: float = 0.5,
        cgroup_path: str = '/sys/fs/cgroup',
        monitor_gpu: bool = True,
        gpu_indices: list | None = None,
    ) -> None:
        super().__init__(daemon=True, name='ResourceMonitor')

        self.interval = interval
        self.cgroup_path = Path(cgroup_path)

        self._stop_event = threading.Event()

        self.samples = []
        self.errors = []

        self._previous_cpu_usage = None
        self._previous_timestamp = None
        self._memory_peak_observed = 0

        self.cpu_limit_cores, self.cpu_limit_source = self._resolve_cpu_limit()
        self.memory_limit_bytes, self.memory_limit_source = self._resolve_memory_limit()

        self._gpu_handles = []
        self._nvml_initialized = False
        self.gpu_info = []
        self.gpu_error = None
        if monitor_gpu:
            self._init_gpu(gpu_indices)

    def _read_file(self, filename: str) -> str:
        return (self.cgroup_path / filename).read_text().strip()

    def _record_error(self, source: str, error: Exception):
        if len(self.errors) < self.MAX_ERRORS:
            self.errors.append(
                {'timestamp': time.time(), 'source': source, 'error': str(error)}
            )

    @staticmethod
    def _read_host_memory_total() -> int | None:
        try:
            with open('/proc/meminfo') as f:
                for line in f:
                    if line.startswith('MemTotal'):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError):
            pass
        return None

    @staticmethod
    def _parse_flat_keyed(text: str) -> dict:
        """Parses 'key value' lines (cpu.stat, memory.stat)."""
        result = {}
        for line in text.splitlines():
            parts = line.split()
            if len(parts) == 2:
                try:
                    result[parts[0]] = int(parts[1])
                except ValueError:
                    pass
        return result

    def _resolve_memory_limit(self):
        """
        memory.max contains 'max' when the container has no limit. In that case
        the real ceiling is the host RAM.
        """
        try:
            value = self._read_file('memory.max')
            if value != 'max':
                return int(value), 'cgroup'
        except (OSError, ValueError):
            pass

        host_total = self._read_host_memory_total()
        if host_total is not None:
            return host_total, 'host'
        return None, None

    def _resolve_cpu_limit(self):
        """
        Effective number of cores: min(cpuset/affinity, cpu.max quota / period).
        """
        try:
            cores = float(len(os.sched_getaffinity(0)))
            source = 'affinity'
        except (AttributeError, OSError):
            cores = float(os.cpu_count() or 1)
            source = 'host'

        try:
            quota, period = self._read_file('cpu.max').split()
            if quota != 'max':
                quota_cores = int(quota) / int(period)
                if quota_cores < cores:
                    return quota_cores, 'cgroup_quota'
        except (OSError, ValueError):
            pass

        return cores, source

    def _init_gpu(self, gpu_indices):
        if pynvml is None:
            self.gpu_error = 'pynvml not installed (pip install nvidia-ml-py)'
            return

        try:
            pynvml.nvmlInit()
            self._nvml_initialized = True

            indices = (
                range(pynvml.nvmlDeviceGetCount())
                if gpu_indices is None
                else gpu_indices
            )

            for index in indices:
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode()
                total = pynvml.nvmlDeviceGetMemoryInfo(handle).total

                self._gpu_handles.append((index, handle))
                self.gpu_info.append(
                    {'index': index, 'name': name, 'vram_total_bytes': total}
                )
        except Exception as error:
            self.gpu_error = str(error)
            self._gpu_handles = []

    def _shutdown_gpu(self):
        if self._nvml_initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_initialized = False

    def _collect_gpu_metrics(self) -> list:
        gpus = []
        for index, handle in self._gpu_handles:
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)

            try:
                power_w = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
            except Exception:
                power_w = None

            gpus.append(
                {
                    'index': index,
                    'util_percent': utilization.gpu,
                    'memory_controller_util_percent': utilization.memory,
                    'vram_used_bytes': memory.used,
                    'vram_total_bytes': memory.total,
                    'vram_percent': (memory.used / memory.total * 100)
                    if memory.total
                    else None,
                    'power_w': power_w,
                }
            )
        return gpus

    def _collect_cgroup_metrics(self, monotonic_timestamp: float) -> dict:
        cpu_stat = self._parse_flat_keyed(self._read_file('cpu.stat'))
        cpu_usage = cpu_stat['usage_usec']

        memory_usage = int(self._read_file('memory.current'))
        self._memory_peak_observed = max(self._memory_peak_observed, memory_usage)

        try:
            memory_peak = int(self._read_file('memory.peak'))
        except (OSError, ValueError):
            memory_peak = None

        try:
            memory_stat = self._parse_flat_keyed(self._read_file('memory.stat'))
            memory_anon = memory_stat.get('anon')
            memory_file = memory_stat.get('file')
        except OSError:
            memory_anon = memory_file = None

        cpu_percent = None
        cpu_percent_of_limit = None
        if self._previous_cpu_usage is not None:
            time_delta = monotonic_timestamp - self._previous_timestamp
            if time_delta > 0:
                cores_used = (
                    (cpu_usage - self._previous_cpu_usage) / 1_000_000 / time_delta
                )
                cpu_percent = cores_used * 100
                if self.cpu_limit_cores:
                    cpu_percent_of_limit = cores_used / self.cpu_limit_cores * 100

        self._previous_cpu_usage = cpu_usage
        self._previous_timestamp = monotonic_timestamp

        memory_percent = None
        if self.memory_limit_bytes:
            memory_percent = memory_usage / self.memory_limit_bytes * 100

        return {
            'cpu_percent': cpu_percent,
            'cpu_percent_of_limit': cpu_percent_of_limit,
            'cpu_usage_usec': cpu_usage,
            'cpu_n_throtteled': cpu_stat.get('nr_throttled'),
            'cpu_throttled_usec': cpu_stat.get('throttled_usec'),
            'memory_usage_bytes': memory_usage,
            'memory_anon_bytes': memory_anon,
            'memory_file_bytes': memory_file,
            'memory_peak_bytes': memory_peak,
            'memory_peak_observed_bytes': self._memory_peak_observed,
            'memory_limit_bytes': self.memory_limit_bytes,
            'memory_percent': memory_percent,
        }

    def _collect_metrics(self) -> dict:
        sample = {'timestamp': time.time()}
        monotonic_timestamp = time.perf_counter()

        try:
            sample.update(self._collect_cgroup_metrics(monotonic_timestamp))
        except Exception as error:
            self._record_error('cgroup', error)

        if self._gpu_handles:
            try:
                sample['gpus'] = self._collect_gpu_metrics()
            except Exception as error:
                self._record_error('gpu', error)
                sample['gpus'] = None

        return sample

    def run(self):
        next_tick = time.perf_counter()
        while not self._stop_event.is_set():
            self.samples.append(self._collect_metrics())

            next_tick += self.interval
            delay = next_tick - time.perf_counter()
            if delay < 0:
                next_tick = time.perf_counter()
                delay = 0
            self._stop_event.wait(delay)

    def stop(self):
        self._stop_event.set()
        if self.is_alive():
            self.join()
        self._shutdown_gpu()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def metadata(self) -> dict:
        """Static info worth saving next to the samples."""
        return {
            'interval_s': self.interval,
            'cpu_limit_cores': self.cpu_limit_cores,
            'cpu_limit_source': self.cpu_limit_source,
            'memory_limit_bytes': self.memory_limit_bytes,
            'memory_limit_source': self.memory_limit_source,
            'gpus': self.gpu_info,
            'gpu_error': self.gpu_error,
        }

    def get_samples(self) -> list:
        return self.samples.copy()

    def get_samples_flat(self) -> list:
        """One flat dict per sample (gpu0_util_percent, gpu1_vram_percent, ...), ready for pandas."""
        rows = []
        for sample in self.samples:
            row = {k: v for k, v in sample.items() if k != 'gpus'}
            for gpu in sample.get('gpus') or []:
                for key, value in gpu.items():
                    if key != 'index':
                        row[f'gpu{gpu["index"]}_{key}'] = value
            rows.append(row)
        return rows

    def get_errors(self) -> list:
        return self.errors.copy()
