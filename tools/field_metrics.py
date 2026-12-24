"""Read-only local sensors. A missing reading is not zero. No process or hardware identifiers in output."""
import ctypes as c
import os
import threading

import psutil


class _Memory(c.Structure):
    _fields_ = [(name, c.c_ulonglong) for name in ('total', 'free', 'used')]


# Integer NVML queries, units and selector (0: GPU temperature, graphics clock or TX; 1: RX).
_QUERIES = {
    'power_mw': ('PowerUsage', ()), 'limit_mw': ('PowerManagementLimit', ()),
    'temperature_c': ('Temperature', (0,)), 'graphics_mhz': ('ClockInfo', (0,)),
    'pcie_tx_kbs': ('PcieThroughput', (0,)), 'pcie_rx_kbs': ('PcieThroughput', (1,)),
}


def _read_gpu(lib, handle):
    memory = _Memory()
    ok = lib.nvmlDeviceGetMemoryInfo(handle, c.byref(memory)) == 0
    values = {'used_mib': memory.used >> 20 if ok else None, 'free_mib': memory.free >> 20 if ok else None}
    value = c.c_uint()
    for key, (fn, args) in _QUERIES.items():
        query = getattr(lib, 'nvmlDeviceGet' + fn, None)
        values[key] = value.value if query and query(handle, *args, c.byref(value)) == 0 else None
    return values


def _disk():
    try:
        return psutil.disk_io_counters()
    except (OSError, RuntimeError):
        return None


class FieldMetrics:
    """NVML indices are physical nvidia-smi indices, not remapped CUDA ordinals."""
    def __init__(self, indices):
        self.indices = indices
        self.lib = None
        self.cards = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.result = {'devices': [], 'available_ram_min_mib': None, 'samples': 0}

    def __enter__(self):
        if self.indices:
            try:
                lib = c.WinDLL('nvml.dll', winmode=0x800) if os.name == 'nt' else c.CDLL('libnvidia-ml.so.1')
                if lib.nvmlInit_v2() == 0:
                    self.lib = lib
            except (OSError, AttributeError):
                pass
        for index in self.indices:
            handle = c.c_void_p()
            values = {key: None for key in ('used_mib', 'free_mib', *_QUERIES)}
            self.result['devices'].append(values)
            if self.lib and self.lib.nvmlDeviceGetHandleByIndex_v2(index, c.byref(handle)) == 0:
                self.cards.append((handle, values))
        self.disk = _disk()
        self._sample()
        self.thread.start()
        return self

    def _sample(self):
        available = psutil.virtual_memory().available >> 20
        previous = self.result['available_ram_min_mib']
        self.result['available_ram_min_mib'] = available if previous is None else min(available, previous)
        self.result['samples'] += 1
        for handle, readings in self.cards:
            for key, value in _read_gpu(self.lib, handle).items():
                if value is None:
                    continue
                row = readings[key]
                if row is None:
                    readings[key] = dict(first=value, last=value, min=value, max=value)
                else:
                    row.update(last=value, min=min(value, row['min']), max=max(value, row['max']))

    def _loop(self):
        while not self.stop.wait(.25):
            self._sample()

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        try:
            self._sample()
            end = _disk()
            for key in ('read_bytes', 'write_bytes'):
                self.result['system_disk_' + key] = (getattr(end, key) - getattr(self.disk, key)
                                                     if self.disk and end else None)
        finally:
            if self.lib:
                self.lib.nvmlShutdown()
