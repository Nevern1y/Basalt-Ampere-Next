"""Select NVIDIA devices by physical index, before narrowing the worker to ordered UUIDs."""
import os
import re
import subprocess
import sys

from serve.local import Problem


# CUDA ordinal order need not be NVML order. Ask the driver in a short-lived
# process only for an inherited numeric mask; never initialise CUDA in the manager.
_VISIBLE = '''
import ctypes as c, sys, uuid
driver = c.WinDLL('nvcuda.dll') if sys.platform == 'win32' else c.CDLL('libcuda.so.1')
n = c.c_int()
if driver.cuInit(0) or driver.cuDeviceGetCount(c.byref(n)): sys.exit(1)
for i in range(n.value):
    buf = c.create_string_buffer(16)
    if driver.cuDeviceGetUuid(buf, i): sys.exit(1)
    print('GPU-' + str(uuid.UUID(bytes=buf.raw)))
'''


def select(gpu: str | None) -> list[dict]:
    if gpu == 'cpu':
        return []
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    if mask in ('', '-1'):
        if gpu is None:
            return []
        raise Problem('unsupported_gpu', 'CUDA_VISIBLE_DEVICES hides all GPUs; use --gpu cpu.')
    try:
        output = subprocess.check_output([
            'nvidia-smi', '--query-gpu=index,uuid,pci.bus_id,name,memory.total,memory.free,compute_cap',
            '--format=csv,noheader,nounits'], text=True, timeout=8, stderr=subprocess.DEVNULL)
        cards = {}
        for line in output.splitlines():
            index, uuid, pci, name, total, free, cc = map(str.strip, line.split(','))
            cards[index] = dict(index=int(index), uuid=uuid, pci=pci, name=name, total_mib=int(total),
                                free_mib=int(free), compute_cap=cc)
        if mask is not None:
            parts = [s.strip() for s in mask.split(',')]
            if not all(s.startswith('GPU-') for s in parts):
                parts = subprocess.check_output([sys.executable, '-I', '-S', '-c', _VISIBLE],
                                                text=True, timeout=10, stderr=subprocess.DEVNULL).splitlines()
            visible = {}
            for prefix in parts:
                matches = [i for i, d in cards.items() if d['uuid'].startswith(prefix)]
                if len(matches) != 1 or matches[0] in visible:
                    raise ValueError('invalid device mask')
                visible[matches[0]] = cards[matches[0]]
            cards = visible
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        if gpu is None and mask is None:
            return []
        raise Problem('unsupported_gpu', 'Cannot map GPUs. Check nvidia-smi and CUDA_VISIBLE_DEVICES or use --gpu cpu.') from exc
    if gpu is None:
        return list(cards.values())[:1]
    indices = list(cards) if gpu == 'all' else gpu.split(',')
    if not indices or len(set(indices)) != len(indices) or any(not re.fullmatch('[0-9]+', i) or i not in cards for i in indices):
        raise Problem('unsupported_gpu', 'Select distinct visible physical nvidia-smi indices, all, or cpu.')
    return [cards[i] for i in indices]
