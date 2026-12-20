"""Background resource sampler: GPU (pynvml, else nvidia-smi), CPU, RAM, disk -> JSON lines.  Never raises into the training process."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path


class ResourceMonitor:
    def __init__(self, out_dir: Path, interval_s: float = 30.0):
        self.path = Path(out_dir) / 'resources.jsonl'
        self.dir = Path(out_dir)
        self.interval = interval_s
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self.last = {}
        self._nv = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nv = pynvml
        except Exception:
            self._nv = None

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self._stop.set()

    def sample(self) -> dict:
        s = {'t': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        try:
            import psutil
            s['cpu_percent'] = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            s['ram_used_gb'] = round((vm.total - vm.available) / 2 ** 30, 2)
            s['ram_total_gb'] = round(vm.total / 2 ** 30, 2)
        except Exception:
            pass
        s['disk_free_gb'] = round(shutil.disk_usage(self.dir).free / 2 ** 30, 1)
        gpus = []
        if self._nv is not None:
            try:
                for i in range(self._nv.nvmlDeviceGetCount()):
                    h = self._nv.nvmlDeviceGetHandleByIndex(i)
                    u, m = self._nv.nvmlDeviceGetUtilizationRates(h), self._nv.nvmlDeviceGetMemoryInfo(h)
                    gpus.append({'util': u.gpu, 'mem_used_gb': round(m.used / 2 ** 30, 2), 'mem_total_gb': round(m.total / 2 ** 30, 2),
                                 'temp_c': self._nv.nvmlDeviceGetTemperature(h, 0), 'power_w': round(self._nv.nvmlDeviceGetPowerUsage(h) / 1000, 1)})
            except Exception:
                pass
        elif shutil.which('nvidia-smi'):
            try:
                out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw', '--format=csv,noheader,nounits'],
                                     capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
                for l in out:
                    a = [x.strip() for x in l.split(',')]
                    gpus.append({'util': float(a[0]), 'mem_used_gb': round(float(a[1]) / 1024, 2), 'mem_total_gb': round(float(a[2]) / 1024, 2), 'temp_c': float(a[3]), 'power_w': float(a[4])})
            except Exception:
                pass
        s['gpus'] = gpus
        self.last = s
        return s

    def _loop(self):
        while not self._stop.is_set():
            try:
                with open(self.path, 'a') as f:
                    f.write(json.dumps(self.sample()) + '\n')
            except Exception:
                pass
            self._stop.wait(self.interval)
