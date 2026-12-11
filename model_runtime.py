"""Process-local model residency shared by CLI jobs and the long-lived MCP server.

Models are loaded lazily, with one configuration per family. Per-request
streaming/recognition state is never cached here. No downloads or services.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import gc
from pathlib import Path
import shutil
import subprocess
import sys
import threading

GIB = 1024**3


def file_identity(*paths):
    result=[]
    for path in paths:
        p=Path(path)
        if p.is_file():
            s=p.stat()
            result.append((str(p.resolve()),s.st_size,s.st_mtime_ns))
    return tuple(result)


def gpu_memory():
    """Return actual free/total bytes if the selected GPU is unambiguous."""
    torch=sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_initialized():
                return tuple(int(v) for v in torch.cuda.mem_get_info(0))
        except Exception:
            pass
    # Avoid importing PyTorch just to inspect CTranslate2's GPU.
    exe=shutil.which("nvidia-smi")
    if exe:
        try:
            raw=subprocess.check_output([exe,"--query-gpu=memory.free,memory.total",
                                         "--format=csv,noheader,nounits"],
                                         timeout=3,stderr=subprocess.DEVNULL,text=True)
            lines=[line for line in raw.splitlines() if line.strip()]
            if len(lines)==1:
                return tuple(int(v.strip())*1024**2 for v in lines[0].split(","))
        except (OSError,ValueError,subprocess.SubprocessError):
            pass
    return None


def host_available():
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except (ImportError,OSError,AttributeError):
        return None


def _release_memory():
    gc.collect()
    torch=sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception:
            pass


@dataclass
class Entry:
    key: tuple
    value: object
    location: str
    estimated: int
    park: object = None
    restore: object = None


class ModelPool:
    def __init__(self,max_gpu=3,max_host=6):
        self.entries=OrderedDict()
        self.lock=threading.RLock()
        self.max_gpu=max_gpu
        self.max_host=max_host
        self.loads=0
        self.hits=0
        self.evictions=0
        self.parks=0
        self.restores=0

    @contextmanager
    def operation(self):
        # Inference callers retain their model until the request ends.
        # Serialize public operations even if different cache roots are used.
        with self.lock:
            yield

    def _drop(self,family):
        if family in self.entries:
            del self.entries[family]
            self.evictions+=1
            _release_memory()

    def discard(self,family,device=None):
        with self.lock:
            item=self.entries.get(family)
            matches=item is not None and (device is None or item.location==device or
                                           device=="cuda" and item.location=="parked")
            del item
            if matches:
                self._drop(family)
            else:
                _release_memory()

    def _retire_gpu(self,family):
        item=self.entries[family]
        available=host_available()
        if item.park and item.restore and available is not None and available>=item.estimated+2*GIB:
            try:
                item.park(item.value)
                item.location="parked"
                self.parks+=1
                _release_memory()
                return
            except Exception:
                pass
        del item
        self._drop(family)

    def _trim_host(self,exclude,adding,needed):
        candidates=[k for k,e in self.entries.items() if k!=exclude and e.location!="cuda"]
        for family in candidates:
            count=sum(e.location!="cuda" for e in self.entries.values())
            available=host_available()
            if count+adding<=self.max_host and (available is None or available>=needed+GIB):
                break
            self._drop(family)

    def _prepare_gpu(self,family,adding,needed):
        # The memory measurement includes other programs and non-Torch
        # allocations. Reservations are estimates, not hard guarantees.
        memory=gpu_memory()
        if memory is not None and memory[0]<needed:
            # Torch's unused allocator blocks are reclaimable by other
            # engines. Only flush them under pressure, not for every hit.
            _release_memory()
            memory=gpu_memory()
        for candidate in list(self.entries):
            count=sum(e.location=="cuda" for e in self.entries.values())
            if count+adding<=self.max_gpu and (memory is None or memory[0]>=needed):
                break
            if candidate==family or self.entries[candidate].location!="cuda":
                continue
            self._retire_gpu(candidate)
            memory=gpu_memory()
        self._trim_host(family,0,0)
        if memory is not None and memory[0]<needed:
            # Let automatic backends fall back to CPU rather than crowding
            # out other applications. Unknown memory uses normal backend OOM handling.
            raise MemoryError("Insufficient free GPU memory for the model and its working space.")

    def get(self,family,key,device,loader,*,estimated=0,workspace=0,park=None,restore=None):
        key=tuple(key)
        with self.lock:
            item=self.entries.get(family)
            # Keep a working CPU fallback until a GPU promotion succeeds.
            # Repeated low-VRAM requests must not discard and reload it.
            keep_cpu=False
            if item is not None and item.key!=key:
                keep_cpu=device=="cuda" and item.location=="cpu"
                item=None
                if not keep_cpu:
                    self._drop(family)
            if item is not None:
                if device=="cuda":
                    waking=item.location=="parked"
                    self._prepare_gpu(family,int(waking),workspace+(item.estimated if waking else 0))
                    if waking:
                        try:
                            item.restore(item.value)
                        except Exception:
                            item=None
                            self._drop(family)
                            raise
                        item.location="cuda"
                        self.restores+=1
                self.hits+=1
                self.entries.move_to_end(family)
                return item.value
            if device=="cuda":
                self._prepare_gpu(family,1,estimated+workspace)
            else:
                self._trim_host(family,1,estimated)
            value=loader()
            if keep_cpu:
                self._drop(family)
            self.entries[family]=Entry(key,value,device,int(estimated),park,restore)
            self.loads+=1
            return value

    def stats(self):
        with self.lock:
            return {"loads":self.loads,"hits":self.hits,"evictions":self.evictions,
                    "parks":self.parks,"restores":self.restores,
                    "resident":{name:e.location for name,e in self.entries.items()}}


POOL=ModelPool()
