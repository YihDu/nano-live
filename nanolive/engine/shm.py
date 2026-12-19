"""Zero-pickle POSIX /dev/shm tensor relay with leak-free weakref lifecycle."""

from __future__ import annotations

import atexit
from dataclasses import dataclass
from multiprocessing import shared_memory
import threading
import uuid
import weakref

import torch

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "uint8": torch.uint8,
}


@dataclass(frozen=True)
class ShmHandle:
    """Zero-pickle metadata descriptor passed across control queues."""

    name: str
    shape: tuple[int, ...]
    dtype_name: str
    nbytes: int


def _cleanup_weak(ref: weakref.ReferenceType[SharedMemoryRelay]) -> None:
    relay = ref()
    if relay is not None:
        relay.cleanup_all()


class SharedMemoryRelay:
    """Zero-pickle POSIX ``/dev/shm`` tensor relay with deterministic leak-free cleanup."""

    def __init__(self, prefix: str = "nanolive") -> None:
        self._prefix = f"{prefix}_{uuid.uuid4().hex[:8]}"
        self._lock = threading.Lock()
        self._live: dict[str, shared_memory.SharedMemory] = {}
        self._seq = 0
        self._closed = False
        self._atexit_cb = lambda ref=weakref.ref(self): _cleanup_weak(ref)
        atexit.register(self._atexit_cb)

    def put(self, tensor: torch.Tensor) -> ShmHandle:
        cpu_t = tensor.detach().to(device="cpu").contiguous()
        dtype_name = str(cpu_t.dtype).replace("torch.", "")
        if dtype_name not in _DTYPE_MAP:
            raise ValueError(f"Unsupported SHM tensor dtype: {cpu_t.dtype}")
        raw_bytes = cpu_t.view(torch.uint8).reshape(-1)
        nbytes = int(raw_bytes.numel())

        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot put into a closed SharedMemoryRelay")
            name = f"{self._prefix}_{self._seq}"
            self._seq += 1

        shm = shared_memory.SharedMemory(name=name, create=True, size=max(1, nbytes))
        try:
            if nbytes > 0:
                dst = torch.frombuffer(shm.buf, dtype=torch.uint8, count=nbytes)
                dst.copy_(raw_bytes)
            with self._lock:
                if self._closed:
                    raise RuntimeError("SharedMemoryRelay closed during put()")
                self._live[name] = shm
        except BaseException:
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            raise
        return ShmHandle(name=name, shape=tuple(cpu_t.shape), dtype_name=dtype_name, nbytes=nbytes)

    def get(
        self, handle: ShmHandle, *, device: torch.device | str = "cpu", unlink: bool = True
    ) -> torch.Tensor:
        dtype = _DTYPE_MAP[handle.dtype_name]
        with self._lock:
            shm = self._live.pop(handle.name, None)
        opened_locally = shm is None
        if shm is None:
            shm = shared_memory.SharedMemory(name=handle.name, create=False)
        try:
            if handle.nbytes == 0:
                out = torch.empty(handle.shape, dtype=dtype)
            else:
                buf_u8 = torch.frombuffer(shm.buf, dtype=torch.uint8, count=handle.nbytes)
                out = buf_u8.view(dtype).reshape(handle.shape).clone()
        finally:
            if unlink:
                shm.close()
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
            elif opened_locally:
                shm.close()
            else:
                with self._lock:
                    if self._closed:
                        shm.close()
                        try:
                            shm.unlink()
                        except FileNotFoundError:
                            pass
                    else:
                        self._live[handle.name] = shm
        return out.to(device=device)

    @property
    def live_count(self) -> int:
        with self._lock:
            return len(self._live)

    def cleanup_all(self) -> None:
        atexit.unregister(self._atexit_cb)
        with self._lock:
            self._closed = True
            items = list(self._live.items())
            self._live.clear()
        for _, shm in items:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
