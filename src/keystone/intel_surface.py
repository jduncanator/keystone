"""Control one Intel analyzer process. A sample stays pinned until the next read."""
from __future__ import annotations

import asyncio
import os
import struct

import numpy as np

from .aiport_detector import Detection, YoloxDetector
from .brand import env_var
from .config import AccelerationConfig
from .ort_runtime import forces_cpu, openvino_targets_gpu


def surface_enabled(accel: AccelerationConfig, variant: str) -> bool:
    return (
        os.getenv(env_var("ACCEL_INTEL_SURFACE"), "").lower() in {"1", "true", "yes", "on"}
        and accel.provider in {"openvino", "auto"} and openvino_targets_gpu(accel.openvino_device)
        and not forces_cpu(accel, f"aiport:{variant}")
    )


class IntelSurface:
    def __init__(self, detector: YoloxDetector):
        self.reader: asyncio.StreamReader
        self.detector = detector
        self.command_fd, self._write_fd = os.pipe()
        self._pending = False
        self.width = self.height = self.pts_ms = 0

    def close(self) -> None:
        os.close(self.command_fd)
        os.close(self._write_fd)

    @staticmethod
    async def _blob(reader: asyncio.StreamReader, limit: int) -> bytes:
        size, = struct.unpack("<I", await reader.readexactly(4))
        if not 0 < size <= limit:
            raise ValueError("Invalid Intel analyzer response size")
        return await reader.readexactly(size)

    async def read(self, reader: asyncio.StreamReader) -> bytes:
        if self._pending:
            os.write(self._write_fd, b"N")
        self._pending = True
        meta = await self._blob(reader, 24)
        self.pts_ms, self.width, self.height = struct.unpack("<qqq", meta)
        return await self._blob(reader, 64 << 20)

    async def detect(self) -> list[Detection]:
        os.write(self._write_fd, b"I")
        count = sum((self.detector.input_size // stride) ** 2 for stride in (8, 16, 32))
        size = count * 85 * 4
        async with asyncio.timeout(90):
            data = await self._blob(self.reader, size)
        output = np.frombuffer(data, dtype="<f4").reshape(1, count, 85)
        return await asyncio.to_thread(self.detector.decode_predictions, output, self.width, self.height)
