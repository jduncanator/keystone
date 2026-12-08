"""Control one Intel analyzer process. A sample stays pinned until the next read."""
from __future__ import annotations

import asyncio
import os
import struct

from PIL import Image

from .aiport_detector import Detection, YoloxDetector, yolox_class_groups, yolox_detection
from .aiport_snapshots import Region, full_region
from .brand import env_var
from .config import AccelerationConfig
from .ort_runtime import forces_cpu, openvino_targets_gpu


def surface_enabled(accel: AccelerationConfig, variant: str) -> bool:
    return (
        os.getenv(env_var("ACCEL_INTEL_SURFACE"), "").lower() in {"1", "true", "yes", "on"}
        and accel.provider in {"openvino", "auto"} and openvino_targets_gpu(accel.openvino_device)
        and not forces_cpu(accel, f"aiport:{variant}")
    )


_DETECTION_RECORD = struct.Struct("<5fi")


class IntelSurface:
    def __init__(self, detector: YoloxDetector):
        self.reader: asyncio.StreamReader
        self.detector = detector
        self.command_fd, self._write_fd = os.pipe()
        self.live_request: asyncio.Future[bytes | None] | None = None
        self.preview: Image.Image
        self._full_images: dict[int, bytes] = {}
        self._pending = False
        self.width = self.height = self.pts_ms = 0

    def close(self) -> None:
        if self.live_request and not self.live_request.done():
            self.live_request.set_result(None)
        os.close(self.command_fd)
        os.close(self._write_fd)

    @staticmethod
    async def _blob(reader: asyncio.StreamReader, limit: int, *, allow_empty: bool = False) -> bytes:
        size, = struct.unpack("<I", await reader.readexactly(4))
        if size > limit or (size == 0 and not allow_empty):
            raise ValueError("Invalid Intel analyzer response size")
        return await reader.readexactly(size)

    async def read(self, reader: asyncio.StreamReader) -> Image.Image:
        self._full_images.clear()
        if self._pending:
            os.write(self._write_fd, b"N")
        self._pending = True
        meta = await self._blob(reader, 24)
        self.pts_ms, self.width, self.height = struct.unpack("<qqq", meta)
        rgb = await self._blob(reader, 160 * 90 * 3)
        self.preview = Image.frombytes("RGB", (160, 90), rgb)
        if self.live_request and not self.live_request.done():
            jpeg = await self.full_image(self.width)
            if not self.live_request.done():
                self.live_request.set_result(jpeg)
        return self.preview

    async def live_snapshot(self) -> bytes | None:
        if self.live_request is None or self.live_request.done():
            self.live_request = asyncio.get_running_loop().create_future()
        try:
            return await asyncio.wait_for(asyncio.shield(self.live_request), 5)
        except TimeoutError:
            return None

    async def full_image(self, width: int) -> bytes:
        width = min(width, self.width)
        if width not in self._full_images:
            self._full_images[width] = await self.jpeg(full_region(self.width, self.height, width))
        return self._full_images[width]

    async def jpeg(self, region: Region) -> bytes:
        os.write(self._write_fd, struct.pack("<c6i", b"J", *region))
        async with asyncio.timeout(10):
            return await self._blob(self.reader, 64 << 20)

    def worker_args(self, vaapi_device: str, fps: float, *, model_path: str | None = None) -> list[str]:
        detector = self.detector
        return [
            "keystone-intel-worker", vaapi_device, model_path or str(detector.model_path),
            str(detector.input_size), str(fps), str(self.command_fd),
            str(detector.confidence_threshold), str(detector.nms_threshold), yolox_class_groups(),
        ]

    async def detect(self) -> list[Detection]:
        os.write(self._write_fd, b"I")
        count = sum((self.detector.input_size // stride) ** 2 for stride in (8, 16, 32))
        async with asyncio.timeout(90):
            data = await self._blob(self.reader, count * _DETECTION_RECORD.size, allow_empty=True)
        return [
            yolox_detection(class_id, score, (x1, y1, x2, y2), self.width, self.height)
            for x1, y1, x2, y2, score, class_id in _DETECTION_RECORD.iter_unpack(data)
        ]
