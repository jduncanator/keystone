import asyncio
import os
import struct

import pytest

from keystone.aiport_detector import YoloxDetector
from keystone.intel_surface import IntelSurface


def blob(data):
    return struct.pack("<I", len(data)) + data


def detector(tmp_path):
    return YoloxDetector(model_dir=tmp_path)


async def test_surface_sample_stays_current_through_inference(tmp_path):
    model = detector(tmp_path)
    surface = IntelSurface(model)
    reader = surface.reader = asyncio.StreamReader()
    reader.feed_data(blob(struct.pack("<qqq", 1234, 1920, 1080)) + blob(bytes(160*90*3)))
    reader.feed_data(blob(b"") + blob(struct.pack("<qqq", 2234, 1920, 1080)) + blob(bytes(160*90*3)))
    try:
        assert (await surface.read(reader)).size == (160, 90)
        assert surface.pts_ms == 1234
        assert await surface.detect() == []
        assert (await surface.read(reader)).size == (160, 90)
        assert surface.pts_ms == 2234
        assert os.read(surface.command_fd, 2) == b"IN"
    finally:
        surface.close()


async def test_compact_detections_keep_protect_coordinates_and_vehicle_type(tmp_path):
    surface = IntelSurface(detector(tmp_path))
    surface.width, surface.height = 1920, 1080
    surface.reader = asyncio.StreamReader()
    surface.reader.feed_data(blob(struct.pack("<5fi", 816, 504, 1200, 696, 0.765, 2)))
    try:
        (detection,) = await surface.detect()
        assert detection.object_type == "vehicle"
        assert detection.vehicle_type == "car"
        assert detection.box_1000 == (425, 467, 200, 178)
        assert detection.confidence == pytest.approx(0.765)
    finally:
        surface.close()


async def test_reject_oversized_worker_message():
    reader = asyncio.StreamReader()
    reader.feed_data(struct.pack("<I", 65 << 20))
    with pytest.raises(ValueError, match="response size"):
        await IntelSurface._blob(reader, 64 << 20)


async def test_capture_best_frame_once_and_publish_before_or_after_capture():
    from PIL import Image

    from keystone.aiport_snapshots import SurfaceSnapshot

    sample = SurfaceSnapshot(Image.new("RGB", (160, 90)), 1920, 1080, 960)
    box = (0.9, 0.75, 1.0, 1.0)
    sample.remember(box)
    sample.remember(box)
    cache = {}
    assert sample.publish("crop", box, cache.__setitem__) == (352, 352)
    requests = []

    async def encode(region):
        requests.append(region)
        return bytes([len(requests)])

    await sample.capture(encode, cache.__setitem__)
    assert requests == [(1568, 728, 352, 352, 352, 352), (0, 0, 1920, 1080, 960, 540)]
    assert sample.publish("scene", None, cache.__setitem__) == (960, 540)
    assert cache == {"crop": b"\x01", "scene": b"\x02"}


async def test_idle_frame_requests_no_snapshots():
    from unittest.mock import AsyncMock, Mock

    from PIL import Image

    from keystone.aiport_snapshots import SurfaceSnapshot

    sample = SurfaceSnapshot(Image.new("RGB", (160, 90)), 1920, 1080, 960)
    encode = AsyncMock()
    await sample.capture(encode, Mock())
    encode.assert_not_awaited()


async def test_hardware_decode_infer_and_region_encode(tmp_path):
    """Opt-in end-to-end check on an Intel host with a local yolox_m.onnx."""
    import shutil
    import subprocess
    from io import BytesIO
    from pathlib import Path

    from PIL import Image

    model_path = os.environ.get("KEYSTONE_TEST_INTEL_MODEL")
    if not model_path:
        pytest.skip("set KEYSTONE_TEST_INTEL_MODEL to the local yolox_m.onnx to run the GPU check")
    worker = shutil.which("keystone-intel-worker")
    assert worker and Path(model_path).is_file()
    clip = tmp_path / "sample.flv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=640x360:r=5",
                    "-vf", "drawbox=x=320:y=0:w=320:h=360:color=red:t=fill", "-t", "2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "0", str(clip)], check=True)
    surface = IntelSurface(YoloxDetector(model_dir=tmp_path, variant="yolox_m"))
    try:
        with clip.open("rb") as source:
            proc = await asyncio.create_subprocess_exec(
                *surface.worker_args(os.getenv("KEYSTONE_TEST_VA_DEVICE", "/dev/dri/renderD128"), 1,
                                     model_path=model_path),
                pass_fds=(surface.command_fd,), stdin=source,
                stdout=asyncio.subprocess.PIPE,
            )
        try:
            async with asyncio.timeout(120):
                surface.reader = proc.stdout
                await surface.read(proc.stdout)
                await surface.detect()
                for x, channel in [(0, 2), (320, 0)]:
                    jpeg = await surface.jpeg((x, 0, 320, 320, 128, 128))
                    with Image.open(BytesIO(jpeg)) as image:
                        assert image.size == (128, 128)
                        pixel = image.convert("RGB").getpixel((64, 64))
                        assert pixel[channel] > 180 and pixel[2-channel] < 70
        finally:
            if proc.returncode is None:
                proc.terminate()
            await proc.wait()
    finally:
        surface.close()
