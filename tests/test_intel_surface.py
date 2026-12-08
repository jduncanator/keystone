import asyncio
import os
import struct

import numpy as np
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
    shape = (1, sum((model.input_size // s) ** 2 for s in (8, 16, 32)), 85)
    raw = np.zeros(shape, np.float32)
    reader.feed_data(blob(struct.pack("<qqq", 1234, 1920, 1080)) + blob(b"first"))
    reader.feed_data(blob(raw.tobytes()) + blob(struct.pack("<qqq", 2234, 1920, 1080)) + blob(b"next"))
    try:
        assert await surface.read(reader) == b"first"
        assert surface.pts_ms == 1234
        assert await surface.detect() == []
        assert await surface.read(reader) == b"next"
        assert os.read(surface.command_fd, 2) == b"IN"
    finally:
        surface.close()


async def test_reject_oversized_worker_message():
    reader = asyncio.StreamReader()
    reader.feed_data(struct.pack("<I", 65 << 20))
    with pytest.raises(ValueError, match="response size"):
        await IntelSurface._blob(reader, 64 << 20)
