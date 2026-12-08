"""Images retained by a smart track when its analyzer owns the decoded surface."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from PIL import Image

from .face import square_region

type Box = tuple[float, float, float, float]
type Region = tuple[int, int, int, int, int, int]


@dataclass(eq=False)
class SurfaceSnapshot:
    preview: Image.Image
    width: int
    height: int
    max_width: int
    regions: dict[Box | None, Region] = field(default_factory=dict)
    images: dict[Box | None, bytes] = field(default_factory=dict)
    pending: list[tuple[str, Box | None]] = field(default_factory=list)
    valid: bool = True

    def __bool__(self) -> bool:
        return self.valid

    def remember(self, box: Box) -> None:
        if box in self.regions:
            return
        w, h = self.width, self.height
        x1, y1, x2, y2 = box
        x, y, side = square_region(w, h, (x1*w, y1*h, x2*w, y2*h), 1.3, 0)
        side = min(w & ~1, h & ~1, max(2, (side + 1) & ~1))
        x = min(x, w - side)
        y = min(y, h - side)
        size = min(512, side)
        self.regions[box] = (x & ~1, y & ~1, side, side, size, size)
        self.regions[None] = full_region(w, h, self.max_width)

    def publish(self, name: str, box: Box | None, put: Callable[[str, bytes], None]) -> tuple[int, int]:
        if box in self.images:
            put(name, self.images[box])
        else:
            # The track can close on the same sample that sets its best frame.
            self.pending.append((name, box))
        return self.regions[box][-2:]

    async def capture(self, encode: Callable[[Region], Awaitable[bytes]], put: Callable[[str, bytes], None]) -> None:
        try:
            for box, region in self.regions.items():
                self.images[box] = await encode(region)
            for name, box in self.pending:
                put(name, self.images[box])
        except BaseException:
            self.valid = False
            raise
        finally:
            self.pending.clear()


def full_region(w: int, h: int, max_width: int) -> Region:
    width = min(w, max_width) & ~1
    height = max(2, round(h * width / w / 2) * 2)
    return (0, 0, w, h, width, height)


def best_frame(frame: bytes | SurfaceSnapshot, box: Box) -> bytes | SurfaceSnapshot:
    if isinstance(frame, SurfaceSnapshot):
        frame.remember(box)
    return frame
