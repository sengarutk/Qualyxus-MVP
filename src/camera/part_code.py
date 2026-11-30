"""The part's own code (DataMatrix, QR, Code 128...), read from the image that is inspected.

With a code, a part is identified by what is written on it, not by when it passed: the code
is kept with the part's verdict, in the audit trail, the exports and what goes to the MES.

    inspection:
      part_code:
        formats: [DataMatrix, QRCode, Code128]   # what to look for (fewer is faster)
        roi: [0.6, 0.0, 1.0, 0.4]                # where the code is, as fractions of the frame
        pattern: "^[A-Z0-9]{10,24}$"             # what a valid code looks like here (optional)
        reject: false                            # true: no code, an invalid or a repeated code rejects the part
    cameras:
      - id: top
        read_code: true                          # the camera that sees the code

Directly marked codes (dot-peened, laser-etched) are often low in contrast, so a failed read
is tried again on a contrast-stretched copy. zxing-cpp reads; without it, OpenCV reads QR codes.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger("QualyxusPartCode")

try:
    import zxingcpp
except ImportError:      # pragma: no cover - the requirements include it
    zxingcpp = None

DEFAULT_FORMATS = ("DataMatrix", "QRCode", "Code128")
NO_CODE, BAD_CODE, REPEATED_CODE = "no_part_code", "invalid_part_code", "repeated_part_code"


@dataclass
class CodeRead:
    text: str
    format: str
    position: tuple[int, int] | None = None    # centre in the frame


class PartCodeReader:
    def __init__(self, cfg: dict[str, Any] | None):
        cfg = cfg or {}
        self.formats = [str(f) for f in (cfg.get("formats") or DEFAULT_FORMATS)]
        roi = cfg.get("roi")
        if roi is not None and not (len(roi) == 4 and 0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
            raise ValueError("inspection.part_code.roi is [x1, y1, x2, y2] as fractions of the frame")
        self.roi = tuple(float(v) for v in roi) if roi else None
        self.pattern = re.compile(cfg["pattern"]) if cfg.get("pattern") else None
        self.reject = bool(cfg.get("reject", False))
        if zxingcpp is not None:
            unknown = [f for f in self.formats if not hasattr(zxingcpp.BarcodeFormat, f)]
            if unknown:
                raise ValueError(f"Unknown part code formats {unknown}; e.g. DataMatrix, QRCode, Code128, EAN13")
            self._zx_formats = zxingcpp.barcode_formats_from_str(",".join(self.formats))
        elif self.formats != ["QRCode"]:
            logger.warning("[PartCode] zxing-cpp is not installed: only QR codes can be read")

    def _crop(self, frame: np.ndarray) -> tuple[np.ndarray, int, int]:
        if self.roi is None:
            return frame, 0, 0
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in (self.roi[0] * w, self.roi[1] * h, self.roi[2] * w, self.roi[3] * h))
        return frame[y1:y2, x1:x2], x1, y1

    def read(self, frame: np.ndarray) -> CodeRead | None:
        crop, ox, oy = self._crop(frame)
        if crop.size == 0:
            return None
        gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        for image in (gray, cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)):
            found = self._decode(image)
            if found is not None:
                if found.position is not None:
                    found.position = (found.position[0] + ox, found.position[1] + oy)
                return found
        return None

    def _decode(self, gray: np.ndarray) -> CodeRead | None:
        if zxingcpp is not None:
            for r in zxingcpp.read_barcodes(gray, formats=self._zx_formats, try_rotate=True, try_invert=True):
                if r.valid and r.text:
                    p = r.position
                    centre = (int((p.top_left.x + p.bottom_right.x) / 2), int((p.top_left.y + p.bottom_right.y) / 2))
                    return CodeRead(r.text, str(r.format).split(".")[-1], centre)
            return None
        text, points, _ = cv2.QRCodeDetector().detectAndDecode(gray)
        if text:
            centre = tuple(int(v) for v in points.reshape(-1, 2).mean(axis=0)) if points is not None else None
            return CodeRead(text, "QRCode", centre)
        return None

    def problem(self, code: CodeRead | None) -> str | None:
        """Why this part's code cannot identify it, or None."""
        if code is None:
            return NO_CODE
        if self.pattern is not None and not self.pattern.fullmatch(code.text):
            return BAD_CODE
        return None
