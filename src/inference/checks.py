"""Rule checks beside the AI: presence, count, position, measurement and match.

The good-parts model finds anything unusual; these check what the drawing says, with limits a
quality engineer sets and can defend in an audit. Each is configured per product (and camera
view), and any failed check rejects the part, named after the check.

    inspection:
      checks:
        bracket-top:                          # the model recipe: product, or product-view
          mm_per_px: 0.05                     # scale; without it lengths are in pixels
          reference_pose: [640, 480, 0]       # part centre x, y and angle when the areas were drawn:
                                              # each image is turned and shifted to it first
          rules:
            - {name: clip_present, type: presence, roi: [0.10, 0.20, 0.20, 0.35], polarity: dark}
            - {name: holes, type: count, roi: [0.3, 0.3, 0.7, 0.7], polarity: dark, min: 4, max: 4, min_area: 30}
            - {name: seated, type: position, tolerance: 1.5, angle_tolerance: 2}
            - {name: tab_width, type: measure, roi: [0.45, 0.10, 0.55, 0.20], direction: horizontal, min: 9.8, max: 10.2}
            - {name: label, type: match, roi: [0.6, 0.6, 0.9, 0.8], template: data/checks/label.png, min: 0.9}

``roi`` is [x1, y1, x2, y2] as fractions of the frame. ``match`` compares shapes: it finds a
missing or wrong label, but text that differs in a character or two scores close (0.82 for
"LOT 42" against "LOT 99"), so checking printed text needs reading it (OCR), which is not here.
Try them on an image while setting up:

    python -m src.inference.checks --config config.yaml --recipe bracket-top --image part.png
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

TYPES = ("presence", "count", "position", "measure", "match")


@dataclass
class CheckResult:
    name: str
    type: str
    ok: bool
    value: float | None
    unit: str
    low: float | None = None
    high: float | None = None
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _num(spec: dict[str, Any], key: str) -> float | None:
    return None if spec.get(key) is None else float(spec[key])


class RuleChecks:
    def __init__(self, cfg: dict[str, Any], *, base_dir: str | Path = "."):
        self.mm_per_px = _num(cfg, "mm_per_px")
        pose = cfg.get("reference_pose")
        if pose is not None and len(pose) != 3:
            raise ValueError("reference_pose is [x, y, angle] of the part when the areas were drawn")
        self.reference_pose = tuple(float(v) for v in pose) if pose else None
        self.unit = "mm" if self.mm_per_px else "px"
        self.rules: list[dict[str, Any]] = []
        self._templates: dict[str, np.ndarray] = {}
        names = set()
        for spec in cfg.get("rules") or []:
            name, kind = str(spec.get("name") or ""), spec.get("type")
            if not name or name in names:
                raise ValueError(f"every check needs its own name (got {name!r})")
            names.add(name)
            if kind not in TYPES:
                raise ValueError(f"check {name}: type must be one of {', '.join(TYPES)}")
            if kind != "position":
                roi = spec.get("roi")
                if not (roi and len(roi) == 4 and 0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
                    raise ValueError(f"check {name}: roi is [x1, y1, x2, y2] as fractions of the frame")
            if spec.get("polarity", "dark") not in ("dark", "light"):
                raise ValueError(f"check {name}: polarity is dark or light")
            if kind == "measure" and spec.get("direction", "horizontal") not in ("horizontal", "vertical"):
                raise ValueError(f"check {name}: direction is horizontal or vertical")
            if kind == "position" and self.reference_pose is None:
                raise ValueError(f"check {name}: a position check needs reference_pose")
            if kind == "match":
                path = Path(base_dir) / str(spec.get("template") or "")
                template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if template is None:
                    raise ValueError(f"check {name}: template {path} cannot be read")
                self._templates[name] = template
            self.rules.append(dict(spec))

    # ------------------------------------------------------------ helpers
    def _length(self, px: float) -> float:
        return px * self.mm_per_px if self.mm_per_px else px

    def _area(self, px: float) -> float:
        return px * self.mm_per_px ** 2 if self.mm_per_px else px

    @staticmethod
    def _crop(gray: np.ndarray, roi) -> np.ndarray:
        h, w = gray.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in (roi[0] * w, roi[1] * h, roi[2] * w, roi[3] * h))
        return gray[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]

    @staticmethod
    def _mask(gray: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
        dark = spec.get("polarity", "dark") == "dark"
        if spec.get("threshold") is not None:
            t = float(spec["threshold"])
            return ((gray < t) if dark else (gray > t)).astype(np.uint8)
        mode = cv2.THRESH_BINARY_INV if dark else cv2.THRESH_BINARY
        return (cv2.threshold(gray, 0, 1, mode + cv2.THRESH_OTSU)[1]).astype(np.uint8)

    def align(self, frame: np.ndarray, pose) -> np.ndarray:
        """The frame turned and shifted so the part sits as it did when the areas were drawn."""
        if self.reference_pose is None or pose is None:
            return frame
        rx, ry, ra = self.reference_pose
        x, y, a = pose
        m = cv2.getRotationMatrix2D((x, y), a - ra, 1.0)
        m[:, 2] += (rx - x, ry - y)
        return cv2.warpAffine(frame, m, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REPLICATE)

    # ------------------------------------------------------------ run
    def run(self, frame: np.ndarray, pose=None) -> list[CheckResult]:
        if not self.rules:
            return []
        if pose is None and self.reference_pose is not None:
            from src.camera.part_inspection import part_pose
            pose = part_pose(frame)
            if pose is None:
                return [CheckResult(r["name"], r["type"], False, None, "", detail="part not found") for r in self.rules]
        aligned = self.align(frame, pose)
        gray = aligned if aligned.ndim == 2 else cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        return [getattr(self, f"_{r['type']}")(gray, r, pose) for r in self.rules]

    def _presence(self, gray, spec, _pose) -> CheckResult:
        share = float(self._mask(self._crop(gray, spec["roi"]), spec).mean())
        expect = spec.get("expect", "present")
        least = float(spec.get("min_fraction", 0.02))
        ok = share >= least if expect == "present" else share < least
        return CheckResult(spec["name"], "presence", ok, share, "share", least if expect == "present" else None,
                           None if expect == "present" else least, f"expected {expect}")

    def _count(self, gray, spec, _pose) -> CheckResult:
        mask = self._mask(self._crop(gray, spec["roi"]), spec)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        low_area, high_area = _num(spec, "min_area") or 0.0, _num(spec, "max_area")
        areas = [self._area(float(a)) for a in stats[1:, cv2.CC_STAT_AREA]]
        count = sum(1 for a in areas if a >= low_area and (high_area is None or a <= high_area))
        low, high = _num(spec, "min"), _num(spec, "max")
        ok = (low is None or count >= low) and (high is None or count <= high)
        return CheckResult(spec["name"], "count", ok, float(count), "", low, high)

    def _position(self, _gray, spec, pose) -> CheckResult:
        rx, ry, ra = self.reference_pose
        x, y, a = pose
        offset = self._length(math.hypot(x - rx, y - ry))
        turn = abs((a - ra + 90.0) % 180.0 - 90.0)
        tolerance, angle_tolerance = float(spec.get("tolerance", 1.0)), float(spec.get("angle_tolerance", 2.0))
        ok = offset <= tolerance and turn <= angle_tolerance
        return CheckResult(spec["name"], "position", ok, offset, self.unit, None, tolerance,
                           f"turned {turn:.1f} degrees (limit {angle_tolerance:g})")

    def _measure(self, gray, spec, _pose) -> CheckResult:
        """Caliper: the distance between the first and last strong edge across the area."""
        crop = self._crop(gray, spec["roi"]).astype(np.float32)
        profile = crop.mean(axis=0 if spec.get("direction", "horizontal") == "horizontal" else 1)
        grad = np.abs(np.diff(cv2.GaussianBlur(profile.reshape(1, -1), (1, 5), 0).ravel()))
        contrast = float(spec.get("edge_contrast", max(8.0, 0.35 * float(grad.max(initial=0.0)))))
        edges = np.flatnonzero(grad >= contrast)
        low, high = _num(spec, "min"), _num(spec, "max")
        if edges.size < 2 or edges[-1] - edges[0] < 2:
            return CheckResult(spec["name"], "measure", False, None, self.unit, low, high, "edges not found")
        width = self._length(float(edges[-1] - edges[0]))
        ok = (low is None or width >= low) and (high is None or width <= high)
        return CheckResult(spec["name"], "measure", ok, width, self.unit, low, high)

    def _match(self, gray, spec, _pose) -> CheckResult:
        region, template = self._crop(gray, spec["roi"]), self._templates[spec["name"]]
        if region.shape[0] < template.shape[0] or region.shape[1] < template.shape[1]:
            template = cv2.resize(template, (min(template.shape[1], region.shape[1]), min(template.shape[0], region.shape[0])))
        score = float(cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED).max())
        least = float(spec.get("min", 0.9))
        return CheckResult(spec["name"], "match", score >= least, score, "score", least, None)


def checks_for(inspection_cfg: dict[str, Any], recipe: str, *, base_dir: str | Path = ".") -> RuleChecks | None:
    spec = (inspection_cfg.get("checks") or {}).get(recipe)
    return RuleChecks(spec, base_dir=base_dir) if spec and spec.get("rules") else None


def main(argv=None) -> int:
    from src.config.config import Config

    parser = argparse.ArgumentParser(description="Try a product's rule checks on an image")
    parser.add_argument("--recipe", required=True, help="product, or product-view")
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--cut-template", nargs=5, metavar=("X1", "Y1", "X2", "Y2", "OUT"),
                        help="Save this area of the image (fractions) as a match template")
    args = parser.parse_args(argv)
    image = cv2.imread(args.image)
    if image is None:
        parser.error(f"cannot read {args.image}")
    if args.cut_template:
        roi, out = [float(v) for v in args.cut_template[:4]], args.cut_template[4]
        cv2.imwrite(out, RuleChecks._crop(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), roi))
        print(f"saved {out}")
        return 0
    cfg = Config.load(config_path=args.config).raw if args.config else Config.load().raw
    checks = checks_for(cfg.get("inspection") or {}, args.recipe)
    if checks is None:
        parser.error(f"no checks for {args.recipe} in inspection.checks")
    for result in checks.run(image):
        print(json.dumps(result.as_dict()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
