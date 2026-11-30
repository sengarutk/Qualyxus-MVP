"""PatchCore: nearest-neighbour patch memory of good parts (no training step).

Backbones:

* CNN (``wide_resnet50_2``): the original PatchCore recipe (Roth et al., CVPR 2022) -
  layer2+layer3 features, greedy k-center coreset, Euclidean distance, max-pooled map.
* DINO ViT (``dinov2_vits14``, ``dinov2reg_vitb14``, ``dinov3_*`` ...): the AnomalyDINO
  recipe (Damm et al., WACV 2025) - L2-normalised patch tokens, cosine distance, image
  score = mean of the top 1% patch distances. Strong from very few good images.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.inference.anomaly.backbones import is_vit, shared_backbone, to_tensor_batch
from src.inference.anomaly.preprocess import MAP_SIDE
from src.inference.anomaly.base import AnomalyDetector, AnomalyResult  # noqa: F401  (re-export)

logger = logging.getLogger("QualyxusPatchCore")


def greedy_coreset(features: torch.Tensor, fraction: float, *, projection_dim: int = 128,
                   seed: int = 0, max_size: int = 30000, device: torch.device | None = None) -> torch.Tensor:
    """Indices of an approximate k-center coreset (iterative farthest-point selection)."""
    n = features.shape[0]
    k = int(min(max_size, max(1, math.ceil(n * fraction))))
    if k >= n:
        return torch.arange(n, device=features.device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if features.shape[1] > projection_dim:
        proj = torch.randn(features.shape[1], projection_dim, generator=gen).to(features.device, features.dtype)
        reduced = features @ proj
    else:
        reduced = features
    reduced = reduced.to(device or features.device)  # small enough for the GPU once projected
    selected = torch.empty(k, dtype=torch.long, device=reduced.device)
    current = int(torch.randint(n, (1,), generator=gen).item())
    min_dist = torch.full((n,), float("inf"), device=reduced.device, dtype=reduced.dtype)
    for i in range(k):
        selected[i] = current
        dist = torch.linalg.vector_norm(reduced - reduced[current], dim=1)
        min_dist = torch.minimum(min_dist, dist)
        current = int(torch.argmax(min_dist).item())
    return selected


class PatchCoreDetector(AnomalyDetector):
    kind = "patchcore"
    leave_one_out_capable = True

    def __init__(
        self,
        *,
        backbone: str = "wide_resnet50_2",
        image_size: int = 256,
        embed_dim: int = 512,
        coreset_fraction: float = 0.1,
        device: str | None = None,
        vit_layer: int | None = None,
    ):
        super().__init__(device)
        self.backbone_name = backbone
        self.vit = is_vit(backbone)
        self.image_size = int(image_size)
        self.embed_dim = int(embed_dim)
        self.coreset_fraction = float(coreset_fraction)
        self.vit_layer = vit_layer
        self.memory_bank: torch.Tensor | None = None
        self._backbone = None

    # ------------------------------------------------------------- features

    def _ensure_backbone(self):
        if self._backbone is None:
            if self.vit:
                self._backbone = shared_backbone(self.backbone_name, self.device)
                self.image_size = self._backbone.align_size(self.image_size)
                if self.vit_layer is None:
                    self.vit_layer = self._backbone.num_layers - 1
            else:
                self._backbone = shared_backbone(self.backbone_name, self.device)
        return self._backbone

    @torch.inference_mode()
    def _patch_features(self, images: Sequence[np.ndarray]) -> tuple[torch.Tensor, tuple[int, int]]:
        backbone = self._ensure_backbone()
        x = to_tensor_batch(images, self.image_size, self.device)
        if self.vit:
            tokens = backbone(x, [self.vit_layer])
            feats = F.normalize(tokens.layers[0].reshape(-1, tokens.layers[0].shape[-1]), dim=-1)
            return feats, tokens.grid
        feats, grid = backbone(x)
        feats = feats.reshape(-1, feats.shape[-1])
        feats = F.adaptive_avg_pool1d(feats.unsqueeze(1), self.embed_dim).squeeze(1)
        return feats.float(), grid

    # -------------------------------------------------------------- training

    def _train(self, images: Sequence[np.ndarray], batch_size: int = 16, seed: int = 0,
               owners: Sequence[int] | None = None, **_) -> dict[str, Any]:
        chunks, owner_chunks = [], []
        for start in range(0, len(images), batch_size):
            feats, _ = self._patch_features(images[start:start + batch_size])
            chunks.append(feats.cpu())  # the full bank is far larger than the final model
            if owners is not None:   # which training image each patch came from
                per_view = feats.shape[0] // len(images[start:start + batch_size])
                owner_chunks.append(torch.tensor(owners[start:start + batch_size]).repeat_interleave(per_view))
        bank = torch.cat(chunks, dim=0)
        owner = torch.cat(owner_chunks) if owner_chunks else None
        finite = torch.isfinite(bank).all(dim=1)
        if not bool(finite.all()):
            logger.warning("[PatchCore] Dropping %d non-finite patch features", int((~finite).sum()))
            bank = bank[finite]
            owner = owner[finite] if owner is not None else None
        idx = greedy_coreset(bank, self.coreset_fraction, seed=seed, device=self.device).to(bank.device)
        # Round to the stored fp16 precision now, so calibration sees exactly the deployed bank.
        self.memory_bank = bank[idx].half().float().contiguous().to(self.device)
        self._bank_owner = owner[idx].to(self.device) if owner is not None else None
        logger.info("[PatchCore/%s] Memory bank: %d patches (from %d) x %d dims",
                    self.backbone_name, self.memory_bank.shape[0], bank.shape[0], self.memory_bank.shape[1])
        return {"memory_bank": int(self.memory_bank.shape[0]), "backbone": self.backbone_name}

    # ------------------------------------------------------------- inference

    def score_map(self, image: np.ndarray) -> tuple[float, np.ndarray]:
        return self.score_batch([image])[0]

    def score_batch(self, images: Sequence[np.ndarray], batch_size: int = 12) -> list[tuple[float, np.ndarray]]:
        if self.memory_bank is None:
            raise RuntimeError("PatchCore detector is not fitted/loaded")
        out = []
        for start in range(0, len(images), batch_size):
            chunk = images[start:start + batch_size]
            feats, grid = self._patch_features(chunk)
            for k, part in enumerate(feats.chunk(len(chunk))):
                out.append(self._score_features(part, grid, chunk[k].shape[:2]))
        return out

    def feature_key(self) -> tuple:
        """Detectors with the same key see the same features, so their images can share a batch."""
        self._ensure_backbone()
        return (self.backbone_name, self.image_size, self.vit_layer, self.embed_dim, str(self.device))

    def _leave_one_out_scores(self, images: Sequence[np.ndarray]) -> list[float]:
        """Each training image scored against the memory without its own patches.

        Its patches were also candidates when the memory was thinned out, so leaving them out
        can only make it look less familiar: the threshold errs towards fewer false rejects.
        """
        if getattr(self, "_bank_owner", None) is None:
            raise RuntimeError("leave-one-out scores need the training run that built this memory")
        scores = []
        for i, image in enumerate(images):
            own = self._bank_owner == i
            if self.preprocessor.active:
                prepared = self.preprocessor.prepare(image)
                tiles = [v.image for v in prepared.views]
                feats, grid = self._patch_features(tiles)
                parts = [self._score_features(f, grid, t.shape[:2], exclude=own)
                         for f, t in zip(feats.chunk(len(tiles)), tiles, strict=True)]
                scores.append(self.preprocessor.combine(prepared, parts)[0])
            else:
                feats, grid = self._patch_features([image])
                scores.append(self._score_features(feats, grid, image.shape[:2], exclude=own)[0])
        self._bank_owner = None     # only for this calibration; not part of the model
        return scores

    @torch.inference_mode()
    def _score_features(self, feats: torch.Tensor, grid: tuple[int, int], shape: tuple[int, int],
                        exclude: torch.Tensor | None = None) -> tuple[float, np.ndarray]:
        h, w = grid
        best = None
        for start in range(0, self.memory_bank.shape[0], 8192):
            bank = self.memory_bank[start:start + 8192]
            if self.vit:
                d = 1.0 - feats @ bank.T  # cosine distance on unit vectors
            else:
                d = torch.cdist(feats, bank)
            if exclude is not None:
                d = d.masked_fill(exclude[start:start + 8192][None, :], float("inf"))
            chunk_min = d.min(dim=1).values
            best = chunk_min if best is None else torch.minimum(best, chunk_min)
        patch_map = best.view(1, 1, h, w)
        # Smoothing a 12 MP map costs seconds and adds nothing: it only has the patches' detail.
        k = min(1.0, MAP_SIDE / max(shape))
        size = (max(1, round(shape[0] * k)), max(1, round(shape[1] * k)))
        amap = F.interpolate(patch_map, size=size, mode="bilinear", align_corners=False)[0, 0].float().cpu().numpy()
        amap = cv2.GaussianBlur(amap, (0, 0), sigmaX=max(1.0, 4.0 * size[0] / self.image_size))
        if self.vit:
            n = max(1, int(round(0.01 * best.numel())))
            score = float(torch.topk(best, n).values.mean())
        else:
            score = float(amap.max())
        if size != tuple(shape):
            amap = cv2.resize(amap, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        return score, amap.astype(np.float32)

    # ----------------------------------------------------------- persistence

    def _state(self) -> dict[str, Any]:
        return {
            "backbone": self.backbone_name,
            "image_size": self.image_size,
            "embed_dim": self.embed_dim,
            "coreset_fraction": self.coreset_fraction,
            "vit_layer": self.vit_layer,
            "memory_bank": self.memory_bank.half().cpu(),
        }

    @classmethod
    def _from_state(cls, state: dict[str, Any], device: str | None) -> "PatchCoreDetector":
        det = cls(backbone=state["backbone"], image_size=state["image_size"], embed_dim=state["embed_dim"],
                  coreset_fraction=state["coreset_fraction"], device=device, vit_layer=state.get("vit_layer"))
        det.memory_bank = state["memory_bank"].float().to(det.device)
        return det

    @classmethod
    def load(cls, path: str | Path, *, device: str | None = None) -> "PatchCoreDetector":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format") == "qualyxus-patchcore-v1":  # legacy single-file format
            det = cls(backbone=payload["backbone"], image_size=payload["image_size"], embed_dim=payload["embed_dim"],
                      coreset_fraction=payload["coreset_fraction"], device=device)
            det.memory_bank = payload["memory_bank"].float().to(det.device)
            det.threshold = float(payload["threshold"])
            det.calibration = dict(payload.get("calibration") or {})
            return det
        if payload.get("kind") != cls.kind:
            raise ValueError(f"{path} is not a PatchCore model")
        det = cls._from_state(payload["state"], device)
        det._restore_common(payload)
        return det
