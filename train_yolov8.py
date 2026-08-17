#!/usr/bin/env python3
"""Train YOLOv8 with time-of-day-aware photometric transforms.

The script intentionally bypasses Ultralytics' dataset/augmentation pipeline.
Only letterboxing and transforms explicitly listed in the Hydra configuration
are applied.  Evaluation uses COCO-style TorchMetrics and reports every metric
for all, day, and night images.
"""

from __future__ import annotations

import csv
import importlib
import logging
import math
import os
import random
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlparse

import hydra
import numpy as np
import torch
import yaml
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

LOGGER = logging.getLogger("yolov8_day_night")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TIME_ALIASES = {
    "day": "day",
    "daytime": "day",
    "night": "night",
    "nighttime": "night",
}
SCOPES = ("all", "day", "night")


@dataclass(frozen=True)
class DatasetBundle:
    """Resolved local dataset metadata."""

    yaml_path: Path
    root: Path
    timeofday_csv: Path
    names: dict[int, str]
    split_images: dict[str, list[Path]]


@dataclass(frozen=True)
class ImageRecord:
    """One image, its YOLO label file, and its normalized time-of-day group."""

    image_path: Path
    label_path: Path
    timeofday: str


@dataclass
class ConditionalTransform:
    """A geometry-preserving transform with time/split routing rules."""

    name: str
    transform: Callable[[Any], Any]
    apply_to: frozenset[str]
    splits: frozenset[str]
    probability: float
    input_format: str
    call_style: str
    uses_cuda: bool = False

    def applies(self, timeofday: str, split: str) -> bool:
        return timeofday in self.apply_to and split in self.splits


class TransformPipeline:
    """Apply only explicitly configured, geometry-preserving transforms."""

    def __init__(self, rules: Sequence[ConditionalTransform]) -> None:
        self.rules = list(rules)
        self.uses_cuda = any(rule.uses_cuda for rule in self.rules)

    def __call__(self, image: np.ndarray, timeofday: str, split: str) -> np.ndarray:
        current = _to_rgb_uint8(image)
        original_shape = current.shape

        for rule in self.rules:
            if not rule.applies(timeofday, split):
                continue
            if rule.probability < 1.0 and random.random() >= rule.probability:
                continue

            if rule.input_format == "pil":
                transform_input: Any = Image.fromarray(current)
            elif rule.input_format == "numpy":
                transform_input = current
            elif rule.input_format == "tensor":
                transform_input = (
                    torch.from_numpy(np.ascontiguousarray(current))
                    .permute(2, 0, 1)
                    .float()
                    .div_(255.0)
                )
            else:
                raise ValueError(
                    f"Transform {rule.name!r}: unsupported input_format={rule.input_format!r}."
                )

            if rule.call_style == "positional":
                transformed = rule.transform(transform_input)
            elif rule.call_style == "albumentations":
                transformed = rule.transform(image=np.asarray(transform_input))
                if not isinstance(transformed, Mapping) or "image" not in transformed:
                    raise TypeError(
                        f"Transform {rule.name!r} must return a mapping containing 'image'."
                    )
                transformed = transformed["image"]
            else:
                raise ValueError(
                    f"Transform {rule.name!r}: unsupported call_style={rule.call_style!r}."
                )

            current = _to_rgb_uint8(transformed)
            if current.shape != original_shape:
                raise ValueError(
                    f"Transform {rule.name!r} changed image geometry from "
                    f"{original_shape} to {current.shape}. This pipeline accepts only "
                    "photometric/geometry-preserving transforms."
                )

        return current


class TimeOfDayIndex:
    """Resolve CSV paths robustly without silently guessing ambiguous basenames."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self.exact: dict[str, str] = {}
        basename_values: dict[str, set[str]] = defaultdict(set)

        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"Empty CSV file: {csv_path}")
            normalized_fields = {field.strip().lower(): field for field in reader.fieldnames}
            if "image" not in normalized_fields or "timeofday" not in normalized_fields:
                raise ValueError(
                    f"{csv_path} must contain columns 'image' and 'timeofday'; "
                    f"got {reader.fieldnames}."
                )
            image_column = normalized_fields["image"]
            time_column = normalized_fields["timeofday"]

            for row_number, row in enumerate(reader, start=2):
                raw_image = (row.get(image_column) or "").strip()
                raw_time = (row.get(time_column) or "").strip().lower()
                if not raw_image:
                    raise ValueError(f"{csv_path}:{row_number}: empty image path.")
                if raw_time not in TIME_ALIASES:
                    raise ValueError(
                        f"{csv_path}:{row_number}: unsupported timeofday={raw_time!r}; "
                        "expected day/daytime/night/nighttime."
                    )
                timeofday = TIME_ALIASES[raw_time]
                key = _normalize_relpath(raw_image)
                previous = self.exact.get(key)
                if previous is not None and previous != timeofday:
                    raise ValueError(
                        f"Conflicting timeofday values for {raw_image!r} in {csv_path}."
                    )
                self.exact[key] = timeofday
                basename_values[PurePosixPath(key).name].add(timeofday)

                if key.startswith("images/"):
                    without_images = key.removeprefix("images/")
                    previous = self.exact.get(without_images)
                    if previous is not None and previous != timeofday:
                        raise ValueError(
                            f"Conflicting normalized path {without_images!r} in {csv_path}."
                        )
                    self.exact[without_images] = timeofday

        self.basename: dict[str, str] = {
            key: next(iter(values)) for key, values in basename_values.items() if len(values) == 1
        }

    def resolve(self, image_path: Path, dataset_root: Path) -> str:
        candidates: list[str] = []
        try:
            relative = image_path.resolve().relative_to(dataset_root.resolve()).as_posix()
            candidates.append(_normalize_relpath(relative))
        except ValueError:
            pass

        normalized_absolute = _normalize_relpath(image_path.as_posix())
        candidates.append(normalized_absolute)
        for candidate in tuple(candidates):
            if candidate.startswith("images/"):
                candidates.append(candidate.removeprefix("images/"))
            marker = "/images/"
            if marker in candidate:
                candidates.append(candidate.split(marker, maxsplit=1)[1])

        for candidate in candidates:
            if candidate in self.exact:
                return self.exact[candidate]

        basename = image_path.name
        if basename in self.basename:
            return self.basename[basename]

        raise KeyError(
            f"No unambiguous timeofday entry for image {image_path} in {self.csv_path}."
        )


class YoloTimeOfDayDataset(Dataset[dict[str, Any]]):
    """Read YOLO labels and apply explicit conditional transforms plus letterbox."""

    def __init__(
        self,
        image_paths: Sequence[Path],
        dataset_root: Path,
        time_index: TimeOfDayIndex,
        split: str,
        image_size: int,
        num_classes: int,
        transforms: TransformPipeline,
        allow_missing_labels: bool,
    ) -> None:
        self.split = split
        self.image_size = int(image_size)
        self.num_classes = int(num_classes)
        self.transforms = transforms
        self.allow_missing_labels = bool(allow_missing_labels)
        self.records: list[ImageRecord] = []

        for image_path in image_paths:
            label_path = _image_to_label_path(image_path)
            if not label_path.is_file() and not self.allow_missing_labels:
                raise FileNotFoundError(
                    f"Missing label for {image_path}: expected {label_path}."
                )
            self.records.append(
                ImageRecord(
                    image_path=image_path,
                    label_path=label_path,
                    timeofday=time_index.resolve(image_path, dataset_root),
                )
            )

        counts = {scope: sum(record.timeofday == scope for record in self.records) for scope in ("day", "night")}
        LOGGER.info(
            "Split %s: %d images (day=%d, night=%d)",
            split,
            len(self.records),
            counts["day"],
            counts["night"],
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        with Image.open(record.image_path) as image_file:
            image = np.asarray(image_file.convert("RGB"), dtype=np.uint8)
        original_height, original_width = image.shape[:2]

        classes, normalized_xywh = _read_yolo_labels(
            record.label_path,
            num_classes=self.num_classes,
            allow_missing=self.allow_missing_labels,
        )
        original_boxes = _normalized_xywh_to_xyxy(
            normalized_xywh,
            width=original_width,
            height=original_height,
        )

        image = self.transforms(image, record.timeofday, self.split)
        letterboxed, train_boxes, geometry = _letterbox(
            image=image,
            original_boxes=original_boxes,
            size=self.image_size,
        )

        image_tensor = (
            torch.from_numpy(np.ascontiguousarray(letterboxed.transpose(2, 0, 1)))
            .float()
            .div_(255.0)
        )
        class_tensor = torch.from_numpy(classes.astype(np.float32, copy=False)).view(-1, 1)
        train_box_tensor = torch.from_numpy(train_boxes.astype(np.float32, copy=False))
        target_boxes = torch.from_numpy(original_boxes.astype(np.float32, copy=False))
        target_labels = torch.from_numpy(classes.astype(np.int64, copy=False))
        target_area = (
            (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=0)
            * (target_boxes[:, 3] - target_boxes[:, 1]).clamp(min=0)
        )

        return {
            "img": image_tensor,
            "bboxes": train_box_tensor,
            "cls": class_tensor,
            "timeofday": record.timeofday,
            "im_file": str(record.image_path),
            "geometry": geometry,
            "target": {
                "boxes": target_boxes,
                "labels": target_labels,
                "area": target_area,
                "iscrowd": torch.zeros_like(target_labels),
            },
        }


class LossAccumulator:
    """Per-image mean of YOLO's batch-aggregated loss components."""

    def __init__(self) -> None:
        self.sums: dict[str, float] = defaultdict(float)
        self.samples = 0

    def update(self, loss_items: Mapping[str, Tensor], sample_count: int) -> None:
        self.samples += int(sample_count)
        for name, value in loss_items.items():
            self.sums[name] += float(value.detach().float().cpu().item())

    def compute(self) -> dict[str, float]:
        if self.samples == 0:
            return {"loss": -1.0}
        components = {name: value / self.samples for name, value in self.sums.items()}
        components["loss"] = sum(components.values())
        return components


class CometLogger:
    """Small adapter so training code also works with logging disabled."""

    def __init__(self, experiment: Any | None) -> None:
        self.experiment = experiment

    def log_parameters(self, parameters: Mapping[str, Any]) -> None:
        if self.experiment is not None:
            self.experiment.log_parameters(_flatten_mapping(parameters))

    def log_metrics(
        self,
        metrics: Mapping[str, float],
        *,
        step: int | None = None,
        epoch: int | None = None,
    ) -> None:
        if self.experiment is not None:
            clean = {name: float(value) for name, value in metrics.items() if value is not None}
            self.experiment.log_metrics(clean, step=step, epoch=epoch)

    def log_asset(self, path: Path) -> None:
        if self.experiment is not None:
            self.experiment.log_asset(str(path))

    def log_model(self, name: str, path: Path) -> None:
        if self.experiment is not None:
            self.experiment.log_model(name, str(path))

    def end(self) -> None:
        if self.experiment is not None:
            self.experiment.end()


def _normalize_relpath(value: str) -> str:
    value = value.strip().replace("\\", "/")
    value = re.sub(r"^\./", "", value)
    value = re.sub(r"/+", "/", value)
    return value.lstrip("/")


def _to_rgb_uint8(image: Any) -> np.ndarray:
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"))
    elif isinstance(image, Tensor):
        tensor = image.detach().float().cpu()
        if tensor.ndim != 3:
            raise ValueError(f"Expected a 3D image tensor, got shape={tuple(tensor.shape)}.")
        if tensor.shape[0] in (3, 4):
            tensor = tensor[:3].permute(1, 2, 0)
        elif tensor.shape[-1] in (3, 4):
            tensor = tensor[..., :3]
        else:
            raise ValueError(f"Cannot infer channels for tensor shape={tuple(tensor.shape)}.")
        if tensor.numel() and tensor.max().item() <= 1.0:
            tensor = tensor * 255.0
        array = tensor.clamp(0, 255).round().byte().numpy()
    elif isinstance(image, np.ndarray):
        array = image
    else:
        raise TypeError(f"Unsupported transform output type: {type(image)!r}.")

    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"Expected an HWC image with 3/4 channels, got {array.shape}.")
    array = array[..., :3]
    if np.issubdtype(array.dtype, np.floating):
        maximum = float(np.nanmax(array)) if array.size else 0.0
        if maximum <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0, 255).round().astype(np.uint8)
    else:
        array = np.clip(array, 0, 255).astype(np.uint8, copy=False)
    return np.ascontiguousarray(array)


def _run(command: Sequence[str], cwd: Path | None = None) -> None:
    LOGGER.debug("Running: %s", " ".join(command))
    subprocess.run(list(command), cwd=cwd, check=True)


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base_dir / path).resolve()


def _parse_kaggle_slug(source: str) -> str | None:
    source = source.strip()
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", source):
        return source
    parsed = urlparse(source)
    if parsed.netloc.lower() not in {"kaggle.com", "www.kaggle.com"}:
        return None
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) >= 3 and parts[0] == "datasets":
        return f"{parts[1]}/{parts[2]}"
    return None


def _find_unique(root: Path, configured_name: str, suffixes: set[str] | None = None) -> Path:
    direct = root / configured_name
    if configured_name != "auto" and direct.is_file():
        return direct.resolve()

    if configured_name == "auto":
        candidates = [
            path
            for path in root.rglob("*")
            if path.is_file() and suffixes and path.suffix.lower() in suffixes
        ]
    else:
        candidates = [path for path in root.rglob(configured_name) if path.is_file()]

    candidates = sorted(path.resolve() for path in candidates)
    if not candidates:
        raise FileNotFoundError(f"Could not find {configured_name!r} under {root}.")
    if len(candidates) > 1:
        raise RuntimeError(
            f"Found multiple candidates for {configured_name!r}: "
            + ", ".join(str(path) for path in candidates)
        )
    return candidates[0]


def _download_kaggle_dataset(slug: str, destination: Path, force: bool) -> None:
    kaggle = shutil.which("kaggle")
    if kaggle is None:
        raise RuntimeError("Kaggle CLI is missing. Install requirements.txt first.")
    destination.mkdir(parents=True, exist_ok=True)
    command = [
        kaggle,
        "datasets",
        "download",
        "-d",
        slug,
        "-p",
        str(destination),
        "--unzip",
    ]
    if force:
        command.append("--force")
    LOGGER.info("Downloading Kaggle dataset %s into %s", slug, destination)
    _run(command)


def _normalize_names(raw_names: Any) -> dict[int, str]:
    if isinstance(raw_names, list):
        names = {index: str(name) for index, name in enumerate(raw_names)}
    elif isinstance(raw_names, Mapping):
        names = {int(index): str(name) for index, name in raw_names.items()}
    else:
        raise TypeError("data.yaml 'names' must be a list or mapping.")
    expected = list(range(len(names)))
    if sorted(names) != expected:
        raise ValueError(f"Class IDs must be contiguous {expected}; got {sorted(names)}.")
    return dict(sorted(names.items()))


def _resolve_split_entry(entry: str, dataset_root: Path, yaml_dir: Path) -> list[Path]:
    raw_path = Path(entry).expanduser()
    candidates = [raw_path] if raw_path.is_absolute() else [dataset_root / raw_path, yaml_dir / raw_path]
    source = next((candidate.resolve() for candidate in candidates if candidate.exists()), None)
    if source is None:
        raise FileNotFoundError(
            f"Split entry {entry!r} does not exist relative to {dataset_root} or {yaml_dir}."
        )
    if source.is_dir():
        images = sorted(
            path.resolve()
            for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    elif source.is_file() and source.suffix.lower() == ".txt":
        images = []
        for line in source.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            listed = Path(line).expanduser()
            listed = listed if listed.is_absolute() else dataset_root / listed
            images.append(listed.resolve())
    elif source.suffix.lower() in IMAGE_SUFFIXES:
        images = [source]
    else:
        raise ValueError(f"Unsupported split source: {source}")
    if not images:
        raise RuntimeError(f"No images found for split entry {entry!r}.")
    missing = [path for path in images if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Split list references missing image: {missing[0]}")
    return images


def prepare_dataset(dataset_cfg: Mapping[str, Any], base_dir: Path) -> DatasetBundle:
    root = _resolve_path(str(dataset_cfg["root"]), base_dir)
    yaml_name = str(dataset_cfg.get("yaml", "data.yaml"))
    csv_name = str(dataset_cfg.get("timeofday_csv", "timeofday.csv"))
    force = bool(dataset_cfg.get("force_download", False))

    if root.exists():
        yaml_exists = (
            any(root.rglob(yaml_name))
            if yaml_name != "auto"
            else any(root.rglob("*.yaml")) or any(root.rglob("*.yml"))
        )
        csv_exists = any(root.rglob(csv_name))
    else:
        yaml_exists = False
        csv_exists = False
    if force or not (yaml_exists and csv_exists):
        source = str(dataset_cfg.get("source") or "").strip()
        source_path = _resolve_path(source, base_dir) if source and not urlparse(source).scheme else None
        if source_path is not None and source_path.exists():
            root = source_path.parent if source_path.is_file() else source_path
        else:
            slug = _parse_kaggle_slug(source)
            if slug is None:
                raise FileNotFoundError(
                    f"Dataset is missing under {root}, and source is not a local path or Kaggle dataset URL: {source!r}."
                )
            if not bool(dataset_cfg.get("download_if_missing", True)) and not force:
                raise FileNotFoundError(f"Dataset is missing under {root}; automatic download is disabled.")
            _download_kaggle_dataset(slug, root, force=force)

    yaml_path = _find_unique(root, yaml_name, suffixes={".yaml", ".yml"})
    yaml_dir = yaml_path.parent.resolve()
    timeofday_csv = _find_unique(yaml_dir, csv_name)
    with yaml_path.open("r", encoding="utf-8") as handle:
        data_config = yaml.safe_load(handle)
    if not isinstance(data_config, Mapping):
        raise TypeError(f"Dataset YAML must contain a mapping: {yaml_path}")

    declared_root = data_config.get("path", ".")
    declared = Path(str(declared_root)).expanduser()
    candidate_root = declared if declared.is_absolute() else yaml_dir / declared
    declared_root_exists = candidate_root.exists()
    dataset_root = candidate_root.resolve() if declared_root_exists else yaml_dir
    if not declared_root_exists:
        LOGGER.warning(
            "data.yaml path %s is unavailable; using downloaded dataset root %s.",
            candidate_root,
            dataset_root,
        )

    names = _normalize_names(data_config.get("names"))
    split_images: dict[str, list[Path]] = {}
    for split in ("train", "val", "test"):
        raw_entries = data_config.get(split)
        if raw_entries is None:
            raise KeyError(f"Dataset YAML has no {split!r} split: {yaml_path}")
        entries = [raw_entries] if isinstance(raw_entries, str) else list(raw_entries)
        images: list[Path] = []
        for entry in entries:
            images.extend(_resolve_split_entry(str(entry), dataset_root, yaml_dir))
        split_images[split] = sorted(dict.fromkeys(images))

    return DatasetBundle(
        yaml_path=yaml_path,
        root=dataset_root,
        timeofday_csv=timeofday_csv,
        names=names,
        split_images=split_images,
    )


def _image_to_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    image_indices = [index for index, part in enumerate(parts) if part == "images"]
    if not image_indices:
        raise ValueError(
            f"Cannot derive label path for {image_path}: expected an 'images' path component."
        )
    parts[image_indices[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def _read_yolo_labels(
    label_path: Path,
    num_classes: int,
    allow_missing: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if not label_path.is_file():
        if allow_missing:
            return np.empty((0,), dtype=np.int64), np.empty((0, 4), dtype=np.float32)
        raise FileNotFoundError(label_path)

    classes: list[int] = []
    boxes: list[list[float]] = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        fields = stripped.split()
        if len(fields) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected 5 fields, got {len(fields)}.")
        class_id = int(fields[0])
        coordinates = [float(value) for value in fields[1:]]
        if class_id < 0 or class_id >= num_classes:
            raise ValueError(
                f"{label_path}:{line_number}: class_id={class_id} outside [0, {num_classes - 1}]."
            )
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(f"{label_path}:{line_number}: non-finite box coordinates.")
        if any(value < 0.0 or value > 1.0 for value in coordinates):
            raise ValueError(f"{label_path}:{line_number}: normalized coordinates must be in [0, 1].")
        if coordinates[2] <= 0.0 or coordinates[3] <= 0.0:
            continue
        classes.append(class_id)
        boxes.append(coordinates)

    return np.asarray(classes, dtype=np.int64), np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def _normalized_xywh_to_xyxy(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    if boxes.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    centers_x = boxes[:, 0] * width
    centers_y = boxes[:, 1] * height
    widths = boxes[:, 2] * width
    heights = boxes[:, 3] * height
    result = np.stack(
        (
            centers_x - widths / 2,
            centers_y - heights / 2,
            centers_x + widths / 2,
            centers_y + heights / 2,
        ),
        axis=1,
    ).astype(np.float32)
    result[:, [0, 2]] = np.clip(result[:, [0, 2]], 0, width)
    result[:, [1, 3]] = np.clip(result[:, [1, 3]], 0, height)
    return result


def _letterbox(
    image: np.ndarray,
    original_boxes: np.ndarray,
    size: int,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, int, int, int, int]]:
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    resized_width = max(1, min(size, round(width * scale)))
    resized_height = max(1, min(size, round(height * scale)))
    left = (size - resized_width) // 2
    top = (size - resized_height) // 2
    scale_x = resized_width / width
    scale_y = resized_height / height

    resized = np.asarray(
        Image.fromarray(image).resize(
            (resized_width, resized_height),
            resample=Image.Resampling.BILINEAR,
        )
    )
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top : top + resized_height, left : left + resized_width] = resized

    if original_boxes.size == 0:
        normalized = np.empty((0, 4), dtype=np.float32)
    else:
        boxes = original_boxes.copy()
        boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale_x + left
        boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale_y + top
        normalized = np.empty_like(boxes, dtype=np.float32)
        normalized[:, 0] = ((boxes[:, 0] + boxes[:, 2]) / 2) / size
        normalized[:, 1] = ((boxes[:, 1] + boxes[:, 3]) / 2) / size
        normalized[:, 2] = (boxes[:, 2] - boxes[:, 0]) / size
        normalized[:, 3] = (boxes[:, 3] - boxes[:, 1]) / size
        normalized = np.clip(normalized, 0.0, 1.0)

    geometry = (scale_x, scale_y, left, top, width, height)
    return canvas, normalized, geometry


def _collate(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    images = torch.stack([sample["img"] for sample in samples], dim=0)
    boxes = [sample["bboxes"] for sample in samples]
    classes = [sample["cls"] for sample in samples]
    batch_indices = [
        torch.full((len(sample["bboxes"]),), index, dtype=torch.long)
        for index, sample in enumerate(samples)
    ]
    return {
        "img": images,
        "bboxes": torch.cat(boxes, dim=0) if boxes else torch.empty((0, 4)),
        "cls": torch.cat(classes, dim=0) if classes else torch.empty((0, 1)),
        "batch_idx": torch.cat(batch_indices, dim=0) if batch_indices else torch.empty((0,), dtype=torch.long),
        "timeofday": [sample["timeofday"] for sample in samples],
        "im_file": [sample["im_file"] for sample in samples],
        "geometry": [sample["geometry"] for sample in samples],
        "target": [sample["target"] for sample in samples],
    }


def _seed_worker(_: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _ensure_transform_repository(repository_cfg: Mapping[str, Any], base_dir: Path) -> Path:
    local_dir = _resolve_path(str(repository_cfg["local_dir"]), base_dir)
    url = str(repository_cfg["url"])
    branch = str(repository_cfg.get("branch", "model-benchmark"))
    revision = str(repository_cfg.get("revision") or "").strip()
    auto_clone = bool(repository_cfg.get("auto_clone", True))

    if not (local_dir / ".git").is_dir():
        if local_dir.exists() and any(local_dir.iterdir()):
            raise RuntimeError(f"Transform repository path is non-empty and is not a Git repository: {local_dir}")
        if not auto_clone:
            raise FileNotFoundError(f"Transform repository is missing: {local_dir}")
        local_dir.parent.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Cloning the low-light transform repository into %s", local_dir)
        _run(["git", "clone", "--branch", branch, url, str(local_dir)])

    if revision:
        current = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=local_dir,
            check=True,
            text=True,
            capture_output=True,
        ).stdout.strip()
        if current != revision:
            if not auto_clone:
                raise RuntimeError(
                    f"Transform repository is at {current}, but config requires {revision}."
                )
            LOGGER.info("Checking out pinned transform revision %s", revision)
            _run(["git", "fetch", "origin", branch], cwd=local_dir)
            _run(["git", "checkout", "--detach", revision], cwd=local_dir)
        verified = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=local_dir,
            check=True,
            text=True,
            capture_output=True,
        ).stdout.strip()
        if verified != revision:
            raise RuntimeError(f"Failed to pin transform repository: expected {revision}, got {verified}.")

    if str(local_dir) not in sys.path:
        sys.path.insert(0, str(local_dir))
    return local_dir


def _import_symbol(target: str) -> Any:
    if "." not in target:
        raise ValueError(f"Transform target must be a full import path, got {target!r}.")
    module_name, attribute = target.rsplit(".", maxsplit=1)
    module = importlib.import_module(module_name)
    try:
        return getattr(module, attribute)
    except AttributeError as error:
        raise ImportError(f"Target {target!r} does not exist.") from error


def build_transform_pipeline(transforms_cfg: Mapping[str, Any], base_dir: Path) -> TransformPipeline:
    raw_pipeline = list(transforms_cfg.get("pipeline", []))
    enabled_items = [item for item in raw_pipeline if bool(item.get("enabled", True))]
    repository_cfg = transforms_cfg.get("repository")
    repository_dir: Path | None = None
    if enabled_items and repository_cfg and bool(repository_cfg.get("enabled", True)):
        repository_dir = _ensure_transform_repository(repository_cfg, base_dir)

    rules: list[ConditionalTransform] = []
    for raw_item in enabled_items:
        item = dict(raw_item)
        name = str(item.get("name") or item.get("_target_") or "transform")
        target = str(item["_target_"])
        kwargs = dict(item.get("kwargs") or {})
        for key, value in tuple(kwargs.items()):
            if isinstance(value, str) and key.endswith(("_path", "_dir")) and not urlparse(value).scheme:
                kwargs[key] = str(_resolve_path(value, base_dir))
        factory = _import_symbol(target)
        transform = factory(**kwargs)

        apply_to_raw = [str(value).lower() for value in item.get("apply_to", ["day", "night"])]
        if "all" in apply_to_raw:
            apply_to = frozenset({"day", "night"})
        else:
            try:
                apply_to = frozenset(TIME_ALIASES[value] for value in apply_to_raw)
            except KeyError as error:
                raise ValueError(f"Transform {name!r}: invalid apply_to value {error.args[0]!r}.") from error
        splits = frozenset(str(value) for value in item.get("splits", ["train"]))
        invalid_splits = splits.difference({"train", "val", "test"})
        if invalid_splits:
            raise ValueError(f"Transform {name!r}: invalid splits {sorted(invalid_splits)}.")
        probability = float(item.get("probability", 1.0))
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"Transform {name!r}: probability must be in [0, 1].")
        if probability not in (0.0, 1.0) and splits.intersection({"val", "test"}):
            LOGGER.warning(
                "Transform %s uses probability %.3f on val/test, so evaluation is stochastic.",
                name,
                probability,
            )
        device_value = str(kwargs.get("device", "cpu"))
        rule = ConditionalTransform(
            name=name,
            transform=transform,
            apply_to=apply_to,
            splits=splits,
            probability=probability,
            input_format=str(item.get("input_format", "pil")),
            call_style=str(item.get("call_style", "positional")),
            uses_cuda=device_value.startswith("cuda"),
        )
        rules.append(rule)
        LOGGER.info(
            "Enabled transform %s for time=%s, splits=%s, p=%.3f",
            name,
            sorted(rule.apply_to),
            sorted(rule.splits),
            rule.probability,
        )

    if repository_dir is not None:
        LOGGER.info("Using transform code from %s", repository_dir)
    return TransformPipeline(rules)


def _resolve_device(configured: str) -> torch.device:
    configured = configured.strip().lower()
    if configured == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(configured)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {configured!r} requested, but CUDA is unavailable.")
    return device


def build_model(
    model_cfg: Mapping[str, Any],
    loss_cfg: Mapping[str, Any],
    names: dict[int, str],
    device: torch.device,
) -> nn.Module:
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    weights = model_cfg.get("weights")
    architecture = model_cfg.get("architecture")
    pretrained_model: nn.Module | None = None
    if weights:
        LOGGER.info("Loading pretrained detector weights: %s", weights)
        pretrained_model = YOLO(str(weights), task="detect").model

    if architecture:
        model = DetectionModel(str(architecture), nc=len(names), verbose=True)
    elif pretrained_model is not None:
        model = DetectionModel(deepcopy(pretrained_model.yaml), nc=len(names), verbose=True)
    else:
        raise ValueError("Set model.architecture and/or model.weights.")

    model.names = dict(names)
    if pretrained_model is not None:
        model.load(pretrained_model, verbose=True)
    model.names = dict(names)
    model.task = "detect"
    model.args = SimpleNamespace(
        box=float(loss_cfg["box_gain"]),
        cls=float(loss_cfg["cls_gain"]),
        dfl=float(loss_cfg["dfl_gain"]),
    )
    model.criterion = None

    freeze = model_cfg.get("freeze", [])
    if isinstance(freeze, int):
        frozen_indices = set(range(freeze))
    else:
        frozen_indices = {int(index) for index in freeze}
    for layer_index, layer in enumerate(model.model):
        if layer_index in frozen_indices:
            for parameter in layer.parameters():
                parameter.requires_grad_(False)
    if frozen_indices:
        LOGGER.info("Frozen model layers: %s", sorted(frozen_indices))

    model = model.to(device)
    custom_loss_target = loss_cfg.get("_target_")
    if custom_loss_target:
        custom_loss_factory = _import_symbol(str(custom_loss_target))
        custom_loss_kwargs = dict(loss_cfg.get("kwargs") or {})
        model.criterion = custom_loss_factory(model, **custom_loss_kwargs)
        LOGGER.info("Using custom loss: %s", custom_loss_target)
    return model


def build_optimizer(model: nn.Module, optimizer_cfg: Mapping[str, Any]) -> Optimizer:
    learning_rate = float(optimizer_cfg["lr"])
    weight_decay = float(optimizer_cfg["weight_decay"])
    exclude_bias_norm = bool(optimizer_cfg.get("exclude_bias_norm_from_weight_decay", True))
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if exclude_bias_norm and (parameter.ndim <= 1 or name.endswith(".bias")):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    parameter_groups = [
        {"params": decay, "weight_decay": weight_decay, "group_name": "decay"},
        {"params": no_decay, "weight_decay": 0.0, "group_name": "no_decay"},
    ]
    parameter_groups = [group for group in parameter_groups if group["params"]]

    name = str(optimizer_cfg["name"]).lower()
    if name == "sgd":
        return torch.optim.SGD(
            parameter_groups,
            lr=learning_rate,
            momentum=float(optimizer_cfg.get("momentum", 0.9)),
            nesterov=bool(optimizer_cfg.get("nesterov", True)),
        )
    if name in {"adam", "adamw"}:
        optimizer_class = torch.optim.AdamW if name == "adamw" else torch.optim.Adam
        betas = tuple(float(value) for value in optimizer_cfg.get("betas", (0.9, 0.999)))
        return optimizer_class(parameter_groups, lr=learning_rate, betas=betas)
    raise ValueError(f"Unsupported optimizer.name={name!r}; use SGD, Adam, or AdamW.")


def build_scheduler(
    optimizer: Optimizer,
    scheduler_cfg: Mapping[str, Any],
    total_optimizer_steps: int,
    optimizer_steps_per_epoch: int,
) -> LambdaLR | None:
    name = str(scheduler_cfg.get("name", "none")).lower()
    if name == "none":
        return None
    warmup_steps = round(float(scheduler_cfg.get("warmup_epochs", 0.0)) * optimizer_steps_per_epoch)
    warmup_start = float(scheduler_cfg.get("warmup_start_factor", 0.1))
    min_ratio = float(scheduler_cfg.get("min_lr_ratio", 0.01))
    step_size = max(1, round(float(scheduler_cfg.get("step_size_epochs", 10)) * optimizer_steps_per_epoch))
    gamma = float(scheduler_cfg.get("gamma", 0.1))

    def schedule(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return warmup_start + (1.0 - warmup_start) * step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_optimizer_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        if name == "cosine":
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        if name == "linear":
            return 1.0 - (1.0 - min_ratio) * progress
        if name == "constant":
            return 1.0
        if name == "step":
            return gamma ** max(0, (step - warmup_steps) // step_size)
        raise ValueError(
            f"Unsupported scheduler.name={name!r}; use cosine, linear, constant, step, or none."
        )

    return LambdaLR(optimizer, lr_lambda=schedule)


def _move_training_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Tensor]:
    non_blocking = device.type == "cuda"
    return {
        "img": batch["img"].to(device, non_blocking=non_blocking),
        "bboxes": batch["bboxes"].to(device, non_blocking=non_blocking),
        "cls": batch["cls"].to(device, non_blocking=non_blocking),
        "batch_idx": batch["batch_idx"].to(device, non_blocking=non_blocking),
    }


def _slice_training_batch(batch: Mapping[str, Tensor], image_indices: Tensor) -> dict[str, Tensor]:
    batch_size = int(batch["img"].shape[0])
    remap = torch.full((batch_size,), -1, dtype=torch.long, device=batch["batch_idx"].device)
    remap[image_indices] = torch.arange(len(image_indices), device=remap.device)
    selected_targets = remap[batch["batch_idx"]] >= 0
    return {
        "img": batch["img"].index_select(0, image_indices),
        "bboxes": batch["bboxes"][selected_targets],
        "cls": batch["cls"][selected_targets],
        "batch_idx": remap[batch["batch_idx"][selected_targets]],
    }


def _slice_prediction_tree(value: Any, image_indices: Tensor, batch_size: int) -> Any:
    if isinstance(value, Tensor):
        return value.index_select(0, image_indices) if value.ndim > 0 and value.shape[0] == batch_size else value
    if isinstance(value, dict):
        return {key: _slice_prediction_tree(item, image_indices, batch_size) for key, item in value.items()}
    if isinstance(value, list):
        return [_slice_prediction_tree(item, image_indices, batch_size) for item in value]
    if isinstance(value, tuple):
        return tuple(_slice_prediction_tree(item, image_indices, batch_size) for item in value)
    return value


def _autocast_context(device: torch.device, amp_enabled: bool):
    if device.type == "cuda" and amp_enabled:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    scheduler: LambdaLR | None,
    scaler: Any,
    device: torch.device,
    amp_enabled: bool,
    accumulate_steps: int,
    clip_grad_norm: float | None,
    log_every_steps: int,
    comet: CometLogger,
    epoch: int,
    global_step: int,
) -> tuple[dict[str, float], int]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accumulator = LossAccumulator()
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]

    for batch_index, host_batch in enumerate(loader):
        batch = _move_training_batch(host_batch, device)
        batch_size = int(batch["img"].shape[0])
        with _autocast_context(device, amp_enabled):
            total_loss, loss_items = model(batch)
            backward_loss = total_loss.sum() / accumulate_steps
        scaler.scale(backward_loss).backward()
        accumulator.update(loss_items, batch_size)

        should_step = (batch_index + 1) % accumulate_steps == 0 or batch_index + 1 == len(loader)
        if not should_step:
            continue

        scaler.unscale_(optimizer)
        max_norm = float("inf") if clip_grad_norm is None or clip_grad_norm <= 0 else clip_grad_norm
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=max_norm)
        scale_before = scaler.get_scale()

        scaler.step(optimizer)
        scaler.update()
        scale_after = scaler.get_scale()
        optimizer.zero_grad(set_to_none=True)
        optimizer_step_skipped = amp_enabled and scale_after < scale_before
        if optimizer_step_skipped:
            LOGGER.warning(
                "AMP skipped optimizer step because gradients contained inf/NaN; "
                "scheduler was not advanced."
            )
            continue
        if scheduler is not None:
            scheduler.step()
        global_step += 1

        if global_step % log_every_steps == 0:
            batch_components = {
                f"train/online/{name}": float(value.detach().float().cpu().item()) / batch_size
                for name, value in loss_items.items()
            }
            batch_components["train_loss"] = sum(batch_components.values())
            batch_components["grad_norm"] = float(grad_norm.detach().float().cpu().item())
            for group_index, group in enumerate(optimizer.param_groups):
                group_name = group.get("group_name", f"group_{group_index}")
                batch_components[f"lr/{group_name}"] = float(group["lr"])
            comet.log_metrics(batch_components, step=global_step, epoch=epoch)

    epoch_losses = accumulator.compute()
    logged = {f"train/online/{name}": value for name, value in epoch_losses.items()}
    logged["train_loss"] = epoch_losses["loss"]
    comet.log_metrics(logged, step=global_step, epoch=epoch)
    return epoch_losses, global_step


def _inverse_letterbox(boxes: Tensor, geometry: tuple[float, float, int, int, int, int]) -> Tensor:
    scale_x, scale_y, left, top, original_width, original_height = geometry
    result = boxes.clone().float()
    if result.numel() == 0:
        return result.reshape(-1, 4)
    result[:, [0, 2]] = (result[:, [0, 2]] - left) / scale_x
    result[:, [1, 3]] = (result[:, [1, 3]] - top) / scale_y
    result[:, [0, 2]].clamp_(0, original_width)
    result[:, [1, 3]].clamp_(0, original_height)
    return result


def _scalar(value: Any) -> float:
    if isinstance(value, Tensor):
        return float(value.detach().float().cpu().item())
    return float(value)


def _mean_valid(values: Tensor) -> float:
    values = values.detach().float().cpu()
    valid = values >= 0
    return float(values[valid].mean().item()) if valid.any() else -1.0


def _coco_metrics(
    predictions: Sequence[dict[str, Tensor]],
    targets: Sequence[dict[str, Tensor]],
    names: dict[int, str],
    backend: str,
    update_chunk_size: int,
    missing_class_value: float,
) -> dict[str, float]:
    if not predictions:
        empty = {
            "mAP": -1.0,
            "mAP50": -1.0,
            "mAP50-95": -1.0,
            "mAP70": -1.0,
            "mAR@100": -1.0,
            "mAP_small": -1.0,
            "mAP_medium": -1.0,
            "mAP_large": -1.0,
        }
        empty.update({f"mAP50_per_class/{_metric_safe_name(name)}": missing_class_value for name in names.values()})
        return empty

    from torchmetrics.detection import MeanAveragePrecision

    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        iou_thresholds=None,
        rec_thresholds=None,
        max_detection_thresholds=[1, 10, 100],
        # Per-class AP50 is derived from the extended precision tensor below;
        # TorchMetrics' class_metrics pass would repeat COCO evaluation 7 times.
        class_metrics=False,
        extended_summary=True,
        backend=backend,
    )
    for start in range(0, len(predictions), update_chunk_size):
        end = start + update_chunk_size
        metric.update(list(predictions[start:end]), list(targets[start:end]))
    result = metric.compute()

    precision = result["precision"].detach().float().cpu()  # T x R x K x A x M
    iou_thresholds = list(metric.iou_thresholds)
    index_50 = min(range(len(iou_thresholds)), key=lambda index: abs(iou_thresholds[index] - 0.50))
    index_70 = min(range(len(iou_thresholds)), key=lambda index: abs(iou_thresholds[index] - 0.70))
    precision_50 = precision[index_50, :, :, 0, -1]
    precision_70 = precision[index_70, :, :, 0, -1]
    class_ids = result["classes"].detach().cpu().long().reshape(-1).tolist()

    metrics = {
        "mAP": _scalar(result["map"]),
        "mAP50": _scalar(result["map_50"]),
        "mAP50-95": _scalar(result["map"]),
        "mAP70": _mean_valid(precision_70),
        "mAR@100": _scalar(result["mar_100"]),
        "mAP_small": _scalar(result["map_small"]),
        "mAP_medium": _scalar(result["map_medium"]),
        "mAP_large": _scalar(result["map_large"]),
    }
    per_class = {class_id: _mean_valid(precision_50[:, position]) for position, class_id in enumerate(class_ids)}
    for class_id, class_name in names.items():
        metrics[f"mAP50_per_class/{_metric_safe_name(class_name)}"] = per_class.get(
            class_id, missing_class_value
        )
    return metrics


def _metric_safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("_") or "class"


@torch.inference_mode()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    split: str,
    names: dict[int, str],
    device: torch.device,
    amp_enabled: bool,
    evaluation_cfg: Mapping[str, Any],
) -> dict[str, float]:
    from ultralytics.utils import nms

    model.eval()
    loss_accumulators = {scope: LossAccumulator() for scope in SCOPES}
    stored_predictions: dict[str, list[dict[str, Tensor]]] = {scope: [] for scope in SCOPES}
    stored_targets: dict[str, list[dict[str, Tensor]]] = {scope: [] for scope in SCOPES}

    for host_batch in loader:
        batch = _move_training_batch(host_batch, device)
        batch_size = int(batch["img"].shape[0])
        with _autocast_context(device, amp_enabled):
            outputs = model(batch["img"])
            if not (isinstance(outputs, tuple) and len(outputs) == 2 and isinstance(outputs[1], dict)):
                raise RuntimeError(
                    "Unexpected Ultralytics inference output. Use the pinned ultralytics version from requirements.txt."
                )
            decoded, raw_predictions = outputs
            _, all_loss_items = model.loss(batch, preds=raw_predictions)
            loss_accumulators["all"].update(all_loss_items, batch_size)

            for time_scope in ("day", "night"):
                selected = [index for index, value in enumerate(host_batch["timeofday"]) if value == time_scope]
                if not selected:
                    continue
                image_indices = torch.tensor(selected, dtype=torch.long, device=device)
                subset_batch = _slice_training_batch(batch, image_indices)
                subset_predictions = _slice_prediction_tree(raw_predictions, image_indices, batch_size)
                _, subset_loss_items = model.loss(subset_batch, preds=subset_predictions)
                loss_accumulators[time_scope].update(subset_loss_items, len(selected))

        detections = nms.non_max_suppression(
            decoded,
            conf_thres=float(evaluation_cfg.get("confidence_threshold", 0.001)),
            iou_thres=float(evaluation_cfg.get("nms_iou_threshold", 0.6)),
            nc=len(names),
            agnostic=bool(evaluation_cfg.get("class_agnostic_nms", False)),
            multi_label=bool(evaluation_cfg.get("multi_label", True)),
            max_det=int(evaluation_cfg.get("max_detections", 100)),
        )

        for image_index, detection in enumerate(detections):
            original_boxes = _inverse_letterbox(detection[:, :4], host_batch["geometry"][image_index]).cpu()
            valid_boxes = (
                (original_boxes[:, 2] > original_boxes[:, 0])
                & (original_boxes[:, 3] > original_boxes[:, 1])
            )
            original_boxes = original_boxes[valid_boxes]
            detection = detection[valid_boxes.to(detection.device)]
            prediction = {
                "boxes": original_boxes,
                "scores": detection[:, 4].detach().float().cpu(),
                "labels": detection[:, 5].detach().long().cpu(),
            }
            target = {
                key: value.detach().cpu() for key, value in host_batch["target"][image_index].items()
            }
            time_scope = host_batch["timeofday"][image_index]
            stored_predictions["all"].append(prediction)
            stored_targets["all"].append(target)
            stored_predictions[time_scope].append(prediction)
            stored_targets[time_scope].append(target)

    flat_metrics: dict[str, float] = {}
    for scope in SCOPES:
        losses = loss_accumulators[scope].compute()
        for name, value in losses.items():
            flat_metrics[f"{split}/{scope}/{name}"] = value
        detection_metrics = _coco_metrics(
            stored_predictions[scope],
            stored_targets[scope],
            names=names,
            backend=str(evaluation_cfg.get("metric_backend", "faster_coco_eval")),
            update_chunk_size=int(evaluation_cfg.get("metric_update_chunk_size", 256)),
            missing_class_value=float(evaluation_cfg.get("missing_class_value", -1.0)),
        )
        for name, value in detection_metrics.items():
            flat_metrics[f"{split}/{scope}/{name}"] = value
        flat_metrics[f"{split}/{scope}/images"] = float(len(stored_predictions[scope]))

    flat_metrics[f"{split}_loss"] = flat_metrics[f"{split}/all/loss"]
    for scope in SCOPES:
        flat_metrics[f"{split}_loss/{scope}"] = flat_metrics[f"{split}/{scope}/loss"]

    for metric_name in ("mAP", "mAP50", "mAP50-95", "mAP70", "mAR@100"):
        day_value = flat_metrics[f"{split}/day/{metric_name}"]
        night_value = flat_metrics[f"{split}/night/{metric_name}"]
        if day_value >= 0 and night_value >= 0:
            flat_metrics[f"{split}/gap/abs_{metric_name}"] = abs(day_value - night_value)

    return flat_metrics


def _flatten_mapping(mapping: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flattened.update(_flatten_mapping(value, name))
        elif isinstance(value, (list, tuple)):
            flattened[name] = ",".join(str(item) for item in value)
        else:
            flattened[name] = value
    return flattened


def create_comet_logger(
    comet_cfg: Mapping[str, Any],
    output_dir: Path,
    experiment_name: str,
) -> CometLogger:
    mode = str(comet_cfg.get("mode", "online")).lower()
    if mode == "disabled":
        return CometLogger(None)

    from comet_ml import Experiment, OfflineExperiment

    common = {
        "project_name": str(comet_cfg.get("project_name", "yolov8-day-night")),
        "workspace": comet_cfg.get("workspace"),
        "log_code": bool(comet_cfg.get("log_code", True)),
        "log_graph": False,
        "auto_param_logging": False,
        "auto_metric_logging": False,
        "parse_args": False,
        "auto_output_logging": str(comet_cfg.get("auto_output_logging", "simple")),
    }
    if mode == "online":
        api_key_env = str(comet_cfg.get("api_key_env", "COMET_API_KEY"))
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Comet online logging requires the {api_key_env} environment variable. "
                "Set comet.mode=offline or disabled for a local smoke run."
            )
        experiment = Experiment(api_key=api_key, **common)
    elif mode == "offline":
        offline_directory = _resolve_path(
            str(comet_cfg.get("offline_directory", output_dir / "comet-offline")),
            output_dir,
        )
        offline_directory.mkdir(parents=True, exist_ok=True)
        experiment = OfflineExperiment(offline_directory=str(offline_directory), **common)
    else:
        raise ValueError("comet.mode must be online, offline, or disabled.")

    experiment.set_name(experiment_name)
    tags = [str(tag) for tag in comet_cfg.get("tags", [])]
    if tags:
        experiment.add_tags(tags)
    return CometLogger(experiment)


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LambdaLR | None,
    epoch: int,
    global_step: int,
    best_score: float,
    resolved_config: Mapping[str, Any],
    include_optimizer: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_copy = deepcopy(model).cpu().half()
    model_copy.criterion = None
    checkpoint: dict[str, Any] = {
        "model": model_copy,
        "epoch": epoch,
        "global_step": global_step,
        "best_score": best_score,
        "config": dict(resolved_config),
    }
    if include_optimizer:
        checkpoint["optimizer"] = optimizer.state_dict()
        checkpoint["scheduler"] = scheduler.state_dict() if scheduler is not None else None
    torch.save(checkpoint, path)


def _resume_if_requested(
    resume_path: Path | None,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LambdaLR | None,
) -> tuple[int, int, float]:
    if resume_path is None:
        return 0, 0, -math.inf
    if not resume_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
    LOGGER.info("Resuming from %s", resume_path)
    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
    model.load(checkpoint["model"], verbose=True)
    if checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return (
        int(checkpoint.get("epoch", -1)) + 1,
        int(checkpoint.get("global_step", 0)),
        float(checkpoint.get("best_score", -math.inf)),
    )


def _load_model_from_checkpoint(model: nn.Module, checkpoint_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load(checkpoint["model"], verbose=True)


def _set_reproducibility(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False


def _make_loader(
    dataset: YoloTimeOfDayDataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    device: torch.device,
    seed: int,
    persistent_workers: bool,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=persistent_workers and num_workers > 0,
        collate_fn=_collate,
        worker_init_fn=_seed_worker,
        generator=generator,
    )


def _validate_config(cfg: DictConfig, num_classes: int) -> None:
    configured_classes = int(cfg.model.num_classes)
    if configured_classes != num_classes:
        raise ValueError(
            f"model.num_classes={configured_classes}, but data.yaml defines {num_classes} classes."
        )
    if int(cfg.training.batch_size) < 1 or int(cfg.training.num_epochs) < 1:
        raise ValueError("training.batch_size and training.num_epochs must be positive.")
    if int(cfg.training.accumulate_grad_batches) < 1:
        raise ValueError("training.accumulate_grad_batches must be positive.")
    if int(cfg.comet.log_every_n_optimizer_steps) < 1:
        raise ValueError("comet.log_every_n_optimizer_steps must be positive.")
    if int(cfg.evaluation.every_n_epochs) < 1:
        raise ValueError("evaluation.every_n_epochs must be positive.")
    if int(cfg.model.image_size) % 32 != 0:
        raise ValueError("model.image_size must be divisible by YOLO's maximum stride (32).")
    if str(cfg.loss.name) != "v8_detection" and not cfg.loss.get("_target_"):
        raise ValueError(
            "Set loss.name=v8_detection or provide a compatible callable in loss._target_."
        )


@hydra.main(version_base="1.3", config_path="configs", config_name="train")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=getattr(logging, str(cfg.runtime.log_level).upper()),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    base_dir = Path(get_original_cwd()).resolve()
    output_dir = Path(HydraConfig.get().runtime.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_config = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved_config, dict)
    config_snapshot = output_dir / "resolved_config.yaml"
    OmegaConf.save(config=cfg, f=config_snapshot, resolve=True)

    seed = int(cfg.training.seed)
    _set_reproducibility(seed, bool(cfg.training.deterministic))
    device = _resolve_device(str(cfg.training.device))
    amp_enabled = bool(cfg.training.amp) and device.type == "cuda"
    LOGGER.info("Training device: %s; AMP: %s", device, amp_enabled)

    dataset_bundle = prepare_dataset(resolved_config["dataset"], base_dir)
    _validate_config(cfg, len(dataset_bundle.names))
    time_index = TimeOfDayIndex(dataset_bundle.timeofday_csv)
    transform_pipeline = build_transform_pipeline(resolved_config["transforms"], base_dir)

    num_workers = int(cfg.training.num_workers)
    if transform_pipeline.uses_cuda and num_workers != 0:
        raise ValueError(
            "A CUDA image transform cannot run safely inside DataLoader workers; set training.num_workers=0 "
            "or keep the transform on CPU."
        )

    datasets = {
        split: YoloTimeOfDayDataset(
            image_paths=dataset_bundle.split_images[split],
            dataset_root=dataset_bundle.root,
            time_index=time_index,
            split=split,
            image_size=int(cfg.model.image_size),
            num_classes=len(dataset_bundle.names),
            transforms=transform_pipeline,
            allow_missing_labels=bool(cfg.dataset.allow_missing_labels),
        )
        for split in ("train", "val", "test")
    }
    loaders = {
        split: _make_loader(
            dataset=dataset,
            batch_size=int(cfg.training.batch_size),
            num_workers=num_workers,
            shuffle=split == "train",
            device=device,
            seed=seed + {"train": 0, "val": 1, "test": 2}[split],
            persistent_workers=bool(cfg.training.persistent_workers),
        )
        for split, dataset in datasets.items()
    }

    model = build_model(resolved_config["model"], resolved_config["loss"], dataset_bundle.names, device)
    optimizer = build_optimizer(model, resolved_config["optimizer"])
    accumulate_steps = int(cfg.training.accumulate_grad_batches)
    steps_per_epoch = math.ceil(len(loaders["train"]) / accumulate_steps)
    scheduler = build_scheduler(
        optimizer,
        resolved_config["scheduler"],
        total_optimizer_steps=steps_per_epoch * int(cfg.training.num_epochs),
        optimizer_steps_per_epoch=steps_per_epoch,
    )
    scaler = _grad_scaler(amp_enabled)

    resume_value = cfg.training.get("resume_from")
    resume_path = _resolve_path(str(resume_value), base_dir) if resume_value else None
    start_epoch, global_step, best_score = _resume_if_requested(
        resume_path, model, optimizer, scheduler
    )

    experiment_name = str(cfg.experiment.name)
    comet = create_comet_logger(resolved_config["comet"], output_dir, experiment_name)
    comet.log_parameters(resolved_config)
    comet.log_asset(config_snapshot)

    checkpoints_dir = output_dir / "checkpoints"
    best_path = checkpoints_dir / "best.pt"
    last_path = checkpoints_dir / "last.pt"
    selection_metric = str(cfg.evaluation.selection_metric)
    bad_epochs = 0
    last_completed_epoch = start_epoch - 1

    try:
        for epoch in range(start_epoch, int(cfg.training.num_epochs)):
            last_completed_epoch = epoch
            LOGGER.info("Epoch %d/%d", epoch + 1, int(cfg.training.num_epochs))
            train_losses, global_step = train_one_epoch(
                model=model,
                loader=loaders["train"],
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=device,
                amp_enabled=amp_enabled,
                accumulate_steps=accumulate_steps,
                clip_grad_norm=(
                    float(cfg.training.gradient_clip_norm)
                    if cfg.training.gradient_clip_norm is not None
                    else None
                ),
                log_every_steps=int(cfg.comet.log_every_n_optimizer_steps),
                comet=comet,
                epoch=epoch,
                global_step=global_step,
            )
            LOGGER.info("Epoch train loss: %.6f", train_losses["loss"])

            evaluation_results: dict[str, float] = {}
            should_evaluate = (epoch + 1) % int(cfg.evaluation.every_n_epochs) == 0
            if should_evaluate:
                for split in cfg.evaluation.during_training_splits:
                    split = str(split)
                    LOGGER.info("Evaluating %s split", split)
                    split_metrics = evaluate_split(
                        model=model,
                        loader=loaders[split],
                        split=split,
                        names=dataset_bundle.names,
                        device=device,
                        amp_enabled=amp_enabled,
                        evaluation_cfg=resolved_config["evaluation"],
                    )
                    evaluation_results.update(split_metrics)
                    comet.log_metrics(split_metrics, step=global_step, epoch=epoch)

            improved = False
            if selection_metric in evaluation_results:
                score = evaluation_results[selection_metric]
                if score > best_score:
                    best_score = score
                    bad_epochs = 0
                    improved = True
                    _save_checkpoint(
                        best_path,
                        model,
                        optimizer,
                        scheduler,
                        epoch,
                        global_step,
                        best_score,
                        resolved_config,
                        include_optimizer=False,
                    )
                    LOGGER.info("New best checkpoint: %s=%.6f", selection_metric, best_score)
                else:
                    bad_epochs += 1

            _save_checkpoint(
                last_path,
                model,
                optimizer,
                scheduler,
                epoch,
                global_step,
                best_score,
                resolved_config,
                include_optimizer=True,
            )

            patience = int(cfg.training.early_stopping_patience)
            if patience > 0 and should_evaluate and not improved and bad_epochs >= patience:
                LOGGER.info("Early stopping after %d non-improving evaluations.", bad_epochs)
                break

        selected_checkpoint = best_path if bool(cfg.evaluation.use_best_checkpoint) and best_path.is_file() else last_path
        if not selected_checkpoint.is_file():
            raise RuntimeError("Training produced no checkpoint.")
        _load_model_from_checkpoint(model, selected_checkpoint)

        final_metrics: dict[str, float] = {}
        for split in cfg.evaluation.final_splits:
            split = str(split)
            LOGGER.info("Final evaluation on %s using %s", split, selected_checkpoint.name)
            split_metrics = evaluate_split(
                model=model,
                loader=loaders[split],
                split=split,
                names=dataset_bundle.names,
                device=device,
                amp_enabled=amp_enabled,
                evaluation_cfg=resolved_config["evaluation"],
            )
            final_metrics.update(split_metrics)
            comet.log_metrics(
                split_metrics,
                step=global_step,
                epoch=max(0, last_completed_epoch),
            )

        metrics_path = output_dir / "final_metrics.yaml"
        with metrics_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(final_metrics, handle, sort_keys=True, allow_unicode=True)
        comet.log_asset(metrics_path)
        if bool(cfg.comet.log_checkpoints):
            if best_path.is_file():
                comet.log_model("best", best_path)
            comet.log_model("last", last_path)
        LOGGER.info("Training complete. Outputs: %s", output_dir)
    finally:
        comet.end()


if __name__ == "__main__":
    main()
