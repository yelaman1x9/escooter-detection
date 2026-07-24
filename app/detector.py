"""Open-vocabulary e-scooter detection built on YOLO-World.

YOLO-World takes its class list as free text at inference time, so we can ask
for "electric scooter" directly instead of settling for COCO's nearest
neighbours (motorcycle / bicycle). Swapping the class list re-encodes the text
prompts, which is expensive, so the active list is cached between calls.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

from PIL import Image

log = logging.getLogger(__name__)

# Tuned against real street photos. Two findings drive these defaults:
#   * A single prompt beats a list of near-synonyms. Adding "kick scooter" or
#     "person riding an electric scooter" splits confidence across classes and
#     mislabels parked scooters as riders.
#   * "electric scooter" scores highest of the phrasings tried.
DEFAULT_PROMPTS: tuple[str, ...] = ("electric scooter",)

# yolov8s outscores yolov8m on this class at every threshold tested, and is
# faster. Bigger is not better here.
DEFAULT_WEIGHTS = "yolov8s-worldv2.pt"

# True positives land around 0.15-0.40, so the usual 0.25 default drops real
# scooters on the floor.
DEFAULT_CONFIDENCE = 0.10

# Tighter than the 0.7 stock NMS: at 0.7 a single scooter often keeps a second,
# offset box. 0.5 merges those without collapsing scooters parked side by side.
NMS_IOU = 0.5


class ModelUnavailable(RuntimeError):
    """The detection model could not be loaded."""


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "box": [round(v, 1) for v in self.box],
        }


class Detector:
    """Lazily-loaded, thread-safe wrapper around a YOLO-World model."""

    def __init__(self, weights: str = DEFAULT_WEIGHTS) -> None:
        self._weights = weights
        self._model = None
        self._error: Exception | None = None
        self._active_prompts: tuple[str, ...] | None = None
        self._init_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._ready = threading.Event()
        self._load_started = False

    @property
    def status(self) -> str:
        if self._error is not None:
            return "error"
        if self._ready.is_set():
            return "ready"
        return "loading" if self._load_started else "idle"

    def preload(self) -> None:
        """Start loading weights in the background so startup stays instant."""
        threading.Thread(target=self._swallow_load, name="model-preload", daemon=True).start()

    def _swallow_load(self) -> None:
        try:
            self._ensure_model()
        except ModelUnavailable:
            pass  # already recorded in self._error and surfaced by /api/health

    def _ensure_model(self):
        with self._init_lock:
            if not self._load_started:
                self._load_started = True
                self._load()
        self._ready.wait()
        if self._error is not None:
            raise ModelUnavailable(
                f"could not load {self._weights}: {self._error}"
            ) from self._error
        return self._model

    def _load(self) -> None:
        try:
            from ultralytics import YOLOWorld

            log.info("loading %s (first run downloads weights)", self._weights)
            self._model = YOLOWorld(self._weights)
            log.info("model ready")
        except Exception as exc:  # noqa: BLE001 - reported to the client verbatim
            log.exception("model load failed")
            self._error = exc
        finally:
            self._ready.set()

    def detect(
        self,
        image: Image.Image,
        prompts: list[str] | None = None,
        confidence: float = DEFAULT_CONFIDENCE,
    ) -> list[Detection]:
        """Detect `prompts` in `image`. Blocking — call from a worker thread."""
        model = self._ensure_model()
        active = tuple(p.strip() for p in (prompts or []) if p.strip()) or DEFAULT_PROMPTS

        # set_classes mutates the model, so inference is serialised.
        with self._infer_lock:
            if active != self._active_prompts:
                model.set_classes(list(active))
                self._active_prompts = active
            results = model.predict(image, conf=confidence, iou=NMS_IOU, verbose=False)

        detections: list[Detection] = []
        for result in results:
            for box in result.boxes:
                idx = int(box.cls.item())
                detections.append(
                    Detection(
                        label=active[idx] if idx < len(active) else f"class {idx}",
                        confidence=float(box.conf.item()),
                        box=tuple(float(v) for v in box.xyxy[0].tolist()),
                    )
                )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections
