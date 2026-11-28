"""HTTP service used by the Next.js app.

Run:   uvicorn api:app --host 0.0.0.0 --port 8000
Env:   API_KEY       optional; if set, requests must send header X-API-Key
       MEASURE_SCENE indoor|outdoor (default from config.py)
       MEASURE_SIZE  small|base|large
       PRELOAD       "false" to skip loading the models at startup (default: load them)

POST /measure   multipart/form-data
    file     image (required)
    targets  comma separated object names, e.g. "cutting machine, ladder" (optional;
             if empty, the long DEFAULT_TARGETS list from config.py is searched)
    scene    indoor|outdoor (optional)
    hfov     camera horizontal field of view in degrees (optional)

Response: one entry per worker (worker_1, worker_2, ...); each is a list of objects with the
    distance (meters) from that worker, nearest first. Object ids are the same for every worker.
    {"worker_1": [{"object": "ladder_1", "distance in meter": 0.9}, ...],
     "worker_2": [{"object": "ladder_1", "distance in meter": 1.7}, ...]}
    {} if no worker was found.
"""

import hmac
import io
import os
import threading
from collections import defaultdict
from contextlib import asynccontextmanager

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from PIL import Image, ImageOps

import config
from depth_estimator import DepthEstimator
from detector import OpenVocabDetector
from geometry import distance_3d, focal_length_px, object_depth, point_3d

API_KEY = os.getenv("API_KEY")
MAX_BYTES = 20 * 1024 * 1024
MAX_TARGETS = 15        # names accepted from the caller
MAX_OBJECTS = 40        # most objects (not workers) kept per photo
MAX_WORKERS = 10
OBJECT_FLOOR_CONF = 0.03  # weakest detection ever considered
MIN_OBJECTS = 3           # if fewer objects pass OPEN_VOCAB_CONF, keep the best 3 anyway

FALLBACK_NAMES = list(getattr(config, "PERSON_FALLBACK_NAMES",
                              ["worker", "person's legs", "hands wearing work gloves"]))
FALLBACK_CONF = getattr(config, "PERSON_FALLBACK_CONF", 0.25)

_lock = threading.Lock()  # models are shared, run one inference at a time
_detector = None
_depth = {}


def get_detector():
    global _detector
    if _detector is None:
        _detector = OpenVocabDetector(config.OPEN_VOCAB_MODEL)
    return _detector


def get_depth(scene: str):
    size = os.getenv("MEASURE_SIZE", config.DEFAULT_SIZE)
    key = (scene, size)
    if key not in _depth:
        _depth[key] = DepthEstimator(config.DEPTH_MODELS[key])
    return _depth[key], config.DEPTH_MODELS[key]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load everything now so the first real request is not slow (and does not time out).
    if os.getenv("PRELOAD", "true").lower() != "false":
        scene = os.getenv("MEASURE_SCENE", config.DEFAULT_SCENE)
        names = list(config.DEFAULT_TARGETS) + ["person"]
        blank = np.zeros((64, 64, 3), dtype=np.uint8)
        with _lock:
            get_detector().detect(blank, names, config.OPEN_VOCAB_CONF)
            get_depth(scene)
    yield


app = FastAPI(title="Leoshe distance measurement service", lifespan=lifespan)


def verify_key(x_api_key: str | None = Header(default=None)):
    if API_KEY and not (x_api_key and hmac.compare_digest(x_api_key, API_KEY)):
        raise HTTPException(status_code=401, detail="Invalid API key")


@app.get("/health")
def health():
    return {"status": "ok"}


def _clean_targets(raw: str | None):
    """Returns (names, custom). custom is False when the default list is used."""
    names = []
    for t in (raw or "").split(","):
        t = " ".join(t.strip().lower().split())
        if t and t not in ("person", "worker", "people") and t not in names:
            names.append(t)
    if names:
        return names[:MAX_TARGETS], True
    return list(config.DEFAULT_TARGETS), False


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@app.post("/measure", dependencies=[Depends(verify_key)])
def measure(
    file: UploadFile = File(...),
    targets: str | None = Form(default=None),
    scene: str | None = Form(default=None),
    hfov: float | None = Form(default=None),
):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image too large")
    try:
        pil = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image")

    scene = scene if scene in ("indoor", "outdoor") else os.getenv(
        "MEASURE_SCENE", config.DEFAULT_SCENE)
    if scene not in ("indoor", "outdoor"):
        scene = config.DEFAULT_SCENE
    hfov = hfov if hfov and 20 <= hfov <= 180 else config.DEFAULT_HFOV_DEG
    names, _ = _clean_targets(targets)

    w, h = pil.size
    bgr = np.asarray(pil)[:, :, ::-1].copy()

    with _lock:
        # Detect with a very low floor, then filter below: people need OPEN_VOCAB_CONF,
        # objects need OPEN_VOCAB_CONF too, but if that leaves too few we top up with the
        # best weaker ones (down to OBJECT_FLOOR_CONF) so the result is never empty.
        raw = get_detector().detect(bgr, names + ["person"], OBJECT_FLOOR_CONF)
        detections = [d for d in raw if d["class"] == "person"
                      and d["confidence"] >= config.OPEN_VOCAB_CONF]
        weak = sorted((d for d in raw if d["class"] != "person"),
                      key=lambda d: d["confidence"], reverse=True)
        strong = [d for d in weak if d["confidence"] >= config.OPEN_VOCAB_CONF]
        detections += strong if len(strong) >= MIN_OBJECTS else weak[:MIN_OBJECTS]
        for det in detections:
            det["partly_visible"] = False

        # Close-up with no full person (hands, legs only): try the fallback names.
        if not any(d["class"] == "person" for d in detections):
            fallback = get_detector().detect(bgr, FALLBACK_NAMES, FALLBACK_CONF)
            fallback.sort(key=lambda d: d["confidence"], reverse=True)
            kept = []
            for det in fallback:
                if all(_iou(det["box"], k["box"]) < 0.5 for k in kept):
                    det["class"] = "person"
                    det["partly_visible"] = True
                    kept.append(det)
            detections += kept[:2]

        depth_model, _ = get_depth(scene)
        depth = depth_model.predict(pil)

    workers = [d for d in detections if d["class"] == "person"]
    others = [d for d in detections if d["class"] != "person"]
    workers.sort(key=lambda d: d["confidence"], reverse=True)
    others.sort(key=lambda d: d["confidence"], reverse=True)
    # The same thing is often found under several names (e.g. "barrel" + "fuel tank" on one
    # box). Keep only the most confident name for each place.
    unique = []
    for d in others:
        if all(_iou(d["box"], k["box"]) < 0.5 for k in unique):
            unique.append(d)
    others = unique
    detections = workers[:MAX_WORKERS] + others[:MAX_OBJECTS]

    fx = fy = focal_length_px(w, hfov)
    cx, cy = w / 2.0, h / 2.0

    # 3D point (meters) of every detection, with ids like "rebar_1", "worker_1".
    counters = defaultdict(int)
    workers_pts, objects_pts = [], []
    for det in detections:
        is_worker = det["class"] == "person"
        label = "worker" if is_worker else det["class"].replace(" ", "_")
        counters[label] += 1
        u = (det["box"][0] + det["box"][2]) / 2.0
        v = (det["box"][1] + det["box"][3]) / 2.0
        z = object_depth(depth, det["box"])
        item = (f"{label}_{counters[label]}", point_3d(u, v, z, fx, fy, cx, cy))
        (workers_pts if is_worker else objects_pts).append(item)

    # Only the person -> object distances, nearest first.
    # One worker: [{"object", "distance in meter"}, ...]
    # Several workers: same items plus a "person" key telling which worker it is.
    result = {}
    for worker_id, wp in workers_pts:
        items = [{"object": obj_id,
                  "distance in meter": round(distance_3d(wp, op), 2)}
                 for obj_id, op in objects_pts]
        items.sort(key=lambda e: e["distance in meter"])
        result[worker_id] = items
    return result