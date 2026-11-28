"""Estimate object distances from a single image.

Usage:
    python measure.py path/to/image.jpg
    python measure.py image.jpg --scene outdoor --warn-distance 1.5
    python measure.py image.jpg --extra "cutting_machine=300,330,520,520"

Outputs (in the --out-dir folder, default "output"):
    <name>_annotated.jpg   image with boxes, distances and lines between objects
    <name>_depth.png       colored depth map (bright = near) for debugging
    <name>_distances.json  all numbers, ready to send to Gemini
"""

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import config
from depth_estimator import DepthEstimator
from detector import Detector
from geometry import distance_3d, focal_length_px, object_depth, point_3d


def parse_args():
    p = argparse.ArgumentParser(description="Estimate object distances from one image.")
    p.add_argument("image", help="Path to the input image")
    p.add_argument("--out-dir", default="output", help="Folder for results")
    p.add_argument("--scene", choices=["indoor", "outdoor"], default=config.DEFAULT_SCENE)
    p.add_argument("--size", choices=["small", "base", "large"], default=config.DEFAULT_SIZE)
    p.add_argument("--yolo-model", default=config.DEFAULT_YOLO_MODEL)
    p.add_argument("--conf", type=float, default=config.DEFAULT_CONF)
    p.add_argument("--hfov", type=float, default=config.DEFAULT_HFOV_DEG,
                   help="Camera horizontal field of view in degrees")
    p.add_argument("--warn-distance", type=float, default=config.DEFAULT_WARN_DISTANCE_M,
                   help="Warn when a person is closer than this (m) to another object")
    p.add_argument("--classes", nargs="*", default=None,
                   help="Only keep these detected class names, e.g. --classes person truck")
    p.add_argument("--extra", action="append", default=[],
                   help='Manual box: "name=x1,y1,x2,y2" (repeatable). '
                        "Use it for objects YOLO does not know, like a cutting machine.")
    args = p.parse_args()

    manual = []
    for item in args.extra:
        try:
            name, coords = item.split("=")
            x1, y1, x2, y2 = [float(v) for v in coords.split(",")]
            manual.append((name.strip().replace(" ", "_"), [x1, y1, x2, y2]))
        except ValueError:
            p.error(f'Bad --extra value "{item}". Use name=x1,y1,x2,y2')
    args.extra = manual
    return args


def draw_results(bgr, objects, pairs, warned_pairs):
    out = bgr.copy()
    scale = max(out.shape[:2]) / 1000.0
    thick = max(1, int(round(2 * scale)))
    font_scale = max(0.45, 0.6 * scale)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def put_label(text, x, y, color):
        (tw, th), base = cv2.getTextSize(text, font, font_scale, thick)
        x = int(max(0, min(x, out.shape[1] - tw - 2)))
        y = int(max(th + 4, y))
        cv2.rectangle(out, (x, y - th - 4), (x + tw + 4, y + base), color, -1)
        cv2.putText(out, text, (x + 2, y - 2), font, font_scale, (255, 255, 255), thick,
                    cv2.LINE_AA)

    # Lines between objects: all pairs for small scenes, otherwise only warnings.
    draw_all = len(objects) <= 5
    by_id = {o["id"]: o for o in objects}
    for pair in pairs:
        is_warn = (pair["a"], pair["b"]) in warned_pairs
        if not (draw_all or is_warn):
            continue
        a, b = by_id[pair["a"]], by_id[pair["b"]]
        pa = tuple(int(v) for v in a["_center_px"])
        pb = tuple(int(v) for v in b["_center_px"])
        color = (0, 0, 255) if is_warn else (0, 200, 255)
        cv2.line(out, pa, pb, color, thick, cv2.LINE_AA)
        mid = ((pa[0] + pb[0]) // 2, (pa[1] + pb[1]) // 2)
        put_label(f'{pair["distance_m"]:.1f} m', mid[0], mid[1], color)

    for o in objects:
        x1, y1, x2, y2 = [int(v) for v in o["box"]]
        color = (0, 160, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        put_label(f'{o["id"]} {o["camera_distance_m"]:.1f} m', x1, y1, color)
    return out


def depth_to_color(depth):
    lo, hi = float(depth.min()), float(depth.max())
    norm = (depth - lo) / max(hi - lo, 1e-6)
    near_bright = (255 * (1.0 - norm)).astype(np.uint8)
    return cv2.applyColorMap(near_bright, cv2.COLORMAP_INFERNO)


def main():
    args = parse_args()
    image_path = Path(args.image)
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        sys.exit(f"Could not read image: {image_path}")
    h, w = bgr.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    print("1/3 Detecting objects...")
    detections = Detector(args.yolo_model, args.conf).detect(bgr, args.classes)
    for name, box in args.extra:
        detections.append({"class": name, "confidence": 1.0, "box": box})
    if not detections:
        sys.exit("No objects found. Try a lower --conf, another --yolo-model, or add --extra boxes.")

    print("2/3 Estimating depth (first run downloads the model)...")
    model_id = config.DEPTH_MODELS[(args.scene, args.size)]
    depth = DepthEstimator(model_id).predict(pil)

    print("3/3 Computing distances...")
    fx = fy = focal_length_px(w, args.hfov)
    cx, cy = w / 2.0, h / 2.0

    counters = defaultdict(int)
    objects = []
    for det in detections:
        counters[det["class"]] += 1
        x1, y1, x2, y2 = det["box"]
        u, v = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        z = object_depth(depth, det["box"])
        point = point_3d(u, v, z, fx, fy, cx, cy)
        objects.append({
            "id": f'{det["class"]}_{counters[det["class"]]}',
            "class": det["class"],
            "confidence": round(det["confidence"], 3),
            "box": [round(c, 1) for c in det["box"]],
            "depth_m": round(z, 2),
            "camera_distance_m": round(float(np.linalg.norm(point)), 2),
            "_point": point,
            "_center_px": (u, v),
        })

    pairs, warned_pairs, warnings = [], set(), []
    for a, b in itertools.combinations(objects, 2):
        d = distance_3d(a["_point"], b["_point"])
        pairs.append({"a": a["id"], "b": b["id"], "distance_m": round(d, 2)})
        one_person = (a["class"] == "person") != (b["class"] == "person")
        if one_person and d < args.warn_distance:
            warned_pairs.add((a["id"], b["id"]))
            warnings.append(f'{a["id"]} and {b["id"]} are {d:.2f} m apart '
                            f'(limit {args.warn_distance} m)')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem

    cv2.imwrite(str(out_dir / f"{stem}_annotated.jpg"),
                draw_results(bgr, objects, pairs, warned_pairs))
    cv2.imwrite(str(out_dir / f"{stem}_depth.png"), depth_to_color(depth))

    clean_objects = [{k: v for k, v in o.items() if not k.startswith("_")} for o in objects]
    report = {
        "image": image_path.name,
        "settings": {"depth_model": model_id, "hfov_deg": args.hfov,
                     "warn_distance_m": args.warn_distance},
        "objects": clean_objects,
        "pairs": pairs,
        "warnings": warnings,
        "note": "Distances are estimates (about +/-15-20%). Pair distances assume the given hfov.",
    }
    json_path = out_dir / f"{stem}_distances.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nSaved results in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
