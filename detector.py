"""YOLO object detector wrapper (Ultralytics)."""

from ultralytics import YOLO


class Detector:
    def __init__(self, model_path: str, conf: float = 0.35):
        self.model = YOLO(model_path)
        self.conf = conf

    def detect(self, image_bgr, only_classes=None):
        """Return a list of dicts: {"class", "confidence", "box": [x1, y1, x2, y2]}."""
        result = self.model(image_bgr, conf=self.conf, verbose=False)[0]
        wanted = {c.lower() for c in only_classes} if only_classes else None
        detections = []
        for box in result.boxes:
            name = result.names[int(box.cls[0])].replace(" ", "_")
            if wanted and name.lower() not in wanted:
                continue
            detections.append(
                {
                    "class": name,
                    "confidence": float(box.conf[0]),
                    "box": [float(v) for v in box.xyxy[0].tolist()],
                }
            )
        return detections


class OpenVocabDetector:
    """YOLO-World: detects any object by text name (e.g. "cutting machine")."""

    def __init__(self, model_path: str):
        from ultralytics import YOLOWorld

        self.model = YOLOWorld(model_path)
        self._classes = None

    def detect(self, image_bgr, names, conf: float = 0.2):
        names = list(names)
        if names != self._classes:
            self.model.set_classes(names)
            self._classes = names
        result = self.model.predict(image_bgr, conf=conf, verbose=False)[0]
        detections = []
        for box in result.boxes:
            detections.append(
                {
                    "class": result.names[int(box.cls[0])].strip().replace(" ", "_"),
                    "confidence": float(box.conf[0]),
                    "box": [float(v) for v in box.xyxy[0].tolist()],
                }
            )
        return detections
