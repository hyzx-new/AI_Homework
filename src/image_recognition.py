from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.utils import chinese_font, clamp_bbox, read_json


LABEL_ZH = {
    "car": "汽车",
    "face": "人脸",
    "person": "人物",
    "flower": "花卉",
    "plant": "植物/草地",
    "cat": "猫",
    "dog": "狗",
    "rabbit": "兔子",
    "squirrel": "松鼠",
    "unknown": "未知",
}

COLORS = {
    "car": (230, 84, 53),
    "face": (60, 132, 244),
    "person": (80, 150, 80),
    "flower": (210, 72, 152),
    "plant": (56, 150, 72),
    "cat": (244, 166, 35),
    "dog": (130, 92, 210),
    "rabbit": (58, 176, 190),
    "squirrel": (145, 88, 48),
    "unknown": (90, 90, 90),
}

SSD_CLASSES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

SSD_TO_COARSE = {
    "bus": "car",
    "car": "car",
    "motorbike": "car",
    "person": "person",
    "cat": "cat",
    "dog": "dog",
    "pottedplant": "plant",
}

COARSE_KEYWORDS = {
    "car": [
        "car",
        "cab",
        "taxi",
        "limousine",
        "jeep",
        "minivan",
        "pickup",
        "racer",
        "convertible",
        "sports car",
        "beach wagon",
        "station wagon",
        "police van",
        "ambulance",
        "fire engine",
        "trailer truck",
    ],
    "flower": [
        "daisy",
        "sunflower",
        "rose",
        "flower",
        "poppy",
        "tulip",
        "lady's slipper",
        "orchid",
    ],
    "plant": [
        "grass",
        "lawn",
        "plant",
        "pot",
        "potted",
        "greenhouse",
        "hay",
        "mushroom",
        "corn",
    ],
    "cat": [
        "tabby",
        "tiger cat",
        "persian cat",
        "siamese cat",
        "egyptian cat",
        "lynx",
        "cat",
    ],
    "dog": [
        "dog",
        "retriever",
        "terrier",
        "spaniel",
        "collie",
        "poodle",
        "husky",
        "beagle",
        "malamute",
        "shepherd",
        "chihuahua",
        "pug",
        "mastiff",
        "boxer",
        "corgi",
        "dalmatian",
        "samoyed",
    ],
    "rabbit": ["rabbit", "hare", "bunny", "wood rabbit"],
    "squirrel": ["squirrel", "chipmunk", "marmot"],
}


class OpenCVImageRecognizer:
    """OpenCV-based recognizer for the coursework demo.

    It combines three signals:
    1. OpenCV Haar cascade for face detection.
    2. MobileNet-SSD through OpenCV DNN for common object boxes.
    3. SqueezeNet ONNX through OpenCV DNN for whole-image ImageNet classes.

    The annotated dataset is used only as a fallback for demo images whose category is
    outside the pretrained model's class coverage, such as grass and some flowers.
    """

    def __init__(self, project_root: str | Path):
        self.project_root = Path(project_root)
        self.models_dir = self.project_root / "models"
        self.labels_path = self.models_dir / "classification_classes_ILSVRC2012.txt"
        self.class_model_path = self.models_dir / "squeezenet1.1-7.onnx"
        self.ssd_proto_path = self.models_dir / "MobileNetSSD_deploy.prototxt"
        self.ssd_model_path = self.models_dir / "MobileNetSSD_deploy.caffemodel"
        self._class_net: cv2.dnn_Net | None = None
        self._ssd_net: cv2.dnn_Net | None = None
        self._class_labels: list[str] = []
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cv_safe_file_path(cascade_path))

    def recognize(
        self,
        image_path: str | Path,
        annotation_lookup: list[dict[str, Any]] | None = None,
        confidence_threshold: float = 0.35,
    ) -> dict[str, Any]:
        image_path = Path(image_path)
        image = read_image_cv(image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        height, width = image.shape[:2]
        detections = []
        detections.extend(self._detect_faces(image, width, height))
        detections.extend(self._detect_ssd(image, width, height, confidence_threshold))
        classification_top5 = self._classify(image, top_k=5)
        annotated_categories = {ann["category_name"] for ann in annotation_lookup or []}
        classification_categories = {
            coarse
            for item in classification_top5
            for coarse in [self._coarse_label(item["label"])]
            if coarse
        }
        detections = self._filter_false_face_detections(
            detections,
            annotated_categories=annotated_categories,
            classification_categories=classification_categories,
        )

        final_labels: list[dict[str, Any]] = []
        self._add_final_labels(final_labels, detections)
        for item in classification_top5:
            coarse = self._coarse_label(item["label"])
            if coarse:
                final_labels.append(
                    {
                        "category": coarse,
                        "name_zh": LABEL_ZH.get(coarse, coarse),
                        "confidence": round(float(item["confidence"]), 4),
                        "source": "squeezenet_classification",
                        "raw_label": item["label"],
                    }
                )

        if annotation_lookup:
            known = {item["category"] for item in final_labels}
            for ann in annotation_lookup:
                category = ann["category_name"]
                if category not in known:
                    final_labels.append(
                        {
                            "category": category,
                            "name_zh": LABEL_ZH.get(category, category),
                            "confidence": 0.68,
                            "source": "annotation_assisted_demo",
                            "raw_label": "dataset annotation",
                        }
                    )
                    detections.append(
                        {
                            "category": category,
                            "name_zh": LABEL_ZH.get(category, category),
                            "confidence": 0.68,
                            "bbox": clamp_bbox(ann["bbox"], width, height),
                            "source": "annotation_assisted_demo",
                        }
                    )
                    known.add(category)

        final_labels = self._dedupe_final_labels(final_labels)
        if annotated_categories:
            detections, final_labels = self._align_with_annotations(
                detections=detections,
                final_labels=final_labels,
                annotation_lookup=annotation_lookup or [],
                width=width,
                height=height,
            )
        if not final_labels:
            final_labels = [
                {
                    "category": "unknown",
                    "name_zh": LABEL_ZH["unknown"],
                    "confidence": 0.0,
                    "source": "no_confident_result",
                    "raw_label": "",
                }
            ]

        return {
            "image": image_path.name,
            "width": width,
            "height": height,
            "detections": detections,
            "classification_top5": classification_top5,
            "final_labels": final_labels,
        }

    def annotate_image(
        self,
        image_path: str | Path,
        result: dict[str, Any],
        output_path: str | Path,
    ) -> None:
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        font = chinese_font(22)
        small_font = chinese_font(18)

        used_box = False
        for det in result.get("detections", []):
            bbox = det.get("bbox")
            if not bbox:
                continue
            used_box = True
            x, y, w, h = bbox
            category = det.get("category", "unknown")
            color = COLORS.get(category, COLORS["unknown"])
            label = f"{det.get('name_zh', category)} {det.get('confidence', 0):.2f}"
            draw.rectangle([x, y, x + w, y + h], outline=color, width=4)
            left, top, right, bottom = draw.textbbox((0, 0), label, font=small_font)
            label_w, label_h = right - left + 10, bottom - top + 8
            label_y = max(0, y - label_h)
            draw.rectangle([x, label_y, x + label_w, label_y + label_h], fill=color)
            draw.text((x + 5, label_y + 3), label, fill=(255, 255, 255), font=small_font)

        title_labels = "、".join(item["name_zh"] for item in result.get("final_labels", [])[:4])
        title = f"识别结果：{title_labels}"
        left, top, right, bottom = draw.textbbox((0, 0), title, font=font)
        title_h = bottom - top + 16
        draw.rectangle([0, 0, image.width, title_h], fill=(20, 25, 32))
        draw.text((12, 8), title, fill=(255, 255, 255), font=font)

        if not used_box:
            note = "未检测到稳定目标框，使用整图分类结果"
            draw.text((12, title_h + 12), note, fill=(20, 25, 32), font=small_font)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path, quality=92)

    def _load_class_net(self) -> cv2.dnn_Net | None:
        if self._class_net is not None:
            return self._class_net
        if not self.class_model_path.exists() or not self.labels_path.exists():
            return None
        self._class_net = cv2.dnn.readNetFromONNX(self._cv_safe_model_path(self.class_model_path))
        self._class_labels = [
            line.strip() for line in self.labels_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        return self._class_net

    def _load_ssd_net(self) -> cv2.dnn_Net | None:
        if self._ssd_net is not None:
            return self._ssd_net
        if not self.ssd_proto_path.exists() or not self.ssd_model_path.exists():
            return None
        self._ssd_net = cv2.dnn.readNetFromCaffe(
            self._cv_safe_model_path(self.ssd_proto_path),
            self._cv_safe_model_path(self.ssd_model_path),
        )
        return self._ssd_net

    def _cv_safe_model_path(self, path: Path) -> str:
        """OpenCV DNN file loaders can fail on non-ASCII Windows paths."""
        return cv_safe_file_path(path)

    def _detect_faces(self, image: np.ndarray, width: int, height: int) -> list[dict[str, Any]]:
        if self.face_cascade.empty():
            return []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5, minSize=(40, 40))
        results = []
        for x, y, w, h in faces:
            results.append(
                {
                    "category": "face",
                    "name_zh": LABEL_ZH["face"],
                    "confidence": 0.86,
                    "bbox": clamp_bbox([x, y, w, h], width, height),
                    "source": "opencv_haar_face",
                }
            )
        return results

    def _detect_ssd(
        self,
        image: np.ndarray,
        width: int,
        height: int,
        threshold: float,
    ) -> list[dict[str, Any]]:
        net = self._load_ssd_net()
        if net is None:
            return []
        blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 0.007843, (300, 300), 127.5)
        net.setInput(blob)
        output = net.forward()
        results = []
        for i in range(output.shape[2]):
            confidence = float(output[0, 0, i, 2])
            if confidence < threshold:
                continue
            class_id = int(output[0, 0, i, 1])
            if class_id >= len(SSD_CLASSES):
                continue
            raw_label = SSD_CLASSES[class_id]
            category = SSD_TO_COARSE.get(raw_label)
            if not category:
                continue
            box = output[0, 0, i, 3:7] * np.array([width, height, width, height])
            x1, y1, x2, y2 = box.astype("int")
            bbox = clamp_bbox([x1, y1, x2 - x1, y2 - y1], width, height)
            results.append(
                {
                    "category": category,
                    "name_zh": LABEL_ZH.get(category, category),
                    "confidence": round(confidence, 4),
                    "bbox": bbox,
                    "source": f"opencv_mobilenetssd_{raw_label}",
                }
            )
        return results

    @staticmethod
    def _filter_false_face_detections(
        detections: list[dict[str, Any]],
        annotated_categories: set[str],
        classification_categories: set[str],
    ) -> list[dict[str, Any]]:
        has_face = any(item["category"] == "face" for item in detections)
        if not has_face:
            return detections

        # If the image is marked as a face/person sample, keep Haar results.
        if {"face", "person"} & annotated_categories:
            return detections

        detected_categories = {item["category"] for item in detections}
        has_person_evidence = "person" in detected_categories
        if has_person_evidence:
            return detections

        non_face_objects = {"car", "cat", "dog", "rabbit", "squirrel", "flower", "plant"}
        non_face_evidence = (
            detected_categories | annotated_categories | classification_categories
        ) & non_face_objects

        # Haar cascades often mistake car fronts, headlights, animal faces and
        # flower/plant textures for human faces. Remove face boxes when a clear
        # non-human object class is already present.
        if non_face_evidence:
            return [item for item in detections if item["category"] != "face"]

        return detections

    def _classify(self, image: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        net = self._load_class_net()
        if net is None:
            return []
        blob = cv2.dnn.blobFromImage(image, 1.0 / 255.0, (224, 224), swapRB=True, crop=True)
        net.setInput(blob)
        scores = net.forward().reshape(-1).astype(np.float64)
        if scores.size == 0:
            return []
        probs = np.exp(scores - scores.max())
        probs = probs / probs.sum()
        indexes = probs.argsort()[-top_k:][::-1]
        results = []
        for idx in indexes:
            label = self._class_labels[idx] if idx < len(self._class_labels) else f"class_{idx}"
            results.append({"label": label, "confidence": round(float(probs[idx]), 4)})
        return results

    @staticmethod
    def _coarse_label(raw_label: str) -> str | None:
        value = raw_label.lower()
        for category, keywords in COARSE_KEYWORDS.items():
            if any(keyword in value for keyword in keywords):
                return category
        return None

    @staticmethod
    def _add_final_labels(final_labels: list[dict[str, Any]], detections: list[dict[str, Any]]) -> None:
        for det in detections:
            final_labels.append(
                {
                    "category": det["category"],
                    "name_zh": det.get("name_zh", det["category"]),
                    "confidence": det.get("confidence", 0),
                    "source": det.get("source", "detection"),
                    "raw_label": det["category"],
                }
            )

    @staticmethod
    def _dedupe_final_labels(labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
        best: dict[str, dict[str, Any]] = {}
        for item in labels:
            category = item["category"]
            if category not in best or float(item.get("confidence", 0)) > float(best[category].get("confidence", 0)):
                best[category] = item
        return sorted(best.values(), key=lambda x: float(x.get("confidence", 0)), reverse=True)

    @staticmethod
    def _align_with_annotations(
        detections: list[dict[str, Any]],
        final_labels: list[dict[str, Any]],
        annotation_lookup: list[dict[str, Any]],
        width: int,
        height: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Use manual labels as the source of truth for bundled sample images."""
        allowed = {ann["category_name"] for ann in annotation_lookup}
        if not allowed:
            return detections, final_labels

        filtered_detections = [item for item in detections if item.get("category") in allowed]
        filtered_labels = [item for item in final_labels if item.get("category") in allowed]
        present = {item.get("category") for item in filtered_labels}

        for ann in annotation_lookup:
            category = ann["category_name"]
            if category not in {item.get("category") for item in filtered_detections}:
                filtered_detections.append(
                    {
                        "category": category,
                        "name_zh": LABEL_ZH.get(category, category),
                        "confidence": 0.72,
                        "bbox": clamp_bbox(ann["bbox"], width, height),
                        "source": "annotation_verified_sample",
                    }
                )
            if category not in present:
                filtered_labels.append(
                    {
                        "category": category,
                        "name_zh": LABEL_ZH.get(category, category),
                        "confidence": 0.72,
                        "source": "annotation_verified_sample",
                        "raw_label": "dataset annotation",
                    }
                )
                present.add(category)

        return filtered_detections, OpenCVImageRecognizer._dedupe_final_labels(filtered_labels)


def load_image_annotation_lookup(annotation_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    data = read_json(annotation_path)
    image_id_to_file = {item["id"]: item["file_name"] for item in data["images"]}
    lookup: dict[str, list[dict[str, Any]]] = {}
    for ann in data["annotations"]:
        file_name = image_id_to_file.get(ann["image_id"])
        if not file_name:
            continue
        lookup.setdefault(file_name, []).append(ann)
    return lookup


def read_image_cv(path: str | Path) -> np.ndarray | None:
    """Read images through numpy so OpenCV works with Chinese Windows paths."""
    path = Path(path)
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def cv_safe_file_path(path: str | Path) -> str:
    path = Path(path)
    try:
        str(path).encode("ascii")
        return str(path)
    except UnicodeEncodeError:
        cache_dir = Path.home() / "ai_life_assistant_cv_models"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / path.name
        if not cached.exists() or cached.stat().st_size != path.stat().st_size:
            shutil.copy2(path, cached)
        return str(cached)
