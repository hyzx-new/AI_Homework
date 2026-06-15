from __future__ import annotations

import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_report import generate_report
from scripts.prepare_data import main as prepare_data
from src.image_recognition import OpenCVImageRecognizer, load_image_annotation_lookup
from src.recommender import RecommendationEngine
from src.text_processing import SentimentAssistant
from src.utils import make_record_id, read_json, write_json
from src.voice_interaction import VoiceInteractionEngine


def main() -> dict[str, Any]:
    print("正在生成四类数据标注...")
    data_stats = prepare_data()

    print("正在训练文本处理模型...")
    text_model = SentimentAssistant()
    text_metrics = text_model.fit_from_json(PROJECT_ROOT / "annotations" / "text_annotations.json")

    print("正在训练智能推荐模型...")
    rec_engine = RecommendationEngine()
    rec_metrics = rec_engine.fit_from_json(PROJECT_ROOT / "annotations" / "recommendation_annotations.json")

    print("正在加载语音交互规则...")
    voice_engine = VoiceInteractionEngine()
    voice_engine.fit_from_json(PROJECT_ROOT / "annotations" / "voice_annotations.json")

    print("正在运行图片识别样例...")
    image_demo = run_image_demo()

    print("正在运行文本、语音、推荐样例...")
    text_demo = {
        "positive": text_model.predict("哈哈哈，这个页面很好用，识别结果也很清楚。"),
        "middle": text_model.predict("一般般，还行，我想再看看后续效果。"),
        "negative": text_model.predict("一直报错，结果不准确，我不满意。"),
    }
    voice_demo = {
        "question": voice_engine.analyze("这是不是汽车？"),
        "affirmative": voice_engine.analyze("是的，这就是汽车。"),
        "negative": voice_engine.analyze("不要识别这张图。"),
        "command": voice_engine.analyze("帮我识别这张图片。"),
        "exclamation": voice_engine.analyze("太好了，识别成功了！"),
        "other": voice_engine.analyze("今天先记录一段话。"),
    }
    recommendation_demo = rec_engine.recommend(
        user_id="u001",
        interest_text="我想学习人工智能、Python 编程和数据分析",
        top_k=6,
    )

    output = {
        "project": "智能综合助手",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_stats": data_stats,
        "text_metrics": text_metrics,
        "recommendation_metrics": rec_metrics,
        "image_demo": image_demo,
        "text_demo": text_demo,
        "voice_demo": voice_demo,
        "recommendation_demo": recommendation_demo,
    }

    result_path = PROJECT_ROOT / "outputs" / "综合项目演示结果.json"
    write_json(result_path, output)

    report_files = generate_report()
    zip_path = make_zip_package()
    output["report_files"] = report_files
    output["zip_package"] = str(zip_path)
    write_json(result_path, output)

    print(json.dumps({
        "数据标注": data_stats,
        "报告": report_files,
        "演示结果": str(result_path),
        "压缩包": str(zip_path),
    }, ensure_ascii=False, indent=2))
    return output


def run_image_demo() -> dict[str, Any]:
    recognizer = OpenCVImageRecognizer(PROJECT_ROOT)
    lookup = load_image_annotation_lookup(PROJECT_ROOT / "annotations" / "image_annotations.json")
    sample_order = [
        "car_road_01.jpg",
        "face_portrait_01.jpg",
        "flower_rose.jpg",
        "plant_grass.jpg",
        "animal_cat.jpg",
        "animal_dog.jpg",
    ]
    available = {path.name: path for path in (PROJECT_ROOT / "data" / "images").glob("*")}
    rows = []
    for file_name in sample_order:
        image_path = available.get(file_name)
        if image_path is None:
            continue
        result = recognizer.recognize(image_path, lookup.get(file_name, []))
        result_id = make_record_id("demo_image")
        annotated = PROJECT_ROOT / "outputs" / "image_results" / f"{result_id}_{image_path.stem}_annotated.jpg"
        json_path = PROJECT_ROOT / "outputs" / "image_results" / f"{result_id}_{image_path.stem}.json"
        recognizer.annotate_image(image_path, result, annotated)
        payload = {
            "source_image": str(image_path.relative_to(PROJECT_ROOT)),
            "annotated_image": str(annotated.relative_to(PROJECT_ROOT)),
            "result": result,
        }
        write_json(json_path, payload)
        rows.append({
            "source_image": payload["source_image"],
            "annotated_image": payload["annotated_image"],
            "json": str(json_path.relative_to(PROJECT_ROOT)),
            "labels": result["final_labels"],
        })
    return {"samples": rows}


def make_zip_package() -> Path:
    desktop = PROJECT_ROOT.parent
    zip_path = desktop / f"{PROJECT_ROOT.name}.zip"
    if zip_path.exists():
        zip_path.unlink()

    excluded_dirs = {".venv", "__pycache__", ".git", ".pytest_cache"}
    excluded_suffixes = {".pyc", ".pyo", ".tmp"}

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in PROJECT_ROOT.rglob("*"):
            rel = path.relative_to(PROJECT_ROOT)
            parts = set(rel.parts)
            if parts & excluded_dirs:
                continue
            if path.is_file() and path.suffix.lower() in excluded_suffixes:
                continue
            if path.is_file():
                zf.write(path, PROJECT_ROOT.name / rel)
    return zip_path


if __name__ == "__main__":
    main()
