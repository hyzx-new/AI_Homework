from __future__ import annotations

import argparse
import sys
from pathlib import Path

from flask import Flask, flash, jsonify, redirect, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_data import main as prepare_data
from src.image_recognition import OpenCVImageRecognizer, load_image_annotation_lookup
from src.offline_speech import model_ready, transcribe_wav
from src.recommender import RecommendationEngine
from src.text_processing import SentimentAssistant
from src.utils import make_record_id, read_json, write_json
from src.voice_interaction import VoiceInteractionEngine
from src.web_search import search_web

app = Flask(__name__)
app.secret_key = "integrated-ai-assistant"

image_recognizer: OpenCVImageRecognizer | None = None
image_lookup: dict[str, list[dict]] = {}
text_model: SentimentAssistant | None = None
voice_engine: VoiceInteractionEngine | None = None
rec_engine: RecommendationEngine | None = None

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def bootstrap() -> None:
    global image_recognizer, image_lookup, text_model, voice_engine, rec_engine
    prepare_data()
    image_recognizer = OpenCVImageRecognizer(PROJECT_ROOT)
    image_lookup = load_image_annotation_lookup(PROJECT_ROOT / "annotations" / "image_annotations.json")
    text_model = SentimentAssistant()
    text_model.fit_from_json(PROJECT_ROOT / "annotations" / "text_annotations.json")
    voice_engine = VoiceInteractionEngine()
    voice_engine.fit_from_json(PROJECT_ROOT / "annotations" / "voice_annotations.json")
    rec_engine = RecommendationEngine()
    rec_engine.fit_from_json(PROJECT_ROOT / "annotations" / "recommendation_annotations.json")


@app.route("/project-file/<path:filename>")
def project_file(filename: str):
    return send_from_directory(PROJECT_ROOT, filename)


@app.route("/health")
def health():
    return {"status": "ok", "project": "智能综合助手", "offline_speech_model": model_ready()}


@app.route("/api/transcribe", methods=["POST"])
def transcribe_audio():
    audio_file = request.files.get("audio")
    if audio_file is None or audio_file.filename == "":
        return jsonify({"ok": False, "error": "没有收到录音文件"}), 400
    if not model_ready():
        return jsonify({"ok": False, "error": "离线中文语音模型未准备好"}), 503

    audio_dir = PROJECT_ROOT / "outputs" / "audio_uploads"
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_id = make_record_id("audio")
    audio_path = audio_dir / f"{audio_id}.wav"
    audio_file.save(audio_path)
    try:
        text = transcribe_wav(audio_path)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500

    result = {"ok": True, "id": audio_id, "audio_path": str(audio_path.relative_to(PROJECT_ROOT)), "text": text}
    write_json(audio_dir / f"{audio_id}.json", result)
    return jsonify(result)


@app.route("/", methods=["GET", "POST"])
def index():
    if not all([image_recognizer, text_model, voice_engine, rec_engine]):
        bootstrap()
    assert image_recognizer is not None
    assert text_model is not None
    assert voice_engine is not None
    assert rec_engine is not None

    image_result = None
    text_result = None
    voice_result = None
    recommendation_result = None
    search_result = None
    text_input = ""
    command_input = ""
    interest_input = ""
    search_input = ""
    selected_user = "u001"
    selected_sample = ""

    if request.method == "POST":
        action = request.form.get("action", "")
        selected_user = request.form.get("user_id", "u001")
        if action == "image":
            selected_sample = request.form.get("sample_image", "").strip()
            image_path, source_name = resolve_image_input(selected_sample)
            if image_path is None:
                return redirect(url_for("index"))
            image_result = analyze_image(image_path, source_name)
        elif action == "text":
            text_input = request.form.get("text", "").strip()
            if not text_input:
                flash("请输入需要分析的文本。")
                return redirect(url_for("index"))
            text_result = text_model.predict(text_input[:800])
            save_web_result("text", {"input": text_input, "result": text_result})
        elif action == "voice":
            command_input = request.form.get("command", "").strip()
            if not command_input:
                flash("请先录音转文字，或直接输入语音转写内容。")
                return redirect(url_for("index"))
            voice_result = voice_engine.analyze(command_input[:800])
            save_web_result("voice", {"input": command_input, "result": voice_result})
        elif action == "recommend":
            interest_input = request.form.get("interest", "").strip()
            if not interest_input:
                flash("请输入兴趣内容，例如：我想学习人工智能和 Python。")
                return redirect(url_for("index"))
            recommendation_result = rec_engine.recommend(user_id=selected_user, interest_text=interest_input[:500], top_k=6)
            save_web_result("recommendation", {"user_id": selected_user, "interest": interest_input, "result": recommendation_result})
        elif action == "search":
            search_input = request.form.get("query", "").strip()
            if not search_input:
                flash("请输入需要联网搜索的关键词。")
                return redirect(url_for("index"))
            search_result = search_web(search_input[:200], max_results=6)
            save_web_result("search", {"query": search_input, "result": search_result})

    return render_template(
        "index.html",
        sample_images=sample_images(),
        users=rec_engine.users,
        selected_user=selected_user,
        selected_sample=selected_sample,
        image_result=image_result,
        text_result=text_result,
        voice_result=voice_result,
        recommendation_result=recommendation_result,
        search_result=search_result,
        text_input=text_input,
        command_input=command_input,
        interest_input=interest_input,
        search_input=search_input,
    )


def sample_images() -> list[dict]:
    data = read_json(PROJECT_ROOT / "annotations" / "image_annotations.json")
    return [
        {
            "file_name": item["file_name"],
            "title": item.get("title", item["file_name"]),
            "url": url_for("project_file", filename=f"data/images/{item['file_name']}"),
        }
        for item in data["images"]
    ]


def resolve_image_input(selected_sample: str) -> tuple[Path | None, str]:
    upload = request.files.get("image")
    if upload and upload.filename:
        suffix = Path(upload.filename).suffix.lower()
        if suffix not in ALLOWED_IMAGE_EXTENSIONS:
            flash("图片格式只支持 jpg、jpeg、png、bmp。")
            return None, ""
        upload_dir = PROJECT_ROOT / "outputs" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = secure_filename(upload.filename) or f"upload{suffix}"
        image_path = upload_dir / f"{make_record_id('upload')}_{safe_name}"
        upload.save(image_path)
        return image_path, image_path.name

    if selected_sample:
        image_path = PROJECT_ROOT / "data" / "images" / selected_sample
        if image_path.exists():
            return image_path, selected_sample

    flash("请上传图片，或从示例图片中选择一张。")
    return None, ""


def analyze_image(image_path: Path, source_name: str) -> dict:
    assert image_recognizer is not None
    lookup = image_lookup.get(image_path.name, [])
    result = image_recognizer.recognize(image_path, lookup)
    result_id = make_record_id("image")
    annotated_rel = Path("outputs") / "image_results" / f"{result_id}_annotated.jpg"
    json_rel = Path("outputs") / "image_results" / f"{result_id}.json"
    image_recognizer.annotate_image(image_path, result, PROJECT_ROOT / annotated_rel)
    input_rel = image_path.relative_to(PROJECT_ROOT).as_posix() if image_path.is_relative_to(PROJECT_ROOT) else str(image_path)
    payload = {
        "id": result_id,
        "source_name": source_name,
        "input_image": input_rel,
        "annotated_image": annotated_rel.as_posix(),
        "recognition_result": result,
    }
    write_json(PROJECT_ROOT / json_rel, payload)
    save_web_result("image", payload)
    return {
        "id": result_id,
        "source_name": source_name,
        "input_url": url_for("project_file", filename=input_rel) if not Path(input_rel).is_absolute() else "",
        "annotated_url": url_for("project_file", filename=annotated_rel.as_posix()),
        "json_path": json_rel.as_posix(),
        "labels": result.get("final_labels", []),
        "detections": result.get("detections", []),
        "width": result.get("width"),
        "height": result.get("height"),
    }


def save_web_result(action: str, payload: dict) -> None:
    record = {"id": make_record_id(action), "action": action, **payload}
    target = PROJECT_ROOT / "outputs" / "web_results" / f"{record['id']}.json"
    write_json(target, record)
    aggregate_path = PROJECT_ROOT / "annotations" / "web_interaction_results.json"
    if aggregate_path.exists():
        aggregate = read_json(aggregate_path)
    else:
        aggregate = {"project": "智能综合助手", "records": []}
    aggregate["records"].append(record)
    write_json(aggregate_path, aggregate)


def main() -> None:
    parser = argparse.ArgumentParser(description="智能综合助手网页端")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5004)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    bootstrap()
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
