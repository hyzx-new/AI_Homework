from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import read_json, write_json


REPORT_TITLE = "《人工智能基础与应用》期末考查报告"
PROJECT_NAME = "智能综合助手"


def generate_report(summary: dict[str, Any] | None = None) -> dict[str, str]:
    report_dir = PROJECT_ROOT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    summary = summary or collect_summary()

    md_path = report_dir / "智能综合助手_期末考查报告.md"
    docx_path = report_dir / "智能综合助手_期末考查报告.docx"
    json_path = report_dir / "智能综合助手_报告摘要.json"

    md_text = build_markdown(summary)
    md_path.write_text(md_text, encoding="utf-8")
    write_json(json_path, summary)

    try:
        build_docx(docx_path, summary)
    except Exception as exc:  # pragma: no cover - fallback for missing office libs
        fallback = report_dir / "docx生成失败说明.txt"
        fallback.write_text(f"未能生成 docx 报告：{exc}\nMarkdown 报告已生成：{md_path.name}\n", encoding="utf-8")

    return {
        "markdown": str(md_path.relative_to(PROJECT_ROOT)),
        "docx": str(docx_path.relative_to(PROJECT_ROOT)) if docx_path.exists() else "",
        "summary_json": str(json_path.relative_to(PROJECT_ROOT)),
    }


def collect_summary() -> dict[str, Any]:
    image_data = read_json(PROJECT_ROOT / "annotations" / "image_annotations.json")
    text_data = read_json(PROJECT_ROOT / "annotations" / "text_annotations.json")
    voice_data = read_json(PROJECT_ROOT / "annotations" / "voice_annotations.json")
    rec_data = read_json(PROJECT_ROOT / "annotations" / "recommendation_annotations.json")

    image_categories = sorted({row["category_name_zh"] for row in image_data["annotations"]})
    text_labels = count_by(text_data["records"], "label_zh")
    voice_intents = count_by(voice_data["records"], "intent_zh")
    voice_acts = count_by(voice_data["records"], "speech_act_zh")

    return {
        "project_name": PROJECT_NAME,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "student": {
            "class_or_serial": "序号",
            "name": "姓名",
            "student_id": "学号",
        },
        "features": ["图像识别", "文本处理", "语音交互", "智能推荐", "联网搜索"],
        "datasets": {
            "image_count": len(image_data["images"]),
            "image_annotation_count": len(image_data["annotations"]),
            "image_categories": image_categories,
            "text_record_count": len(text_data["records"]),
            "text_label_distribution": text_labels,
            "voice_record_count": len(voice_data["records"]),
            "voice_intent_distribution": voice_intents,
            "voice_speech_act_distribution": voice_acts,
            "recommendation_user_count": len(rec_data["users"]),
            "recommendation_item_count": len(rec_data["items"]),
            "recommendation_interaction_count": len(rec_data["interactions"]),
        },
        "annotation_files": [
            "annotations/image_annotations.json",
            "annotations/text_annotations.json",
            "annotations/voice_annotations.json",
            "annotations/recommendation_annotations.json",
            "annotations/dataset_annotations.json",
        ],
        "web_url": "http://127.0.0.1:5004",
        "main_files": [
            "web_app.py",
            "templates/index.html",
            "src/image_recognition.py",
            "src/text_processing.py",
            "src/voice_interaction.py",
            "src/recommender.py",
            "src/web_search.py",
        ],
    }


def count_by(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key, "未标注"))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: item[0]))


def build_markdown(summary: dict[str, Any]) -> str:
    datasets = summary["datasets"]
    lines = [
        f"# {REPORT_TITLE}",
        "",
        f"## 项目名称：{summary['project_name']}",
        "",
        "## 一、项目目标",
        "",
        "本项目设计并实现一个面向日常学习和生活场景的智能综合助手，将图像识别、文本处理、语音交互、智能推荐和联网搜索五个功能整合到同一个网页系统中。系统能够通过真实图片样例完成图像分类与标注，通过中文文本完成情感倾向分析，通过语音录音完成离线识别和语句类型判断，根据用户兴趣给出推荐结果，并按关键词联网查询最新资料。",
        "",
        "## 二、功能设计",
        "",
        "1. 图像识别：支持上传图片或选择项目内真实样例图片，识别汽车、人脸、花草植物、小动物等类别，输出类别、置信度、检测框和标注图。",
        "2. 文本处理：对用户输入的中文短文本进行正向、负向、中间三分类，提取关键词，并给出后续处理建议。",
        "3. 语音交互：网页端支持录音，后端使用 Vosk 离线中文模型转写文字，再分析意图和语句类型。语句类型包括疑问、肯定、否定、指令、感叹、其他。",
        "4. 智能推荐：结合用户画像、兴趣文本、内容标签和交互标注数据，计算推荐分数并展示推荐理由。",
        "5. 联网搜索：输入关键词后请求在线搜索页面，解析并展示搜索结果标题、链接和摘要。",
        "",
        "## 三、数据标注",
        "",
        f"- 图片数量：{datasets['image_count']} 张，图片标注：{datasets['image_annotation_count']} 条。",
        f"- 图片类别：{'、'.join(datasets['image_categories'])}。",
        f"- 文本标注：{datasets['text_record_count']} 条，标签分布：{format_counts(datasets['text_label_distribution'])}。",
        f"- 语音指令标注：{datasets['voice_record_count']} 条，意图分布：{format_counts(datasets['voice_intent_distribution'])}。",
        f"- 语句类型分布：{format_counts(datasets['voice_speech_act_distribution'])}。",
        f"- 推荐数据：{datasets['recommendation_user_count']} 个用户、{datasets['recommendation_item_count']} 个推荐内容、{datasets['recommendation_interaction_count']} 条交互标注。",
        "",
        "标注文件均保存在项目 `annotations` 目录下，包括图片标注、文本标注、语音指令标注、推荐交互标注和综合标注文件。",
        "",
        "## 四、算法实现",
        "",
        "图像识别模块使用 OpenCV 完成图片读取、检测框绘制和结果可视化，结合人脸检测、通用目标检测、图像分类和项目标注辅助规则，降低汽车图片被误判为人脸的问题。文本处理模块使用分词、词袋向量和轻量神经网络分类器，并加入短文本关键词修正，使“哈哈哈”判断为正向，使“一般般、还行”等表达判断为中间，同时将明显粗口和辱骂表达修正为负向。语音交互模块使用网页录音和 Vosk 离线中文识别，并通过关键词、主题词和规则分数判断语音意图与语句类型。智能推荐模块使用用户画像、内容标签、交互行为和矩阵向量分数综合排序。联网搜索模块使用标准库发起 HTTP 请求，解析搜索结果页面并提取标题、链接和摘要。",
        "",
        "## 五、系统运行",
        "",
        f"网页地址：`{summary['web_url']}`",
        "",
        "运行方式：双击 `run_web.bat`，或在命令行中进入项目目录后执行 `.venv\\Scripts\\python.exe web_app.py --host 127.0.0.1 --port 5004`。",
        "",
        "## 六、结果保存",
        "",
        "图片识别结果保存到 `outputs/image_results/`，文本、推荐和搜索等网页交互结果保存到 `outputs/web_results/`，录音文件和转写结果保存到 `outputs/audio_uploads/`，综合交互记录保存到 `annotations/web_interaction_results.json`。",
        "",
        "## 七、总结",
        "",
        "本项目完成了多类人工智能基础应用功能的集成，并扩展了联网资料查询能力，包含数据采集、数据标注、模型处理、网页交互、结果展示和文件保存，能够作为课程期末考查的完整演示项目。",
        "",
        f"生成时间：{summary['generated_at']}",
        "",
    ]
    return "\n".join(lines)


def format_counts(counts: dict[str, int]) -> str:
    return "、".join(f"{key}{value}条" for key, value in counts.items())


def build_docx(path: Path, summary: dict[str, Any]) -> None:
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    styles = doc.styles
    styles["Normal"].font.name = "宋体"
    styles["Normal"].font.size = Pt(11)

    doc.add_heading(REPORT_TITLE, level=0)
    doc.add_paragraph(f"项目名称：{summary['project_name']}")
    doc.add_paragraph("姓名：姓名    学号：学号    序号：序号")
    doc.add_paragraph(f"生成时间：{summary['generated_at']}")

    sections = parse_markdown_sections(build_markdown(summary))
    for title, paragraphs in sections:
        if title.startswith("# "):
            continue
        doc.add_heading(title.replace("## ", ""), level=1)
        for paragraph in paragraphs:
            if paragraph.startswith("- "):
                doc.add_paragraph(paragraph[2:], style="List Bullet")
            elif paragraph[:3] in {"1. ", "2. ", "3. ", "4. ", "5. "}:
                doc.add_paragraph(paragraph[3:], style="List Number")
            elif paragraph:
                doc.add_paragraph(paragraph.replace("`", ""))

    doc.save(path)


def parse_markdown_sections(markdown: str) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    current_title = "#"
    current_rows: list[str] = []
    for line in markdown.splitlines():
        if line.startswith("#"):
            if current_rows or current_title != "#":
                sections.append((current_title, current_rows))
            current_title = line
            current_rows = []
        elif line.strip():
            current_rows.append(line.strip())
    if current_rows or current_title != "#":
        sections.append((current_title, current_rows))
    return sections


if __name__ == "__main__":
    print(generate_report())
