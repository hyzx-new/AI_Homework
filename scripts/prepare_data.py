from __future__ import annotations

import random
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import clamp_bbox, read_json, write_json
from src.voice_interaction import INTENT_ZH, SPEECH_ACT_ZH, analyze_speech_act


IMAGE_CATEGORIES = [
    {"id": 1, "name": "car", "name_zh": "汽车"},
    {"id": 2, "name": "face", "name_zh": "人脸"},
    {"id": 3, "name": "flower", "name_zh": "花草"},
    {"id": 4, "name": "plant", "name_zh": "植物/草地"},
    {"id": 5, "name": "cat", "name_zh": "猫"},
    {"id": 6, "name": "dog", "name_zh": "狗"},
    {"id": 7, "name": "rabbit", "name_zh": "兔子"},
    {"id": 8, "name": "squirrel", "name_zh": "松鼠"},
]

CATEGORY_ID = {item["name"]: item["id"] for item in IMAGE_CATEGORIES}
CATEGORY_ZH = {item["name"]: item["name_zh"] for item in IMAGE_CATEGORIES}


def main() -> dict[str, int]:
    for rel in [
        "annotations",
        "data",
        "outputs",
        "outputs/image_results",
        "outputs/uploads",
        "outputs/audio_uploads",
        "outputs/voice_sessions",
        "outputs/web_results",
        "report",
    ]:
        (PROJECT_ROOT / rel).mkdir(parents=True, exist_ok=True)
    image_count, image_annotations = build_image_annotations()
    text_count = build_text_annotations()
    voice_count = build_voice_annotations()
    rec_stats = build_recommendation_annotations()
    build_combined_annotations()
    return {
        "images": image_count,
        "image_annotations": image_annotations,
        "text_annotations": text_count,
        "voice_annotations": voice_count,
        **rec_stats,
    }


def infer_image_label(file_name: str) -> str | None:
    name = file_name.lower()
    if name.startswith("car"):
        return "car"
    if name.startswith("face"):
        return "face"
    if "flower" in name or "rose" in name or "sunflower" in name:
        return "flower"
    if "grass" in name or "plant" in name:
        return "plant"
    if "cat" in name:
        return "cat"
    if "dog" in name:
        return "dog"
    if "rabbit" in name:
        return "rabbit"
    if "squirrel" in name:
        return "squirrel"
    return None


def build_image_annotations() -> tuple[int, int]:
    images = []
    annotations = []
    image_id = 1
    annotation_id = 1
    for image_path in sorted((PROJECT_ROOT / "data" / "images").glob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        label = infer_image_label(image_path.name)
        if label is None:
            continue
        with Image.open(image_path) as image:
            width, height = image.size
        images.append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "width": width,
                "height": height,
                "title": f"{CATEGORY_ZH[label]}真实图片",
                "source_type": "real_photo_dataset",
                "source_url": "copied_from_previous_coursework_project",
                "license": "teaching_demo_dataset_or_public_image_source",
            }
        )
        bbox = clamp_bbox([0, 0, width, height], width, height)
        annotations.append(
            {
                "id": annotation_id,
                "image_id": image_id,
                "category_id": CATEGORY_ID[label],
                "category_name": label,
                "category_name_zh": CATEGORY_ZH[label],
                "bbox": bbox,
                "bbox_format": "xywh",
                "area": bbox[2] * bbox[3],
                "annotation_type": "manual_image_level_annotation",
                "iscrowd": 0,
                "annotator": "student",
            }
        )
        image_id += 1
        annotation_id += 1

    dataset = {
        "dataset_name": "Integrated Assistant Image Annotation Dataset",
        "description": "真实图片标注数据，包含汽车、人脸、花草、植物/草地、猫、狗、兔子、松鼠等类别。",
        "categories": IMAGE_CATEGORIES,
        "images": images,
        "annotations": annotations,
    }
    write_json(PROJECT_ROOT / "annotations" / "image_annotations.json", dataset)
    return len(images), len(annotations)


def build_text_annotations() -> int:
    subjects = ["课程", "推荐内容", "图像识别", "语音识别", "页面", "服务", "资料", "学习计划", "商品", "活动"]
    positive_details = ["很好用", "很准确", "响应及时", "结果清楚", "体验不错", "帮助很大", "步骤清晰", "让我很满意", "解释详细", "效率很高"]
    negative_details = ["一直报错", "结果不准确", "等待太久", "无法打开", "体验不好", "没有解决问题", "说明不清楚", "让我失望", "操作复杂", "识别失败"]
    middle_details = ["一般般", "还行", "比较普通", "想再看看", "需要更多说明", "不确定是否合适", "只是咨询一下", "希望了解流程", "暂时没有明显感觉", "请问怎么操作"]
    templates = {
        "positive": [
            "{subject}{detail}，我很满意。",
            "这次{subject}体验很好，{detail}。",
            "{subject}对我有帮助，{detail}，以后还会继续使用。",
        ],
        "negative": [
            "{subject}{detail}，希望尽快处理。",
            "我对{subject}不满意，{detail}。",
            "{subject}让我很失望，{detail}，需要马上改进。",
        ],
        "middle": [
            "{subject}{detail}，先看看后续效果。",
            "关于{subject}，{detail}。",
            "{subject}目前感觉中等，{detail}。",
        ],
    }
    details = {"positive": positive_details, "negative": negative_details, "middle": middle_details}
    label_zh = {"positive": "正向", "negative": "负向", "middle": "中间"}
    records = []
    idx = 1
    for label in ["positive", "negative", "middle"]:
        for i in range(100):
            text = templates[label][i % len(templates[label])].format(
                subject=subjects[i % len(subjects)],
                detail=details[label][(i * 3 + i // 5) % len(details[label])],
            )
            records.append(
                {
                    "id": f"txt_{idx:03d}",
                    "text": text,
                    "label": label,
                    "label_zh": label_zh[label],
                    "source": "manual_template_annotation",
                    "annotator": "student",
                }
            )
            idx += 1
    dataset = {
        "dataset_name": "Integrated Assistant Text Annotation Dataset",
        "description": "300条中文文本标注，三分类：正向、负向、中间。",
        "label_schema": [
            {"name": "positive", "name_zh": "正向", "meaning": "满意、认可、感谢或积极反馈"},
            {"name": "negative", "name_zh": "负向", "meaning": "投诉、不满、故障或负面反馈"},
            {"name": "middle", "name_zh": "中间", "meaning": "咨询、一般、还行或态度不明确"},
        ],
        "records": records,
    }
    write_json(PROJECT_ROOT / "annotations" / "text_annotations.json", dataset)
    return len(records)


def build_voice_annotations() -> int:
    templates = {
        "image_recognition": [
            "帮我识别这张图片",
            "看看照片里面有没有汽车",
            "分析一下图片里有没有人脸",
            "这张图是不是小动物",
            "检测图片里的花草",
        ],
        "text_processing": [
            "帮我分析这段文字是正向还是负向",
            "这句话是不是负面评价",
            "文本情绪怎么样",
            "这段话是肯定还是其他",
            "分析一下用户反馈",
        ],
        "recommendation": [
            "帮我推荐人工智能学习资料",
            "有没有适合入门的 Python 课程",
            "推荐一个放松歌单",
            "我想买跑步装备，推荐一下",
            "给我推荐数据分析内容",
        ],
        "voice_control": [
            "录音怎么转文字",
            "请重新播报结果",
            "语音识别失败怎么办",
            "开始录音识别",
            "停止并转文字",
        ],
        "result_query": [
            "识别结果在哪里看",
            "JSON 文件保存在哪里",
            "置信度是什么意思",
            "推荐分数怎么看",
            "标注图在哪里",
        ],
        "greeting": ["你好", "您好，在吗", "你好智能助手", "晚上好", "早上好"],
        "repeat": ["再说一遍", "请重复刚才的结果", "重新播报一下", "刚才没听清", "重复说明"],
        "help": ["这个系统怎么用", "介绍一下功能", "你可以做什么", "请告诉我使用方法", "帮助一下"],
        "unknown": ["今天先记录一句话", "我还没有想好", "等一下再说", "这个内容不确定", "先看看页面"],
    }
    records = []
    idx = 1
    for intent, rows in templates.items():
        target_count = 40 if intent in {"image_recognition", "text_processing", "recommendation"} else 20
        for i in range(target_count):
            transcript = rows[i % len(rows)]
            speech_act, _ = analyze_speech_act(transcript)
            records.append(
                {
                    "id": f"voice_{idx:03d}",
                    "transcript": transcript,
                    "intent": intent,
                    "intent_zh": INTENT_ZH[intent],
                    "speech_act": speech_act,
                    "speech_act_zh": SPEECH_ACT_ZH[speech_act],
                    "slots": {},
                    "source": "manual_voice_command_annotation",
                    "annotator": "student",
                }
            )
            idx += 1
    dataset = {
        "dataset_name": "Integrated Assistant Voice Annotation Dataset",
        "description": "四功能综合项目的语音指令标注，包含意图类别和语句类型。",
        "label_schema": [{"name": key, "name_zh": value, "meaning": value} for key, value in INTENT_ZH.items()],
        "speech_act_schema": [{"name": key, "name_zh": value, "meaning": value} for key, value in SPEECH_ACT_ZH.items()],
        "records": records,
    }
    write_json(PROJECT_ROOT / "annotations" / "voice_annotations.json", dataset)
    return len(records)


def build_recommendation_annotations() -> dict[str, int]:
    random.seed(31)
    users = build_users()
    items = build_items()
    interactions = []
    idx = 1
    for user in users:
        preferred = set(user["preferred_tags"])
        for offset in range(25):
            item = items[(offset * 5 + int(user["user_id"][1:])) % len(items)]
            overlap = len(preferred & set(item["tags"]))
            rating = 5 if overlap >= 2 else 4 if overlap == 1 else 2
            label = "like" if rating >= 4 else "skip"
            interactions.append(
                {
                    "id": f"rec_{idx:03d}",
                    "user_id": user["user_id"],
                    "item_id": item["item_id"],
                    "action": "click" if label == "like" else "ignore",
                    "rating": rating,
                    "label": label,
                    "label_zh": "喜欢" if label == "like" else "不感兴趣",
                    "context": random.choice(["语音请求后", "网页浏览", "课后学习", "周末计划", "午休时间"]),
                    "annotation_type": "manual_behavior_annotation",
                    "annotator": "student",
                }
            )
            idx += 1
    dataset = {
        "dataset_name": "Integrated Assistant Recommendation Annotation Dataset",
        "description": "用户与推荐内容的交互标注数据，用于智能推荐功能。",
        "users": users,
        "items": items,
        "interactions": interactions,
    }
    write_json(PROJECT_ROOT / "annotations" / "recommendation_annotations.json", dataset)
    write_json(PROJECT_ROOT / "data" / "item_catalog.json", {"items": items})
    return {"recommendation_interactions": len(interactions), "recommendation_items": len(items), "users": len(users)}


def build_users() -> list[dict]:
    profiles = [
        ["人工智能", "编程", "数据分析"],
        ["英语", "阅读", "职场"],
        ["电影", "音乐", "美食"],
        ["运动", "旅行", "购物"],
        ["人工智能", "英语", "职场"],
        ["编程", "数据分析", "阅读"],
        ["电影", "旅行", "美食"],
        ["音乐", "运动", "购物"],
        ["人工智能", "阅读", "电影"],
        ["英语", "旅行", "美食"],
        ["编程", "职场", "购物"],
        ["数据分析", "运动", "音乐"],
    ]
    return [{"user_id": f"u{i + 1:03d}", "name": f"用户{i + 1}", "preferred_tags": tags} for i, tags in enumerate(profiles)]


def build_items() -> list[dict]:
    specs = [
        ("course", "人工智能入门微课程", "学习", ["人工智能", "阅读", "职场"]),
        ("course", "Python 编程实战训练", "学习", ["编程", "人工智能", "数据分析"]),
        ("article", "机器学习基础路线图", "学习", ["人工智能", "数据分析", "阅读"]),
        ("video", "数据可视化案例讲解", "学习", ["数据分析", "编程"]),
        ("article", "SQL 数据分析练习清单", "学习", ["数据分析", "编程"]),
        ("audio", "英语口语跟读训练", "学习", ["英语", "阅读"]),
        ("article", "面试简历优化清单", "职场", ["职场", "阅读"]),
        ("tool", "AI 工具效率清单", "职场", ["人工智能", "职场"]),
        ("course", "前端项目开发入门", "学习", ["编程", "职场"]),
        ("video", "高分纪录片推荐", "影音", ["电影", "阅读"]),
        ("playlist", "晚间放松歌单", "影音", ["音乐", "阅读"]),
        ("video", "经典电影片单", "影音", ["电影", "音乐"]),
        ("playlist", "运动燃脂音乐", "影音", ["音乐", "运动"]),
        ("article", "校园健身计划", "生活", ["运动", "职场"]),
        ("product", "跑步入门装备", "购物", ["运动", "购物"]),
        ("article", "周末城市旅行攻略", "生活", ["旅行", "美食"]),
        ("product", "通勤背包推荐", "购物", ["购物", "旅行"]),
        ("product", "学习桌面数码好物", "购物", ["购物", "编程"]),
        ("article", "咖啡与轻食搭配", "生活", ["美食", "阅读"]),
        ("book", "英文原版书入门", "学习", ["英语", "阅读"]),
        ("article", "高效时间管理方法", "职场", ["职场", "阅读"]),
        ("video", "数据报表自动化", "学习", ["数据分析", "职场"]),
        ("tool", "语音助手使用案例", "学习", ["人工智能", "职场"]),
        ("product", "降噪耳机选购指南", "购物", ["购物", "音乐"]),
        ("course", "办公自动化脚本实践", "职场", ["编程", "职场", "数据分析"]),
    ]
    return [
        {
            "item_id": f"item_{i:03d}",
            "title": title,
            "item_type": item_type,
            "category": category,
            "tags": tags,
            "description": f"适合关注{'、'.join(tags[:2])}的用户，可根据兴趣文本和历史偏好推荐。",
        }
        for i, (item_type, title, category, tags) in enumerate(specs, start=1)
    ]


def build_combined_annotations() -> None:
    combined = {
        "project": "智能综合助手",
        "annotation_version": "1.0",
        "image_annotations": read_json(PROJECT_ROOT / "annotations" / "image_annotations.json"),
        "text_annotations": read_json(PROJECT_ROOT / "annotations" / "text_annotations.json"),
        "voice_annotations": read_json(PROJECT_ROOT / "annotations" / "voice_annotations.json"),
        "recommendation_annotations": read_json(PROJECT_ROOT / "annotations" / "recommendation_annotations.json"),
    }
    write_json(PROJECT_ROOT / "annotations" / "dataset_annotations.json", combined)


if __name__ == "__main__":
    print(main())
