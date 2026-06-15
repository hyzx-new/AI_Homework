from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jieba

from src.utils import clamp, normalize_text, read_json


INTENT_ZH = {
    "image_recognition": "图像识别指令",
    "text_processing": "文本处理指令",
    "recommendation": "智能推荐指令",
    "voice_control": "语音交互指令",
    "result_query": "结果咨询",
    "greeting": "问候交流",
    "repeat": "重复播报",
    "help": "功能咨询",
    "unknown": "未明确意图",
}

SPEECH_ACT_ZH = {
    "question": "疑问",
    "affirmative": "肯定",
    "negative": "否定",
    "command": "指令",
    "exclamation": "感叹",
    "other": "其他",
}

TOPIC_KEYWORDS = {
    "图像识别": ["图像", "图片", "照片", "识别", "检测", "人脸", "汽车", "花草", "动物"],
    "文本处理": ["文本", "文字", "情绪", "正向", "负向", "中间", "分析这段话", "评价"],
    "智能推荐": ["推荐", "课程", "内容", "音乐", "电影", "购物", "学习资料", "好物"],
    "语音交互": ["语音", "录音", "麦克风", "转文字", "朗读", "播报"],
}

INTENT_KEYWORDS = {
    "image_recognition": ["图像", "图片", "照片", "识别", "检测", "看看", "人脸", "汽车", "花草", "动物"],
    "text_processing": ["文本", "文字", "情绪", "正向", "负向", "中间", "分析这段话", "这句话"],
    "recommendation": ["推荐", "课程", "内容", "音乐", "电影", "购物", "学习资料", "好物", "安排"],
    "voice_control": ["语音", "录音", "麦克风", "转文字", "朗读", "播报", "再说"],
    "result_query": ["结果", "在哪里看", "置信度", "分数", "保存", "json", "标注图"],
    "greeting": ["你好", "您好", "在吗", "早上好", "晚上好"],
    "repeat": ["再说一遍", "重复", "重新播报", "没听清"],
    "help": ["怎么用", "帮助", "功能", "可以做什么", "说明"],
}


@dataclass
class VoiceAnalysis:
    transcript: str
    intent: str
    intent_zh: str
    confidence: float
    speech_act: str
    speech_act_zh: str
    keywords: list[str]
    topics: list[str]
    slots: dict[str, str]
    reply: str
    speech_act_scores: dict[str, float]
    scores: dict[str, float]


class VoiceInteractionEngine:
    def __init__(self) -> None:
        self.examples: list[dict[str, Any]] = []
        self.intent_examples: dict[str, list[str]] = {}

    def fit_from_json(self, annotation_path: str | Path) -> None:
        data = read_json(annotation_path)
        self.examples = data["records"]
        grouped: dict[str, list[str]] = {}
        for row in self.examples:
            grouped.setdefault(row["intent"], []).append(row["transcript"])
        self.intent_examples = grouped

    def analyze(self, text: str) -> dict[str, Any]:
        transcript = normalize_text(text)
        if not transcript:
            empty = VoiceAnalysis(
                transcript="",
                intent="unknown",
                intent_zh=INTENT_ZH["unknown"],
                confidence=0.0,
                speech_act="other",
                speech_act_zh=SPEECH_ACT_ZH["other"],
                keywords=[],
                topics=[],
                slots={},
                reply="没有接收到有效语音内容，请重新录音或直接输入文字。",
                speech_act_scores={SPEECH_ACT_ZH[key]: 0.0 for key in SPEECH_ACT_ZH},
                scores={INTENT_ZH[key]: 0.0 for key in INTENT_ZH},
            )
            return empty.__dict__

        keywords = self.extract_keywords(transcript)
        topics = self.extract_topics(transcript)
        slots = self.extract_slots(transcript, topics)
        scores = self._score_intents(transcript, keywords, topics)
        intent = max(scores, key=scores.get)
        confidence = clamp(scores[intent])
        if confidence < 0.18:
            intent = "unknown"
            confidence = 0.18
        speech_act, speech_act_scores = analyze_speech_act(transcript)
        reply = self.build_reply(intent, speech_act, topics, keywords)
        result = VoiceAnalysis(
            transcript=transcript,
            intent=intent,
            intent_zh=INTENT_ZH[intent],
            confidence=round(confidence, 4),
            speech_act=speech_act,
            speech_act_zh=SPEECH_ACT_ZH[speech_act],
            keywords=keywords,
            topics=topics,
            slots=slots,
            reply=reply,
            speech_act_scores={SPEECH_ACT_ZH[key]: round(value, 4) for key, value in speech_act_scores.items()},
            scores={INTENT_ZH[key]: round(value, 4) for key, value in scores.items()},
        )
        return result.__dict__

    def _score_intents(self, text: str, keywords: list[str], topics: list[str]) -> dict[str, float]:
        normalized = text.lower()
        raw_scores = {key: 0.04 for key in INTENT_ZH}
        for intent, words in INTENT_KEYWORDS.items():
            for word in words:
                if word.lower() in normalized:
                    raw_scores[intent] += 0.26

        topic_boost = {
            "图像识别": "image_recognition",
            "文本处理": "text_processing",
            "智能推荐": "recommendation",
            "语音交互": "voice_control",
        }
        for topic in topics:
            raw_scores[topic_boost[topic]] += 0.35

        command_tokens = set(keywords)
        for intent, examples in self.intent_examples.items():
            best = 0.0
            for example in examples[:40]:
                example_tokens = set(self.extract_keywords(example, top_k=10))
                if example_tokens:
                    best = max(best, len(command_tokens & example_tokens) / max(len(example_tokens), 1))
            raw_scores[intent] += best * 0.22

        raw_scores["unknown"] += 0.05
        total = max(sum(raw_scores.values()), 1.0)
        return {key: clamp(value / total * 1.9) for key, value in raw_scores.items()}

    @staticmethod
    def extract_keywords(text: str, top_k: int = 8) -> list[str]:
        stopwords = {"我", "你", "一下", "一个", "一些", "可以", "帮我", "给我", "这个", "那个"}
        words = []
        for token in jieba.lcut(text):
            token = token.strip()
            if len(token) < 2 or token in stopwords:
                continue
            words.append(token)
        return [word for word, _ in Counter(words).most_common(top_k)]

    @staticmethod
    def extract_topics(text: str) -> list[str]:
        normalized = text.lower()
        topics = []
        for topic, words in TOPIC_KEYWORDS.items():
            if any(word.lower() in normalized for word in words):
                topics.append(topic)
        return topics

    @staticmethod
    def extract_slots(text: str, topics: list[str]) -> dict[str, str]:
        slots: dict[str, str] = {}
        if topics:
            slots["功能领域"] = "、".join(topics)
        if any(word in text for word in ["汽车", "人脸", "花草", "动物", "猫", "狗"]):
            slots["图像目标"] = "、".join([word for word in ["汽车", "人脸", "花草", "动物", "猫", "狗"] if word in text])
        if any(word in text for word in ["人工智能", "Python", "数据分析", "音乐", "电影", "购物"]):
            slots["推荐兴趣"] = "、".join([word for word in ["人工智能", "Python", "数据分析", "音乐", "电影", "购物"] if word in text])
        return slots

    @staticmethod
    def build_reply(intent: str, speech_act: str, topics: list[str], keywords: list[str]) -> str:
        if intent == "image_recognition":
            return "已识别为图像识别相关语音，请在图像识别区域上传图片或选择示例图片。"
        if intent == "text_processing":
            return "已识别为文本处理相关语音，请在文本处理区域输入要分析的文字。"
        if intent == "recommendation":
            return "已识别为智能推荐相关语音，请在智能推荐区域输入兴趣内容并生成推荐。"
        if intent == "voice_control":
            return "已识别为语音交互相关语音，录音转文字后可以继续分析意图和语句类型。"
        if intent == "result_query":
            return "系统会在页面展示结果，并在 outputs 或 annotations 目录保存 JSON 记录。"
        if intent == "greeting":
            return "你好，我可以完成图像识别、文本处理、语音交互和智能推荐。"
        if intent == "repeat":
            return "可以点击朗读结果再次播报，也可以重新录音后再分析。"
        if intent == "help":
            return "你可以上传图片、输入文本、录音转文字，或输入兴趣内容生成推荐。"
        topic = "、".join(topics or keywords[:3]) or "当前内容"
        return f"已记录关键词：{topic}。"


def analyze_speech_act(text: str) -> tuple[str, dict[str, float]]:
    normalized = (text or "").strip().lower()
    raw_scores = {key: 0.04 for key in SPEECH_ACT_ZH}
    raw_scores["other"] = 0.18

    question_markers = [
        "?", "？", "吗", "呢", "么", "什么", "怎么", "如何", "哪里", "哪",
        "为什么", "能不能", "可不可以", "有没有", "是不是", "是否", "多少",
    ]
    negative_markers = ["没有", "不是", "不能", "不可以", "无法", "不要", "不用", "不需要", "不想", "不会", "没"]
    command_markers = [
        "请", "帮我", "给我", "识别", "分析", "检测", "推荐", "生成",
        "上传", "选择", "开始", "停止", "转文字", "朗读", "看看",
    ]
    affirmative_markers = ["是", "对", "好的", "可以", "有", "需要", "要", "能", "确认", "肯定", "没问题", "已经", "就是"]
    exclamation_markers = ["！", "!", "太", "真", "不错", "厉害", "很好", "非常"]

    if any(marker in normalized for marker in question_markers):
        raw_scores["question"] += 1.25
    if any(marker in normalized for marker in negative_markers):
        raw_scores["negative"] += 0.86
    if any(marker in normalized for marker in command_markers):
        raw_scores["command"] += 0.82
    starts_with_command = any(normalized.startswith(marker) for marker in ["请", "帮我", "给我", "开始", "停止"])
    if starts_with_command:
        raw_scores["command"] += 0.28
    if any(marker in normalized for marker in affirmative_markers):
        raw_scores["affirmative"] += 0.72
    if any(marker in normalized for marker in exclamation_markers):
        raw_scores["exclamation"] += 0.92

    if raw_scores["question"] > 0.7:
        speech_act = "question"
    elif starts_with_command:
        speech_act = "command"
    elif raw_scores["exclamation"] >= 0.75:
        speech_act = "exclamation"
    else:
        speech_act = max(raw_scores, key=raw_scores.get)
        if raw_scores[speech_act] < 0.35:
            speech_act = "other"

    total = max(sum(raw_scores.values()), 1.0)
    scores = {key: clamp(value / total * 1.8) for key, value in raw_scores.items()}
    return speech_act, scores
