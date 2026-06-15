from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import jieba
import numpy as np

from src.utils import read_json


LABELS = ["negative", "middle", "positive"]
LABEL_ZH = {"negative": "负向", "middle": "中间", "positive": "正向"}
SUGGESTIONS = {
    "negative": "检测到明显不满情绪，建议先安抚用户，再确认问题细节并给出处理方案。",
    "middle": "用户情绪处于中间状态，建议继续询问具体需求，并给出清晰步骤或补充信息。",
    "positive": "用户情绪较积极，可以确认满意点，并继续推荐相关服务或内容。",
}
POSITIVE_WORDS = ["哈哈", "开心", "高兴", "满意", "很好", "不错", "感谢", "喜欢", "太好了", "赞", "棒", "nice", "ok"]
NEGATIVE_WORDS = ["报错", "失败", "失望", "不满意", "无法", "很差", "不好", "投诉", "生气", "难过", "糟糕"]
PROFANE_NEGATIVE_WORDS = [
    "傻逼",
    "傻比",
    "煞笔",
    "傻b",
    "sb",
    "妈的",
    "他妈",
    "tmd",
    "tm",
    "尼玛",
    "cnm",
    "nmsl",
    "草泥马",
    "操",
    "艹",
    "滚",
    "去死",
    "狗屁",
    "扯淡",
    "混蛋",
    "王八蛋",
    "白痴",
    "蠢货",
    "废物",
    "垃圾",
    "恶心",
]
MIDDLE_WORDS = ["一般", "一般般", "还行", "还可以", "普通", "还好", "就那样", "无所谓", "查询", "咨询", "请问", "如何", "哪里"]


class SentimentAssistant:
    """Lightweight neural-network classifier for Chinese short text."""

    def __init__(self, hidden_dim: int = 36, max_features: int = 700, seed: int = 42):
        self.hidden_dim = hidden_dim
        self.max_features = max_features
        self.rng = np.random.default_rng(seed)
        self.vocabulary: dict[str, int] = {}
        self.params: dict[str, np.ndarray] = {}
        self.metrics: dict[str, float] = {}

    def fit_from_json(self, annotation_path: str | Path, epochs: int = 280, lr: float = 0.08) -> dict[str, float]:
        records = read_json(annotation_path)["records"]
        texts = [item["text"] for item in records]
        y = np.array([LABELS.index(item["label"]) for item in records], dtype=np.int64)
        self._build_vocabulary(texts)
        x = self._vectorize_many(texts)

        indexes = np.arange(len(texts))
        self.rng.shuffle(indexes)
        split = int(len(indexes) * 0.82)
        train_idx, test_idx = indexes[:split], indexes[split:]
        x_train, y_train = x[train_idx], y[train_idx]
        x_test, y_test = x[test_idx], y[test_idx]

        self._init_params(x.shape[1], len(LABELS))
        y_onehot = np.eye(len(LABELS))[y_train]

        for _ in range(epochs):
            hidden, probs = self._forward(x_train)
            grad_logits = (probs - y_onehot) / len(x_train)
            grad_w2 = hidden.T @ grad_logits
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden = grad_logits @ self.params["w2"].T
            grad_hidden[hidden <= 0] = 0
            grad_w1 = x_train.T @ grad_hidden
            grad_b1 = grad_hidden.sum(axis=0)
            self.params["w2"] -= lr * grad_w2
            self.params["b2"] -= lr * grad_b2
            self.params["w1"] -= lr * grad_w1
            self.params["b1"] -= lr * grad_b1

        self.metrics = {
            "sample_count": float(len(texts)),
            "train_accuracy": round(self._accuracy(x_train, y_train), 4),
            "test_accuracy": round(self._accuracy(x_test, y_test), 4),
            "vocabulary_size": float(len(self.vocabulary)),
        }
        return self.metrics

    def predict(self, text: str) -> dict[str, Any]:
        if not self.params:
            raise RuntimeError("Model is not trained.")
        _, probs = self._forward(self._vectorize_many([text]))
        probs = self._apply_keyword_adjustment(text, probs[0])
        scores = {LABELS[i]: round(float(probs[i]), 4) for i in range(len(LABELS))}
        label = max(scores, key=scores.get)
        return {
            "text": text,
            "label": label,
            "label_zh": LABEL_ZH[label],
            "scores": scores,
            "keywords": self.extract_keywords(text),
            "suggestion": SUGGESTIONS[label],
        }

    @staticmethod
    def extract_keywords(text: str, top_k: int = 6) -> list[str]:
        tokens = [
            token.strip()
            for token in jieba.lcut(text)
            if len(token.strip()) >= 2 and not token.strip().isdigit()
        ]
        stop_words = {"一个", "这个", "那个", "我们", "你们", "已经", "还是", "可以", "需要", "今天"}
        counter = Counter(token for token in tokens if token not in stop_words)
        return [word for word, _ in counter.most_common(top_k)]

    @staticmethod
    def _apply_keyword_adjustment(text: str, probs: np.ndarray) -> np.ndarray:
        adjusted = probs.astype(np.float64).copy()
        normalized = text.strip().lower()
        compact = _compact_for_keyword_match(normalized)
        if any(word in normalized or word in compact for word in POSITIVE_WORDS):
            adjusted[LABELS.index("positive")] += 0.85
        if any(word in normalized or word in compact for word in NEGATIVE_WORDS):
            adjusted[LABELS.index("negative")] += 1.0
        if any(word in normalized or word in compact for word in PROFANE_NEGATIVE_WORDS):
            adjusted[LABELS.index("negative")] += 1.8
        if any(word in normalized or word in compact for word in MIDDLE_WORDS):
            adjusted[LABELS.index("middle")] += 0.85
        if _is_laughter(normalized) and not any(word in normalized or word in compact for word in NEGATIVE_WORDS + PROFANE_NEGATIVE_WORDS):
            adjusted[LABELS.index("positive")] += 1.2
        if _is_short_middle_expression(normalized):
            adjusted[LABELS.index("middle")] += 1.2
        return adjusted / adjusted.sum()

    def _build_vocabulary(self, texts: list[str]) -> None:
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(self._tokenize(text))
        self.vocabulary = {word: idx for idx, (word, _) in enumerate(counter.most_common(self.max_features))}

    def _tokenize(self, text: str) -> list[str]:
        tokens = [token.strip() for token in jieba.lcut(text) if token.strip()]
        char_tokens = [char for char in text if "\u4e00" <= char <= "\u9fff"]
        return tokens + char_tokens

    def _vectorize_many(self, texts: list[str]) -> np.ndarray:
        x = np.zeros((len(texts), len(self.vocabulary)), dtype=np.float64)
        for row, text in enumerate(texts):
            counts = Counter(self._tokenize(text))
            for token, count in counts.items():
                col = self.vocabulary.get(token)
                if col is not None:
                    x[row, col] = min(count, 3) / 3.0
        return x

    def _init_params(self, input_dim: int, output_dim: int) -> None:
        self.params = {
            "w1": self.rng.normal(0, 0.08, size=(input_dim, self.hidden_dim)),
            "b1": np.zeros(self.hidden_dim),
            "w2": self.rng.normal(0, 0.08, size=(self.hidden_dim, output_dim)),
            "b2": np.zeros(output_dim),
        }

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.maximum(0, x @ self.params["w1"] + self.params["b1"])
        logits = hidden @ self.params["w2"] + self.params["b2"]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        return hidden, probs

    def _accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
        _, probs = self._forward(x)
        return float((probs.argmax(axis=1) == y).mean())


def _is_laughter(text: str) -> bool:
    compact = "".join(char for char in text if char.strip())
    if not compact:
        return False
    laughter_chars = {"哈", "嘿", "嘻", "呵", "笑"}
    count = sum(1 for char in compact if char in laughter_chars)
    return count >= 2 and count / len(compact) >= 0.6


def _compact_for_keyword_match(text: str) -> str:
    return "".join(char for char in text if char.isalnum() or "\u4e00" <= char <= "\u9fff")


def _is_short_middle_expression(text: str) -> bool:
    compact = "".join(char for char in text if char.strip())
    return compact in {"一般", "一般般", "还行", "还可以", "普通", "还好", "就那样", "无所谓"}
