from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import jieba
import numpy as np

from src.utils import read_json


TAG_KEYWORDS = {
    "人工智能": ["人工智能", "ai", "机器学习", "大模型", "智能"],
    "编程": ["编程", "python", "代码", "软件", "开发"],
    "数据分析": ["数据", "分析", "可视化", "报表"],
    "英语": ["英语", "四级", "口语", "单词"],
    "职场": ["职场", "简历", "面试", "效率"],
    "电影": ["电影", "影视", "剧情", "纪录片"],
    "音乐": ["音乐", "歌单", "放松", "流行"],
    "运动": ["运动", "健身", "跑步", "篮球"],
    "旅行": ["旅行", "城市", "攻略", "景点"],
    "阅读": ["阅读", "图书", "文章", "文学"],
    "购物": ["购物", "产品", "数码", "好物"],
    "美食": ["美食", "食谱", "咖啡", "餐厅"],
}


class RecommendationEngine:
    """Hybrid recommender using interaction annotations and content tags."""

    def __init__(self, seed: int = 7, latent_dim: int = 10):
        self.rng = np.random.default_rng(seed)
        self.latent_dim = latent_dim
        self.users: list[dict[str, Any]] = []
        self.items: list[dict[str, Any]] = []
        self.interactions: list[dict[str, Any]] = []
        self.user_index: dict[str, int] = {}
        self.item_index: dict[str, int] = {}
        self.user_profiles: dict[str, Counter[str]] = {}
        self.item_popularity: dict[str, float] = {}
        self.user_emb: np.ndarray | None = None
        self.item_emb: np.ndarray | None = None
        self.metrics: dict[str, float] = {}

    def fit_from_json(self, annotation_path: str | Path, epochs: int = 180, lr: float = 0.04) -> dict[str, float]:
        data = read_json(annotation_path)
        self.users = data["users"]
        self.items = data["items"]
        self.interactions = data["interactions"]
        self.user_index = {item["user_id"]: i for i, item in enumerate(self.users)}
        self.item_index = {item["item_id"]: i for i, item in enumerate(self.items)}
        self._build_profiles()
        self._train_embeddings(epochs=epochs, lr=lr)
        return self.metrics

    def recommend(self, user_id: str = "", interest_text: str = "", top_k: int = 6) -> dict[str, Any]:
        if not self.items:
            raise RuntimeError("RecommendationEngine has not been trained.")
        tag_profile = self._text_profile(interest_text)
        if user_id and user_id in self.user_profiles:
            tag_profile.update(self.user_profiles[user_id])

        scored = []
        for item in self.items:
            score, reason = self._score_item(item, user_id, tag_profile)
            scored.append((score, reason, item))
        scored.sort(key=lambda row: row[0], reverse=True)
        recommendations = []
        for score, reason, item in scored[:top_k]:
            recommendations.append(
                {
                    "item_id": item["item_id"],
                    "title": item["title"],
                    "item_type": item["item_type"],
                    "category": item["category"],
                    "tags": item["tags"],
                    "description": item["description"],
                    "score": round(float(score), 4),
                    "reason": reason,
                }
            )
        return {
            "user_id": user_id,
            "interest_text": interest_text,
            "keywords": self.extract_keywords(interest_text),
            "recommendations": recommendations,
            "metrics": self.metrics,
        }

    @staticmethod
    def extract_keywords(text: str, top_k: int = 8) -> list[str]:
        tokens = [token.strip() for token in jieba.lcut(text) if len(token.strip()) >= 2]
        counter = Counter(tokens)
        return [word for word, _ in counter.most_common(top_k)]

    def _build_profiles(self) -> None:
        profiles: dict[str, Counter[str]] = defaultdict(Counter)
        item_by_id = {item["item_id"]: item for item in self.items}
        popularity: Counter[str] = Counter()
        for row in self.interactions:
            item = item_by_id[row["item_id"]]
            weight = 1.0 if row["label"] == "like" else -0.4
            if row["rating"] >= 4:
                popularity[item["item_id"]] += 1
            for tag in item["tags"]:
                profiles[row["user_id"]][tag] += weight
        max_pop = max(popularity.values()) if popularity else 1
        self.user_profiles = profiles
        self.item_popularity = {item["item_id"]: popularity[item["item_id"]] / max_pop for item in self.items}

    def _train_embeddings(self, epochs: int, lr: float) -> None:
        n_users = len(self.users)
        n_items = len(self.items)
        self.user_emb = self.rng.normal(0, 0.08, size=(n_users, self.latent_dim))
        self.item_emb = self.rng.normal(0, 0.08, size=(n_items, self.latent_dim))

        samples = [
            (self.user_index[row["user_id"]], self.item_index[row["item_id"]], 1.0 if row["label"] == "like" else 0.0)
            for row in self.interactions
        ]
        for _ in range(epochs):
            self.rng.shuffle(samples)
            for u, i, target in samples:
                pred = _sigmoid(float(self.user_emb[u] @ self.item_emb[i]))
                err = pred - target
                u_vec = self.user_emb[u].copy()
                i_vec = self.item_emb[i].copy()
                self.user_emb[u] -= lr * err * i_vec
                self.item_emb[i] -= lr * err * u_vec

        correct = 0
        for u, i, target in samples:
            pred = _sigmoid(float(self.user_emb[u] @ self.item_emb[i]))
            correct += int((pred >= 0.5) == bool(target))
        self.metrics = {
            "interaction_count": float(len(samples)),
            "item_count": float(n_items),
            "user_count": float(n_users),
            "training_accuracy": round(correct / len(samples), 4),
        }

    def _text_profile(self, text: str) -> Counter[str]:
        profile: Counter[str] = Counter()
        normalized = text.lower()
        for tag, keywords in TAG_KEYWORDS.items():
            if any(keyword in normalized for keyword in keywords):
                profile[tag] += 2
        for token in jieba.lcut(text):
            token = token.strip()
            if token in TAG_KEYWORDS:
                profile[token] += 2
        return profile

    def _score_item(self, item: dict[str, Any], user_id: str, tag_profile: Counter[str]) -> tuple[float, str]:
        overlap = sum(max(tag_profile.get(tag, 0), 0) for tag in item["tags"])
        content_score = min(overlap / 5.0, 1.0)
        pop_score = self.item_popularity.get(item["item_id"], 0.0)
        emb_score = 0.5
        if user_id in self.user_index and self.user_emb is not None and self.item_emb is not None:
            u = self.user_index[user_id]
            i = self.item_index[item["item_id"]]
            emb_score = _sigmoid(float(self.user_emb[u] @ self.item_emb[i]))
        score = 0.46 * emb_score + 0.42 * content_score + 0.12 * pop_score
        matched = [tag for tag in item["tags"] if tag_profile.get(tag, 0) > 0]
        if matched:
            reason = "匹配兴趣：" + "、".join(matched[:3])
        elif user_id:
            reason = "根据历史行为和相似偏好推荐"
        else:
            reason = "根据热门度和内容质量推荐"
        return score, reason


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + np.exp(-value))
