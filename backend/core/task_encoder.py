"""Task Encoder: Dense semantic embedding (SentenceTransformer or TF-IDF+SVD) + explicit task features."""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from config import ARTIFACTS_DIR, DATA_DIR
from core.lang_utils import detect_programming_language
from schemas import TaskFeatures

# Optional sentence-transformers if installed & cached
try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:
    SentenceTransformer = None


CATEGORY_TO_GROUP: Dict[str, str] = {
    "General Conversation": "Organizational",
    "Knowledge Q&A": "Organizational",
    "Natural Language Assistance": "Organizational",
    "Reasoning & Logical Analysis": "Innovative",
    "Content Generation": "Innovative",
    "Code Assistance": "Innovative",
}

CODE_PATTERNS = re.compile(
    r"\b(python|c\+\+|c#|csharp|java|javascript|typescript|sql|rust|golang|function|method|class|program|algorithm|leetcode|code|debug|refactor|sort|array|tree|graph|api|regex|script|palindrome|factorial|fibonacci|o\(n\)|complexity)\b",
    re.I,
)
FACT_PATTERNS = re.compile(
    r"\b(what is|who is|when|where|population|lifespan|capital|warranty|documentation|policy|clinical|medical|financial|current|latest|verify|fact|summarize.*record|explain.*policy|compare.*data)\b",
    re.I,
)
REASONING_PATTERNS = re.compile(
    r"\b(solve|puzzle|riddle|prove|deduce|calculate|how many|if .* then|step[- ]by[- ]step|math|probability|logic|analyze|trade-?off|compare.*solutions|left\?|loaves|percent|%)\b",
    re.I,
)
CREATIVE_PATTERNS = re.compile(
    r"\b(story|poem|haiku|sci-fi|fiction|novel|illustration|creative|marketing|slogan|blog|script|narrative|email|draft|write a .* (story|poem|email|essay|article))\b",
    re.I,
)
NL_ASSIST_PATTERNS = re.compile(
    r"\b(translate|translation|summarize|summary|rewrite|paraphrase|proofread|grammar|tone|concise|email|draft.*email|reply)\b",
    re.I,
)


class TaskEncoder:
    """Encodes user task strings into fixed-dimension contextual vectors + Paper taxonomy categories."""

    def __init__(self) -> None:
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.svd: Optional[TruncatedSVD] = None
        self.category_clf: Optional[LogisticRegression] = None
        self.st_model = None
        self.embedding_backend = "tfidf-svd-48d"
        self.embedding_dim = 48
        self._load_or_fit()

    def _artifact_path(self) -> Path:
        return ARTIFACTS_DIR / "task_encoder.joblib"

    def _load_or_fit(self) -> None:
        path = self._artifact_path()
        if path.exists():
            bundle = joblib.load(path)
            self.vectorizer = bundle["vectorizer"]
            self.svd = bundle["svd"]
            self.category_clf = bundle["category_clf"]
            self.embedding_dim = bundle["embedding_dim"]
        else:
            self.fit_from_corpus()

    def fit_from_corpus(self) -> None:
        corpus_path = DATA_DIR / "benchmark_tasks.json"
        if corpus_path.exists():
            records = json.loads(corpus_path.read_text(encoding="utf-8"))
        else:
            records = []
        texts = [r["task"] for r in records] or ["Write python code", "Explain capital city", "Solve math puzzle"]
        labels = [r["task_category"] for r in records] or ["Code Assistance", "Knowledge Q&A", "Reasoning & Logical Analysis"]

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=1200, stop_words="english")
        tfidf = self.vectorizer.fit_transform(texts)
        n_comp = min(48, max(8, tfidf.shape[1] - 1), max(8, tfidf.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        dense = self.svd.fit_transform(tfidf)
        self.embedding_dim = n_comp

        self.category_clf = LogisticRegression(max_iter=1000, C=2.0, random_state=42)
        self.category_clf.fit(dense, labels)

        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "svd": self.svd,
                "category_clf": self.category_clf,
                "embedding_dim": self.embedding_dim,
            },
            self._artifact_path(),
        )

    def extract_explicit_features(self, text: str, risk_level: float = 0.0) -> Dict[str, float]:
        words = text.split()
        word_count = len(words)
        lang_hit = 0.5 if detect_programming_language(text) is not None else 0.0
        needs_code = min(1.0, max(lang_hit, len(CODE_PATTERNS.findall(text)) * 0.4))
        needs_facts = min(1.0, len(FACT_PATTERNS.findall(text)) * 0.45)
        is_multistep_reasoning = min(1.0, len(REASONING_PATTERNS.findall(text)) * 0.45)
        is_creative = min(1.0, len(CREATIVE_PATTERNS.findall(text)) * 0.45)
        is_nl_assist = min(1.0, len(NL_ASSIST_PATTERNS.findall(text)) * 0.45)
        length_norm = min(1.0, word_count / 120.0)

        return {
            "needs_facts": round(needs_facts, 3),
            "needs_code": round(needs_code, 3),
            "risk_level": round(float(risk_level), 3),
            "length_norm": round(length_norm, 3),
            "word_count": word_count,
            "is_creative": round(is_creative, 3),
            "is_multistep_reasoning": round(is_multistep_reasoning, 3),
            "is_nl_assist": round(is_nl_assist, 3),
        }

    def predict_category(self, text: str, dense_vec: np.ndarray, exp: Dict[str, float]) -> str:
        # Combine learned classifier probability with high-precision structural signals
        scores: Dict[str, float] = {cat: 0.0 for cat in CATEGORY_TO_GROUP}
        if self.category_clf is not None:
            probs = self.category_clf.predict_proba(dense_vec.reshape(1, -1))[0]
            for cat, prob in zip(self.category_clf.classes_, probs):
                scores[cat] = float(prob)

        if exp["needs_code"] >= 0.4:
            scores["Code Assistance"] += 0.65
        if exp["is_multistep_reasoning"] >= 0.45:
            scores["Reasoning & Logical Analysis"] += 0.55
        if exp["is_nl_assist"] >= 0.45:
            scores["Natural Language Assistance"] += 0.55
        if exp["is_creative"] >= 0.45 and exp["is_nl_assist"] < 0.45:
            scores["Content Generation"] += 0.50
        if exp["needs_facts"] >= 0.45 or exp["risk_level"] >= 0.45:
            scores["Knowledge Q&A"] += 0.50
        if max(scores.values()) < 0.35:
            scores["General Conversation"] += 0.35

        return max(scores.items(), key=lambda kv: kv[1])[0]

    def encode(self, text: str, risk_level: float = 0.0) -> Tuple[np.ndarray, TaskFeatures]:
        """Return full feature vector [dense_embedding, structured_features] and TaskFeatures metadata."""
        assert self.vectorizer is not None and self.svd is not None
        tfidf = self.vectorizer.transform([text])
        dense = self.svd.transform(tfidf)[0]
        # Pad/truncate to fixed 48 dims for consistent downstream linear/tree models
        if len(dense) < 48:
            dense = np.pad(dense, (0, 48 - len(dense)))
        else:
            dense = dense[:48]
        norm = np.linalg.norm(dense)
        if norm > 1e-8:
            dense = dense / norm

        exp = self.extract_explicit_features(text, risk_level=risk_level)
        task_category = self.predict_category(text, dense[: self.embedding_dim], exp)
        task_group = CATEGORY_TO_GROUP[task_category]

        structured = np.array(
            [
                exp["needs_facts"],
                exp["needs_code"],
                exp["risk_level"],
                exp["length_norm"],
                exp["is_creative"],
                exp["is_multistep_reasoning"],
                1.0 if task_group == "Organizational" else 0.0,
                1.0 if task_group == "Innovative" else 0.0,
            ],
            dtype=np.float64,
        )
        full_vector = np.concatenate([dense.astype(np.float64), structured])

        features = TaskFeatures(
            task_category=task_category,
            task_group=task_group,
            needs_facts=exp["needs_facts"],
            needs_code=exp["needs_code"],
            risk_level=exp["risk_level"],
            length_norm=exp["length_norm"],
            word_count=int(exp["word_count"]),
            is_creative=exp["is_creative"],
            is_multistep_reasoning=exp["is_multistep_reasoning"],
            embedding_backend=self.embedding_backend,
            embedding_dim=48,
        )
        return full_vector, features
