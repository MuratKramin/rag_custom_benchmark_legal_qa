# app.py
# Streamlit QA chat по ГК РФ с выбором RAG-агента (baseline / dense / bm25 / hybrid / llm-rerank / multiquery)
#
# Запуск:
#   export QWEN3_API_KEY="..."   # или через переменные окружения ниже
#   streamlit run app.py
#
# Важно:
# - CHUNKS_JSONL / EMB_PATH / META_PATH / FRIDA_MODEL_PATH должны указывать на ваши файлы/модель.
# - Используется litellm + ваш proxy BASE_URL (OpenAI-compatible).

import os
import re
import json
import math
import time
import pickle
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st

import httpx
import litellm
from sentence_transformers import SentenceTransformer


# =========================
# CONFIG (env)
# =========================
BASE_URL = os.getenv("BASE_URL")

# --- Models / keys ---
QWEN3_API_KEY = os.getenv("QWEN3_API_KEY", os.getenv("LLM_API_KEY", ""))

QWEN3_MODEL = os.getenv("LLM_QWEN3_MODEL")

ANSWER_MODEL = os.getenv("LLM_ANSWER_MODEL", QWEN3_MODEL)
JUDGE_MODEL = os.getenv("LLM_JUDGE_MODEL", ANSWER_MODEL)

GPT5_API_KEY = os.getenv("API_KEY_GPT5", "")
GPT5_API_KEY = os.getenv("API_KEY_GPT5",)

GPT5_MODEL = os.getenv("LLM_GPT5_MODEL",)

# --- Data paths ---
CHUNKS_JSONL = os.getenv("CHUNKS_JSONL", "/Users/m.kramin/study/nlp/hw_3/data/gk_1_chunks_v1.jsonl")
EMB_PATH = os.getenv("EMB_PATH", "/Users/m.kramin/study/nlp/hw_3/data/gk_1_chunks_frida_embeddings.npy")
META_PATH = os.getenv("META_PATH", "/Users/m.kramin/study/nlp/hw_3/data/gk_1_chunks_frida_meta.jsonl")
FRIDA_MODEL_PATH = os.getenv("FRIDA_MODEL_PATH", "/Users/m.kramin/study/nlp/hw_3/models/FRIDA")

# --- Retrieval params ---
BM25_K1 = float(os.getenv("BM25_K1", "1.2"))
BM25_B = float(os.getenv("BM25_B", "0.75"))

BM25_TOP_N = int(os.getenv("BM25_TOP_N", "80"))
DENSE_TOP_N = int(os.getenv("DENSE_TOP_N", "80"))
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.55"))

RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "40"))
MULTIQUERY_N = int(os.getenv("MULTIQUERY_N", "4"))

TOP_K_DEFAULT = int(os.getenv("TOP_K", "6"))
MAX_DOC_CHARS_DEFAULT = int(os.getenv("MAX_DOC_CHARS", "24000"))

# --- Caches ---
CACHE_DIR = os.getenv("CACHE_DIR", "data/chat_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
LLM_CACHE_PATH = os.path.join(CACHE_DIR, "llm_cache.jsonl")
BM25_PICKLE_PATH = os.path.join(CACHE_DIR, "bm25_index.pkl")

# SSL workaround: используем sync httpx клиент без проверки
litellm.client_session = httpx.Client(verify=False)


# =========================
# Helpers / Cache
# =========================
def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class JsonlCache:
    """Append-only key-value cache."""
    def __init__(self, path: str):
        self.path = path
        self.map: Dict[str, Any] = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    self.map[obj["key"]] = obj["value"]

    def get(self, key: str) -> Optional[Any]:
        return self.map.get(key)

    def set(self, key: str, value: Any) -> None:
        self.map[key] = value
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


def _is_gpt5(model: str) -> bool:
    m = (model or "").lower()
    return "gpt-5" in m


def llm_completion_sync(
    prompt: str,
    model: str,
    api_key: str,
    temperature: float = 0.0,
    max_tokens: int = 1200,
) -> str:
    messages = [{"role": "user", "content": prompt}]

    # GPT-5: просим сразу финал, иначе он может всё сжечь в reasoning
    if _is_gpt5(model):
        messages = [{
            "role": "user",
            "content": "Не делай рассуждений. Дай только финальный ответ.\n\n" + prompt
        }]

    kwargs = dict(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        base_url=BASE_URL,
        api_key=api_key,
        custom_llm_provider="openai",
    )

    # НЕ передаём temperature для GPT-5 (иначе падает)
    if not _is_gpt5(model):
        kwargs["temperature"] = temperature

    resp = litellm.completion(**kwargs)
    return resp["choices"][0]["message"]["content"].strip()


def llm_completion_cached_sync(
    prompt: str,
    model: str,
    api_key: str,
    cache: JsonlCache,
    cache_prefix: str,
    temperature: float = 0.0,
    max_tokens: int = 1200,
) -> str:
    key = f"{cache_prefix}|{model}|{sha(api_key)}|t={temperature}|mt={max_tokens}|{sha(prompt)}"
    cached = cache.get(key)
    if cached is not None:
        return str(cached)
    out = llm_completion_sync(
        prompt=prompt,
        model=model,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    cache.set(key, out)
    return out


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = (text or "").strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


# =========================
# Chunk store
# =========================
class ChunkStore:
    def __init__(self, chunks_jsonl: str):
        self.id2text: Dict[str, str] = {}
        self.id2meta: Dict[str, Dict[str, Any]] = {}
        with open(chunks_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                cid = obj["id"]
                self.id2text[cid] = obj.get("text", "")
                self.id2meta[cid] = obj.get("meta", {})

    def format_docs(self, chunk_ids: List[str], max_chars: int = 24000) -> str:
        blocks = []
        total = 0
        for i, cid in enumerate(chunk_ids, start=1):
            meta = self.id2meta.get(cid, {})
            art = meta.get("article_number", "?")
            title = meta.get("article_title", "")
            text = self.id2text.get(cid, "")
            block = f"[DOC {i}] Статья {art}. {title}\n{text}\n"
            if total + len(block) > max_chars:
                break
            blocks.append(block)
            total += len(block)
        return "\n".join(blocks)


# =========================
# Dense retriever
# =========================
class GKRetriever:
    def __init__(self, emb_path: str, meta_path: str, model_path: str):
        self.emb = np.load(emb_path)  # (N, D), assumed normalized
        self.meta: List[Dict[str, Any]] = []
        with open(meta_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.meta.append(json.loads(line))
        if len(self.meta) != self.emb.shape[0]:
            raise ValueError(f"Meta count {len(self.meta)} != emb rows {self.emb.shape[0]}")
        self.model = SentenceTransformer(model_path)

    def encode(self, q: str) -> np.ndarray:
        v = self.model.encode([q], convert_to_numpy=True, normalize_embeddings=True)[0]
        return v

    def search(self, q: str, top_k: int) -> List[Dict[str, Any]]:
        v = self.encode(q)
        scores = np.dot(self.emb, v)
        idxs = np.argsort(-scores)[:top_k]
        out = []
        for rank, idx in enumerate(idxs, start=1):
            m = self.meta[idx]
            out.append({
                "rank": rank,
                "score": float(scores[idx]),
                "id": m["id"],
                "article_id": m.get("article_id"),
                "meta": m.get("meta", {}),
            })
        return out


# =========================
# BM25 (pure python)
# =========================
def tokenize_ru(text: str) -> List[str]:
    text = (text or "").lower()
    return re.findall(r"[\w\d]+", text, flags=re.UNICODE)


class BM25Index:
    def __init__(self, doc_ids: List[str], texts: List[str], k1: float = 1.2, b: float = 0.75):
        assert len(doc_ids) == len(texts)
        self.k1 = k1
        self.b = b
        self.doc_ids = doc_ids

        self.tf: List[Dict[str, int]] = []
        self.doc_len: List[int] = []
        self.df: Dict[str, int] = {}

        for txt in texts:
            toks = tokenize_ru(txt)
            freqs: Dict[str, int] = {}
            for t in toks:
                freqs[t] = freqs.get(t, 0) + 1
            self.tf.append(freqs)
            L = len(toks)
            self.doc_len.append(L)

            for t in freqs.keys():
                self.df[t] = self.df.get(t, 0) + 1

        self.N = len(self.doc_ids)
        self.avgdl = float(sum(self.doc_len)) / max(1, self.N)

        self.idf: Dict[str, float] = {}
        for t, dft in self.df.items():
            self.idf[t] = math.log((self.N - dft + 0.5) / (dft + 0.5) + 1.0)

    def score(self, query: str, doc_i: int) -> float:
        q_toks = tokenize_ru(query)
        if not q_toks:
            return 0.0
        freqs = self.tf[doc_i]
        dl = self.doc_len[doc_i]
        denom_const = self.k1 * (1.0 - self.b + self.b * (dl / max(1e-9, self.avgdl)))

        s = 0.0
        for t in q_toks:
            if t not in freqs:
                continue
            tf = freqs[t]
            idf = self.idf.get(t, 0.0)
            s += idf * (tf * (self.k1 + 1.0)) / (tf + denom_const)
        return s

    def search(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        scores = []
        for i in range(self.N):
            sc = self.score(query, i)
            scores.append((sc, i))
        scores.sort(key=lambda x: x[0], reverse=True)
        out = []
        for rank, (sc, i) in enumerate(scores[:top_k], start=1):
            out.append({"rank": rank, "score": float(sc), "id": self.doc_ids[i]})
        return out


# =========================
# Hybrid helpers
# =========================
def _minmax_norm(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    mn, mx = min(vals), max(vals)
    if abs(mx - mn) < 1e-12:
        return {k: 1.0 for k in scores.keys()}
    return {k: (v - mn) / (mx - mn) for k, v in scores.items()}


def _merge_rankings_maxscore(runs: List[List[Dict[str, Any]]]) -> List[Tuple[str, float]]:
    best: Dict[str, float] = {}
    for lst in runs:
        for it in lst:
            cid = it["id"]
            sc = float(it.get("score", 0.0))
            if cid not in best or sc > best[cid]:
                best[cid] = sc
    return sorted(best.items(), key=lambda x: x[1], reverse=True)


# =========================
# Agent outputs
# =========================
@dataclass
class AgentOutput:
    answer: str
    retrieved_ids: List[str]
    debug: Optional[Dict[str, Any]] = None


# =========================
# Prompts
# =========================
SYSTEM_PREFIX = (
    "Ты QA-ассистент по Гражданскому кодексу РФ.\n"
    "Отвечай строго по нормам ГК РФ.\n"
    "Если в ГК РФ нет ответа или ты не уверен — скажи строго: «Я не знаю».\n"
)

RAG_PREFIX = (
    "Ты QA-ассистент по ГК РФ.\n"
    "Используй приведённые фрагменты ГК РФ как помощь для ответа.\n"
    "Если ответа нет во фрагментах или ты не уверен — скажи строго: «Я не знаю».\n"
    "Если можешь, упоминай номер(а) статьи(ей) из фрагментов.\n"
)

def build_baseline_prompt(question: str, history: List[Dict[str, Any]]) -> str:
    # Короткая история (последние 6 сообщений)
    turns = history[-6:] if history else []
    hist = []
    for m in turns:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            hist.append(f"Пользователь: {content}")
        elif role == "assistant":
            hist.append(f"Ассистент: {content}")
    hist_block = "\n".join(hist).strip()

    if hist_block:
        return (
            SYSTEM_PREFIX
            + "\nКОНТЕКСТ ДИАЛОГА:\n"
            + hist_block
            + "\n\nТЕКУЩИЙ ВОПРОС:\n"
            + question
            + "\n\nОТВЕТ:"
        )

    return SYSTEM_PREFIX + f"\nВОПРОС:\n{question}\n\nОТВЕТ:"


def build_rag_prompt(question: str, docs: str, history: List[Dict[str, Any]]) -> str:
    turns = history[-6:] if history else []
    hist = []
    for m in turns:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            hist.append(f"Пользователь: {content}")
        elif role == "assistant":
            hist.append(f"Ассистент: {content}")
    hist_block = "\n".join(hist).strip()

    parts = [RAG_PREFIX]
    if hist_block:
        parts.append("КОНТЕКСТ ДИАЛОГА:\n" + hist_block + "\n")
    parts.append("ФРАГМЕНТЫ ГК РФ:\n" + docs)
    parts.append("\nВОПРОС:\n" + question)
    parts.append("\nОТВЕТ:")
    return "\n".join(parts)


# =========================
# Chat Agents
# =========================
class BaseChatAgent:
    name: str = "base"

    def answer(self, question: str, history: List[Dict[str, Any]], cache: JsonlCache, **kwargs) -> AgentOutput:
        raise NotImplementedError


class BaselineLLMAgent(BaseChatAgent):
    def __init__(self, name: str, model: str, api_key: str):
        self.name = name
        self.model = model
        self.api_key = api_key

    def answer(self, question: str, history: List[Dict[str, Any]], cache: JsonlCache, **kwargs) -> AgentOutput:
        prompt = build_baseline_prompt(question, history)
        ans = llm_completion_cached_sync(
            prompt=prompt,
            model=self.model,
            api_key=self.api_key,
            cache=cache,
            cache_prefix=f"chat|ans|{self.name}|{sha(question)}",
            max_tokens=1200,
        )
        return AgentOutput(answer=ans, retrieved_ids=[], debug={"model": self.model})


class SimpleVectorRAGAgent(BaseChatAgent):
    name = "simple_vector_rag"

    def __init__(self, retriever: GKRetriever, store: ChunkStore, top_k: int = 6, max_doc_chars: int = 24000):
        self.retriever = retriever
        self.store = store
        self.top_k = top_k
        self.max_doc_chars = max_doc_chars

    def answer(self, question: str, history: List[Dict[str, Any]], cache: JsonlCache, **kwargs) -> AgentOutput:
        hits = self.retriever.search(question, top_k=self.top_k)
        retrieved = [h["id"] for h in hits]
        docs = self.store.format_docs(retrieved, max_chars=self.max_doc_chars)

        prompt = build_rag_prompt(question, docs, history)
        ans = llm_completion_cached_sync(
            prompt=prompt,
            model=ANSWER_MODEL,
            api_key=QWEN3_API_KEY,
            cache=cache,
            cache_prefix=f"chat|ans|{self.name}|{sha(question)}",
            max_tokens=1400,
        )
        return AgentOutput(
            answer=ans,
            retrieved_ids=retrieved,
            debug={"top_scores": [h["score"] for h in hits[:5]]},
        )


class BM25RAGAgent(BaseChatAgent):
    name = "bm25_rag"

    def __init__(self, bm25: BM25Index, store: ChunkStore, top_k: int = 6, cand_n: int = 80, max_doc_chars: int = 24000):
        self.bm25 = bm25
        self.store = store
        self.top_k = top_k
        self.cand_n = cand_n
        self.max_doc_chars = max_doc_chars

    def answer(self, question: str, history: List[Dict[str, Any]], cache: JsonlCache, **kwargs) -> AgentOutput:
        hits = self.bm25.search(question, top_k=self.cand_n)
        retrieved = [h["id"] for h in hits][: self.top_k]
        docs = self.store.format_docs(retrieved, max_chars=self.max_doc_chars)

        prompt = build_rag_prompt(question, docs, history)
        ans = llm_completion_cached_sync(
            prompt=prompt,
            model=ANSWER_MODEL,
            api_key=QWEN3_API_KEY,
            cache=cache,
            cache_prefix=f"chat|ans|{self.name}|{sha(question)}",
            max_tokens=1400,
        )
        return AgentOutput(
            answer=ans,
            retrieved_ids=retrieved,
            debug={"bm25_top_scores": [h["score"] for h in hits[:5]]},
        )


class HybridRAGAgent(BaseChatAgent):
    name = "hybrid_rag"

    def __init__(
        self,
        dense: GKRetriever,
        bm25: BM25Index,
        store: ChunkStore,
        top_k: int = 6,
        dense_top_n: int = 80,
        bm25_top_n: int = 80,
        alpha: float = 0.55,
        max_doc_chars: int = 24000,
    ):
        self.dense = dense
        self.bm25 = bm25
        self.store = store
        self.top_k = top_k
        self.dense_top_n = dense_top_n
        self.bm25_top_n = bm25_top_n
        self.alpha = alpha
        self.max_doc_chars = max_doc_chars

    def answer(self, question: str, history: List[Dict[str, Any]], cache: JsonlCache, **kwargs) -> AgentOutput:
        dense_hits = self.dense.search(question, top_k=self.dense_top_n)
        bm25_hits = self.bm25.search(question, top_k=self.bm25_top_n)

        dense_scores = {h["id"]: float(h["score"]) for h in dense_hits}
        bm25_scores = {h["id"]: float(h["score"]) for h in bm25_hits}

        dense_n = _minmax_norm(dense_scores)
        bm25_n = _minmax_norm(bm25_scores)

        cand_ids = set(dense_scores.keys()) | set(bm25_scores.keys())
        combined: List[Tuple[str, float]] = []
        for cid in cand_ids:
            sd = dense_n.get(cid, 0.0)
            sb = bm25_n.get(cid, 0.0)
            sc = self.alpha * sd + (1.0 - self.alpha) * sb
            combined.append((cid, sc))

        combined.sort(key=lambda x: x[1], reverse=True)
        retrieved = [cid for cid, _ in combined[: self.top_k]]

        docs = self.store.format_docs(retrieved, max_chars=self.max_doc_chars)
        prompt = build_rag_prompt(question, docs, history)

        ans = llm_completion_cached_sync(
            prompt=prompt,
            model=ANSWER_MODEL,
            api_key=QWEN3_API_KEY,
            cache=cache,
            cache_prefix=f"chat|ans|{self.name}|{sha(question)}",
            max_tokens=1400,
        )

        return AgentOutput(
            answer=ans,
            retrieved_ids=retrieved,
            debug={
                "alpha": self.alpha,
                "dense_top": [h["score"] for h in dense_hits[:5]],
                "bm25_top": [h["score"] for h in bm25_hits[:5]],
            },
        )


class LLMRerankRAGAgent(BaseChatAgent):
    name = "llm_rerank_rag"

    def __init__(
        self,
        base_hybrid: HybridRAGAgent,
        store: ChunkStore,
        top_k: int = 6,
        rerank_candidates: int = 40,
        max_doc_chars: int = 24000,
    ):
        self.base = base_hybrid
        self.store = store
        self.top_k = top_k
        self.rerank_candidates = rerank_candidates
        self.max_doc_chars = max_doc_chars

    def _candidate_brief(self, cid: str) -> str:
        meta = self.store.id2meta.get(cid, {})
        art = meta.get("article_number", "?")
        title = meta.get("article_title", "")
        text = self.store.id2text.get(cid, "")
        snippet = text[:1200].replace("\n", " ")
        return f"id={cid} | Статья {art}. {title} | snippet: {snippet}"

    def _rerank(self, question: str, candidate_ids: List[str], cache: JsonlCache) -> List[str]:
        lines = [self._candidate_brief(cid) for cid in candidate_ids]
        prompt = (
            "Ты ранжировщик для RAG по Гражданскому кодексу РФ.\n"
            "Тебе дан вопрос и список кандидатов-чанков (id + статья + сниппет).\n"
            "Отранжируй кандидатов по полезности для ответа на вопрос.\n"
            "Верни СТРОГО JSON вида {\"ranked_ids\": [\"id1\",\"id2\", ...]}.\n"
            "Никакого текста кроме JSON.\n\n"
            f"Вопрос: {question}\n\n"
            "Кандидаты:\n" + "\n".join(lines)
        )

        out = llm_completion_cached_sync(
            prompt=prompt,
            model=JUDGE_MODEL,
            api_key=QWEN3_API_KEY,
            cache=cache,
            cache_prefix=f"chat|rerank|{self.name}|{sha(question)}",
            max_tokens=400,
        )

        obj = extract_json_object(out) or {}
        ranked = obj.get("ranked_ids")

        if isinstance(ranked, list):
            ranked = [x for x in ranked if isinstance(x, str)]
            cand_set = set(candidate_ids)
            ranked = [cid for cid in ranked if cid in cand_set]
            tail = [cid for cid in candidate_ids if cid not in set(ranked)]
            return ranked + tail

        return candidate_ids

    def answer(self, question: str, history: List[Dict[str, Any]], cache: JsonlCache, **kwargs) -> AgentOutput:
        # 1) candidates from hybrid (expanded)
        dense_hits = self.base.dense.search(question, top_k=self.base.dense_top_n)
        bm25_hits = self.base.bm25.search(question, top_k=self.base.bm25_top_n)

        dense_scores = {h["id"]: float(h["score"]) for h in dense_hits}
        bm25_scores = {h["id"]: float(h["score"]) for h in bm25_hits}
        dense_n = _minmax_norm(dense_scores)
        bm25_n = _minmax_norm(bm25_scores)

        cand_ids = list(set(dense_scores.keys()) | set(bm25_scores.keys()))
        combined = []
        for cid in cand_ids:
            sd = dense_n.get(cid, 0.0)
            sb = bm25_n.get(cid, 0.0)
            sc = self.base.alpha * sd + (1.0 - self.base.alpha) * sb
            combined.append((cid, sc))
        combined.sort(key=lambda x: x[1], reverse=True)

        candidates = [cid for cid, _ in combined[: self.rerank_candidates]]

        # 2) rerank
        ranked = self._rerank(question=question, candidate_ids=candidates, cache=cache)

        # 3) answer from top_k
        retrieved = ranked[: self.top_k]
        docs = self.store.format_docs(retrieved, max_chars=self.max_doc_chars)
        prompt = build_rag_prompt(question, docs, history)

        ans = llm_completion_cached_sync(
            prompt=prompt,
            model=ANSWER_MODEL,
            api_key=QWEN3_API_KEY,
            cache=cache,
            cache_prefix=f"chat|ans|{self.name}|{sha(question)}",
            max_tokens=1400,
        )

        return AgentOutput(
            answer=ans,
            retrieved_ids=retrieved,
            debug={"candidates": candidates, "reranked_head": ranked[:10]},
        )


class MultiQueryHybridRAGAgent(BaseChatAgent):
    name = "multiquery_hybrid_rag"

    def __init__(
        self,
        hybrid: HybridRAGAgent,
        store: ChunkStore,
        top_k: int = 6,
        n_queries: int = 4,
        per_query_top_n: int = 50,
        max_doc_chars: int = 24000,
    ):
        self.hybrid = hybrid
        self.store = store
        self.top_k = top_k
        self.n_queries = n_queries
        self.per_query_top_n = per_query_top_n
        self.max_doc_chars = max_doc_chars

    def _gen_queries(self, question: str, cache: JsonlCache) -> List[str]:
        prompt = (
            "Сгенерируй несколько вариантов поискового запроса для поиска нормы в ГК РФ.\n"
            "Нужны короткие формулировки, без воды.\n"
            f"Дай ровно {self.n_queries} варианта.\n"
            "Верни строго JSON вида {\"queries\": [\"...\", \"...\", ...]}.\n\n"
            f"Исходный вопрос: {question}"
        )

        out = llm_completion_cached_sync(
            prompt=prompt,
            model=JUDGE_MODEL,
            api_key=QWEN3_API_KEY,
            cache=cache,
            cache_prefix=f"chat|multiq|{self.name}|{sha(question)}",
            max_tokens=250,
        )

        obj = extract_json_object(out) or {}
        queries = obj.get("queries")
        if isinstance(queries, list):
            qs = []
            for q in queries:
                if isinstance(q, str):
                    q = q.strip()
                    if q:
                        qs.append(q)
            qs = qs[: self.n_queries]
            if qs:
                return qs

        return [question]

    def answer(self, question: str, history: List[Dict[str, Any]], cache: JsonlCache, **kwargs) -> AgentOutput:
        queries = self._gen_queries(question, cache)

        runs = []
        for q in queries:
            dense_hits = self.hybrid.dense.search(q, top_k=self.hybrid.dense_top_n)
            bm25_hits = self.hybrid.bm25.search(q, top_k=self.hybrid.bm25_top_n)

            dense_scores = {h["id"]: float(h["score"]) for h in dense_hits}
            bm25_scores = {h["id"]: float(h["score"]) for h in bm25_hits}
            dense_n = _minmax_norm(dense_scores)
            bm25_n = _minmax_norm(bm25_scores)

            cand = list(set(dense_scores.keys()) | set(bm25_scores.keys()))
            combined = []
            for cid in cand:
                sd = dense_n.get(cid, 0.0)
                sb = bm25_n.get(cid, 0.0)
                sc = self.hybrid.alpha * sd + (1.0 - self.hybrid.alpha) * sb
                combined.append({"id": cid, "score": sc})
            combined.sort(key=lambda x: x["score"], reverse=True)
            runs.append(combined[: self.per_query_top_n])

        merged = _merge_rankings_maxscore(runs)
        retrieved = [cid for cid, _ in merged[: self.top_k]]

        docs = self.store.format_docs(retrieved, max_chars=self.max_doc_chars)
        prompt = build_rag_prompt(question, docs, history)

        ans = llm_completion_cached_sync(
            prompt=prompt,
            model=ANSWER_MODEL,
            api_key=QWEN3_API_KEY,
            cache=cache,
            cache_prefix=f"chat|ans|{self.name}|{sha(question)}",
            max_tokens=1400,
        )

        return AgentOutput(
            answer=ans,
            retrieved_ids=retrieved,
            debug={"queries": queries, "merged_top": merged[:10]},
        )


# =========================
# Resource loaders (cached)
# =========================
@st.cache_resource
def get_llm_cache() -> JsonlCache:
    return JsonlCache(LLM_CACHE_PATH)

@st.cache_resource
def load_store() -> ChunkStore:
    if not os.path.exists(CHUNKS_JSONL):
        raise FileNotFoundError(f"CHUNKS_JSONL not found: {CHUNKS_JSONL}")
    return ChunkStore(CHUNKS_JSONL)

@st.cache_resource
def load_dense_retriever() -> GKRetriever:
    for p in (EMB_PATH, META_PATH, FRIDA_MODEL_PATH):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required path not found: {p}")
    return GKRetriever(EMB_PATH, META_PATH, FRIDA_MODEL_PATH)

@st.cache_resource
def load_bm25_index() -> BM25Index:
    store = load_store()

    # пробуем пикл
    if os.path.exists(BM25_PICKLE_PATH):
        try:
            with open(BM25_PICKLE_PATH, "rb") as f:
                obj = pickle.load(f)
            if isinstance(obj, BM25Index):
                return obj
        except Exception:
            pass  # построим заново

    doc_ids = list(store.id2text.keys())
    texts = [store.id2text[cid] for cid in doc_ids]
    bm25 = BM25Index(doc_ids=doc_ids, texts=texts, k1=BM25_K1, b=BM25_B)

    try:
        with open(BM25_PICKLE_PATH, "wb") as f:
            pickle.dump(bm25, f)
    except Exception:
        pass

    return bm25


# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="QA чат по ГК РФ (RAG)", page_icon="📚", layout="wide")

st.title("📚 QA чат по Гражданскому кодексу РФ")
st.caption("Выберите тип агента (baseline / RAG) и задавайте вопросы. Если ответа нет в ГК РФ — ассистент должен сказать «Я не знаю».")

with st.sidebar:
    st.header("Настройки")

    agent_options = [
        ("baseline_qwen3", "Baseline (Qwen3)"),
        ("baseline_gpt5", "Baseline (GPT-5)"),
        ("simple_vector_rag", "Dense RAG (FRIDA embeddings)"),
        ("bm25_rag", "BM25 RAG (sparse)"),
        ("hybrid_rag", "Hybrid RAG (dense + BM25)"),
        ("llm_rerank_rag", "Hybrid + LLM Rerank"),
        ("multiquery_hybrid_rag", "MultiQuery + Hybrid"),
    ]

    default_agent_key = "hybrid_rag"
    agent_key = st.selectbox(
        "Агент",
        options=[k for k, _ in agent_options],
        format_func=lambda k: dict(agent_options)[k],
        index=[k for k, _ in agent_options].index(default_agent_key),
    )

    top_k = st.slider("TOP_K (сколько чанков в контекст)", 2, 20, TOP_K_DEFAULT, 1)
    max_doc_chars = st.slider("Лимит символов фрагментов", 4000, 40000, MAX_DOC_CHARS_DEFAULT, 1000)

    with st.expander("Продвинутые параметры", expanded=False):
        alpha = st.slider("HYBRID_ALPHA (вес dense)", 0.0, 1.0, float(HYBRID_ALPHA), 0.01)
        dense_top_n = st.slider("DENSE_TOP_N (кандидаты)", 10, 300, int(DENSE_TOP_N), 5)
        bm25_top_n = st.slider("BM25_TOP_N (кандидаты)", 10, 300, int(BM25_TOP_N), 5)
        rerank_candidates = st.slider("RERANK_CANDIDATES", 10, 200, int(RERANK_CANDIDATES), 5)
        multiquery_n = st.slider("MULTIQUERY_N", 1, 10, int(MULTIQUERY_N), 1)

    show_sources = st.checkbox("Показывать источники (чанки)", value=True)
    show_debug = st.checkbox("Показывать debug", value=False)

    if st.button("🧹 Очистить чат"):
        st.session_state.pop("messages", None)
        st.rerun()

# Проверка ключей
if not QWEN3_API_KEY and agent_key not in ("baseline_gpt5",):
    st.warning("Не задан QWEN3_API_KEY (или LLM_API_KEY). Для RAG/судьи/ответов он нужен.", icon="⚠️")
if agent_key == "baseline_gpt5" and not GPT5_API_KEY:
    st.warning("Не задан API_KEY_GPT5, baseline_gpt5 работать не будет.", icon="⚠️")

# Инициализация состояния
if "messages" not in st.session_state:
    st.session_state.messages = []

cache = get_llm_cache()

# Тяжёлые ресурсы лениво: загружаем только если нужен выбранному агенту
def build_agent() -> BaseChatAgent:
    # baseline агенты не требуют ретриверов
    if agent_key == "baseline_qwen3":
        return BaselineLLMAgent(name="baseline_qwen3", model=QWEN3_MODEL, api_key=QWEN3_API_KEY)
    if agent_key == "baseline_gpt5":
        return BaselineLLMAgent(name="baseline_gpt5", model=GPT5_MODEL, api_key=GPT5_API_KEY)

    store = load_store()

    if agent_key == "simple_vector_rag":
        dense = load_dense_retriever()
        return SimpleVectorRAGAgent(retriever=dense, store=store, top_k=top_k, max_doc_chars=max_doc_chars)

    bm25 = load_bm25_index()

    if agent_key == "bm25_rag":
        return BM25RAGAgent(bm25=bm25, store=store, top_k=top_k, cand_n=bm25_top_n, max_doc_chars=max_doc_chars)

    dense = load_dense_retriever()
    hybrid = HybridRAGAgent(
        dense=dense,
        bm25=bm25,
        store=store,
        top_k=top_k,
        dense_top_n=dense_top_n,
        bm25_top_n=bm25_top_n,
        alpha=alpha,
        max_doc_chars=max_doc_chars,
    )

    if agent_key == "hybrid_rag":
        return hybrid

    if agent_key == "llm_rerank_rag":
        return LLMRerankRAGAgent(
            base_hybrid=hybrid,
            store=store,
            top_k=top_k,
            rerank_candidates=rerank_candidates,
            max_doc_chars=max_doc_chars,
        )

    if agent_key == "multiquery_hybrid_rag":
        return MultiQueryHybridRAGAgent(
            hybrid=hybrid,
            store=store,
            top_k=top_k,
            n_queries=multiquery_n,
            per_query_top_n=50,
            max_doc_chars=max_doc_chars,
        )

    # fallback
    return hybrid


agent = build_agent()

# Рендер истории
for m in st.session_state.messages:
    role = m.get("role", "assistant")
    with st.chat_message(role):
        st.markdown(m.get("content", ""))

        if role == "assistant" and show_sources:
            retrieved_ids = m.get("retrieved_ids") or []
            if retrieved_ids:
                store = load_store()
                with st.expander("Источники (чанки)", expanded=False):
                    for i, cid in enumerate(retrieved_ids, start=1):
                        meta = store.id2meta.get(cid, {})
                        art = meta.get("article_number", "?")
                        title = meta.get("article_title", "")
                        snippet = (store.id2text.get(cid, "")[:600] or "").replace("\n", " ")
                        st.markdown(f"**[{i}] Статья {art}. {title}**  \n`{cid}`  \n{snippet}…")

        if role == "assistant" and show_debug:
            dbg = m.get("debug")
            if dbg:
                with st.expander("Debug", expanded=False):
                    st.json(dbg)

# Ввод
question = st.chat_input("Задайте вопрос по ГК РФ…")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Готовлю ответ…"):
            t0 = time.time()
            out = agent.answer(
                question=question,
                history=st.session_state.messages,
                cache=cache,
            )
            dt = time.time() - t0

        st.markdown(out.answer)

        if show_sources and out.retrieved_ids:
            store = load_store()
            with st.expander("Источники (чанки)", expanded=False):
                for i, cid in enumerate(out.retrieved_ids, start=1):
                    meta = store.id2meta.get(cid, {})
                    art = meta.get("article_number", "?")
                    title = meta.get("article_title", "")
                    snippet = (store.id2text.get(cid, "")[:600] or "").replace("\n", " ")
                    st.markdown(f"**[{i}] Статья {art}. {title}**  \n`{cid}`  \n{snippet}…")

        if show_debug and out.debug:
            with st.expander("Debug", expanded=False):
                dbg = dict(out.debug)
                dbg["latency_sec"] = round(dt, 3)
                st.json(dbg)

        st.caption(f"⏱️ {dt:.2f} сек | агент: {agent.name if hasattr(agent, 'name') else agent_key}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": out.answer,
        "retrieved_ids": out.retrieved_ids,
        "debug": out.debug,
    })
