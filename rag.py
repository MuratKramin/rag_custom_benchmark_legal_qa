# %%
import os
import re
import json
import math
import asyncio
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

import httpx
import litellm

# =========================
# CONFIG (env)
# =========================


# --- Extra params for new RAG agents ---
BM25_K1 = float(os.getenv("BM25_K1", "1.2"))
BM25_B = float(os.getenv("BM25_B", "0.75"))

BM25_TOP_N = int(os.getenv("BM25_TOP_N", "80"))              # кандидаты от BM25
DENSE_TOP_N = int(os.getenv("DENSE_TOP_N", "80"))            # кандидаты от dense
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.55"))      # вес dense в hybrid (0..1)

RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "40"))  # сколько кандидатов отдавать на LLM-rerank
MULTIQUERY_N = int(os.getenv("MULTIQUERY_N", "4"))             # сколько query-рефразов генерить


#===============
BASE_URL = ""

QWEN3_API_KEY=""

QWEN3_MODEL = os.getenv("LLM_QWEN3_MODEL")

ANSWER_MODEL = os.getenv("LLM_ANSWER_MODEL")
JUDGE_MODEL = os.getenv("LLM_JUDGE_MODEL", ANSWER_MODEL)

# ===== GPT-5 (baseline #2) =====
GPT5_API_KEY = os.getenv("API_KEY_GPT5", ""  )
GPT5_MODEL = os.getenv("LLM_GPT5_MODEL")


DATASETS_DIR = os.getenv("DATASETS_DIR", "data/generated_datasets_gk_v8_600")
CHUNKS_JSONL = os.getenv("CHUNKS_JSONL", "data/gk_1_chunks_v1.jsonl")
EMB_PATH = os.getenv("EMB_PATH", "data/gk_1_chunks_frida_embeddings.npy")
META_PATH = os.getenv("META_PATH", "data/gk_1_chunks_frida_meta.jsonl")
FRIDA_MODEL_PATH = os.getenv("FRIDA_MODEL_PATH", "models/FRIDA")

TOP_K = int(os.getenv("TOP_K", "6"))  # сколько брать чанков в RAG
EVAL_RETRIEVAL_K = int(os.getenv("EVAL_RETRIEVAL_K", "20"))  # @k для retrieval-метрик

MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "10"))
LIMIT_PER_DATASET = int(os.getenv("LIMIT_PER_DATASET", "0")) or None

LIMIT_PER_DATASET = 60

ENABLE_JUDGE_SHORTQA = bool(int(os.getenv("ENABLE_JUDGE_SHORTQA", "1")))

CACHE_PATH = os.getenv("CACHE_PATH", "data/eval_cache.jsonl")
OUT_DIR = os.getenv("OUT_DIR", "data/eval_out")

# SSL workaround: используем sync httpx клиент без проверки
litellm.client_session = httpx.Client(verify=False)


# =========================
# IO utils
# =========================
def read_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def list_jsonl(dir_path: str) -> List[str]:
    files = []
    for fn in os.listdir(dir_path):
        if fn.endswith(".jsonl"):
            files.append(os.path.join(dir_path, fn))
    return sorted(files)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class JsonlCache:
    """
    Append-only key-value cache.
    """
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
    return "gpt-5" in m  # достаточно для openrouter/openai/gpt-5-codex

async def llm_completion(
    prompt: str,
    model: str,
    api_key: str,
    temperature: float = 0.0,
    max_tokens: int = 3000,
) -> str:
    messages = [{"role": "user", "content": prompt}]

    # GPT-5: просим сразу финал, иначе он может всё сжечь в reasoning
    if _is_gpt5(model):
        messages = [{
            "role": "user",
            "content": "Не делай рассуждений. Дай только финальный ответ.\n\n" + prompt
        }]
        max_tokens = max(max_tokens, 3000)  # для надёжности в eval

    kwargs = dict(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        #temperature=temperature,
        base_url=BASE_URL,
        api_key=api_key,
        custom_llm_provider="openai",
    )

    # НЕ передаём temperature для GPT-5 (иначе падает)
    if not _is_gpt5(model):
        kwargs["temperature"] = temperature

    resp = await asyncio.to_thread(litellm.completion, **kwargs)
    #print("raw response", resp)
    #print("promtik: ",prompt)
    return resp["choices"][0]["message"]["content"].strip()


async def llm_completion_cached(
    prompt: str,
    model: str,
    api_key: str,
    cache: JsonlCache,
    sem: asyncio.Semaphore,
    cache_prefix: str,
    temperature: float = 0.0,
    max_tokens: int = 3000,
) -> str:
    # ключ учитывает модель + ключ → кэш не смешивается
    key = f"{cache_prefix}|{model}|{sha(api_key)}|t={temperature}|mt={max_tokens}|{sha(prompt)}"
    cached = cache.get(key)
    if cached is not None:
        return str(cached)

    async with sem:
        out = await llm_completion(
            prompt,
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
# Retriever (your approach)
# =========================
from sentence_transformers import SentenceTransformer

class GKRetriever:
    def __init__(self, emb_path: str, meta_path: str, model_path: str):
        self.emb = np.load(emb_path)  # (N, D), assumed normalized
        self.meta = []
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
# BM25 index (pure python)
# =========================
def tokenize_ru(text: str) -> List[str]:
    """
    Простой токенайзер: нижний регистр, слова/цифры/подчёркивание (включая кириллицу).
    """
    text = (text or "").lower()
    return re.findall(r"[\w\d]+", text, flags=re.UNICODE)


class BM25Index:
    """
    Лёгкая реализация BM25 по коллекции документов (чанков).
    Хранит:
      - doc_ids: список chunk_id
      - tf: список dict(term->freq) по документам
      - df: dict(term->docfreq)
      - idf: dict(term->idf)
    """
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

        # IDF (BM25+)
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
# Agents interface
# =========================
@dataclass
class AgentOutput:
    answer: str
    retrieved_ids: List[str]
    debug: Optional[Dict[str, Any]] = None


class BaseAgent:
    name: str = "base"

    async def run(
        self,
        item: Dict[str, Any],
        question: str,
        instruction_prompt: str,
        cache: JsonlCache,
        sem: asyncio.Semaphore,
    ) -> AgentOutput:
        raise NotImplementedError

BASELINE_PREFIX = (
    "Ты QA-ассистент по ГК РФ.\n"
    "Отвечай строго по нормам ГК РФ.\n"
    "Если в ГК РФ нет ответа или ты не уверен — скажи строго: \"Я не знаю\".\n\n"
)


class BaselineLLMAgent(BaseAgent):
    def __init__(self, name: str, model: str, api_key: str):
        self.name = name
        self.model = model
        self.api_key = api_key

    async def run(self, item, question, instruction_prompt, cache, sem) -> AgentOutput:
        ans = await llm_completion_cached(
            BASELINE_PREFIX+instruction_prompt,
            model=self.model,
            api_key=self.api_key,
            cache=cache,
            sem=sem,
            cache_prefix=f"ans|{self.name}|{item.get('id','')}",
        )
        return AgentOutput(answer=ans, retrieved_ids=[])



class SimpleVectorRAGAgent(BaseAgent):
    """
    1) retrieve top_k chunks by cosine
    2) add them to prompt
    3) ask LLM to follow instruction_prompt strictly
    """
    name = "simple_vector_rag"

    def __init__(self, retriever: GKRetriever, store: ChunkStore, top_k: int = 20):
        self.retriever = retriever
        self.store = store
        self.top_k = top_k

    def build_rag_prompt(self, instruction_prompt: str, docs: str) -> str:
        return (
            "Ты QA-ассистент по ГК РФ.\n"
            #"Используй ТОЛЬКО приведённые фрагменты ГК РФ.\n" 
            "Используй приведённые фрагменты ГК РФ как помощь для ответа."
            "Если ответа нет во фрагментах — следуй формату инструкции (часто: «Я не знаю»).\n\n"
            f"ИНСТРУКЦИЯ/ФОРМАТ:\n{instruction_prompt}\n\n"
            f"ФРАГМЕНТЫ ГК РФ:\n{docs}"
        )

    async def run(self, item, question, instruction_prompt, cache, sem) -> AgentOutput:
        hits = self.retriever.search(question, top_k=self.top_k)
        retrieved = [h["id"] for h in hits]
        docs = self.store.format_docs(retrieved)

        rag_prompt = self.build_rag_prompt(instruction_prompt, docs)
        ans = await llm_completion_cached(
            rag_prompt,
            model=ANSWER_MODEL,
            api_key=QWEN3_API_KEY,
            cache=cache,
            sem=sem,
            cache_prefix=f"ans|{self.name}|{item.get('id','')}",
        )
        return AgentOutput(answer=ans, retrieved_ids=retrieved, debug={"top_scores": [h["score"] for h in hits[:5]]})




def _minmax_norm(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    mn, mx = min(vals), max(vals)
    if abs(mx - mn) < 1e-12:
        return {k: 1.0 for k in scores.keys()}
    return {k: (v - mn) / (mx - mn) for k, v in scores.items()}


def _merge_rankings_maxscore(runs: List[List[Dict[str, Any]]]) -> List[Tuple[str, float]]:
    """
    Сливает несколько выдач (списки {id, score}) в одну:
    итоговый score = max(score среди выдач)
    """
    best: Dict[str, float] = {}
    for lst in runs:
        for it in lst:
            cid = it["id"]
            sc = float(it.get("score", 0.0))
            if cid not in best or sc > best[cid]:
                best[cid] = sc
    return sorted(best.items(), key=lambda x: x[1], reverse=True)


class BM25RAGAgent(BaseAgent):
    """
    Sparse RAG: BM25 по текстам чанков.
    """
    name = "bm25_rag"

    def __init__(self, bm25: BM25Index, store: ChunkStore, top_k: int = 20, cand_n: int = 80):
        self.bm25 = bm25
        self.store = store
        self.top_k = top_k
        self.cand_n = cand_n

    def build_prompt(self, instruction_prompt: str, docs: str) -> str:
        return (
            "Ты QA-ассистент по ГК РФ.\n"
            #"Используй ТОЛЬКО приведённые фрагменты ГК РФ.\n" 
            "Используй приведённые фрагменты ГК РФ как помощь для ответа."
            "Если ответа нет во фрагментах — следуй формату инструкции (часто: «Я не знаю»).\n\n"
            f"ИНСТРУКЦИЯ/ФОРМАТ:\n{instruction_prompt}\n\n"
            f"ФРАГМЕНТЫ ГК РФ:\n{docs}"
        )

    async def run(self, item, question, instruction_prompt, cache, sem) -> AgentOutput:
        hits = self.bm25.search(question, top_k=self.cand_n)
        retrieved = [h["id"] for h in hits][:self.top_k]
        docs = self.store.format_docs(retrieved)
        prompt = self.build_prompt(instruction_prompt, docs)

        ans = await llm_completion_cached(
            prompt,
            model=ANSWER_MODEL,
            api_key=QWEN3_API_KEY,
            cache=cache,
            sem=sem,
            cache_prefix=f"ans|{self.name}|{item.get('id','')}",
        )
        return AgentOutput(answer=ans, retrieved_ids=retrieved, debug={"bm25_top_scores": [h["score"] for h in hits[:5]]})


class HybridRAGAgent(BaseAgent):
    """
    Hybrid RAG: dense (FRIDA cosine) + sparse (BM25).
    Объединяем кандидатов и комбинируем нормализованные скоринги:
      score = alpha * dense_norm + (1-alpha) * bm25_norm
    """
    name = "hybrid_rag"

    def __init__(
        self,
        dense: GKRetriever,
        bm25: BM25Index,
        store: ChunkStore,
        top_k: int = 20,
        dense_top_n: int = 80,
        bm25_top_n: int = 80,
        alpha: float = 0.55,
    ):
        self.dense = dense
        self.bm25 = bm25
        self.store = store
        self.top_k = top_k
        self.dense_top_n = dense_top_n
        self.bm25_top_n = bm25_top_n
        self.alpha = alpha

    def build_prompt(self, instruction_prompt: str, docs: str) -> str:
        return (
            "Ты QA-ассистент по ГК РФ.\n"
            #"Используй ТОЛЬКО приведённые фрагменты ГК РФ.\n" 
            "Используй приведённые фрагменты ГК РФ как помощь для ответа."
            "Если ответа нет во фрагментах — следуй формату инструкции (часто: «Я не знаю»).\n\n"
            f"ИНСТРУКЦИЯ/ФОРМАТ:\n{instruction_prompt}\n\n"
            f"ФРАГМЕНТЫ ГК РФ:\n{docs}"
        )

    async def run(self, item, question, instruction_prompt, cache, sem) -> AgentOutput:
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
        retrieved = [cid for cid, _ in combined[:self.top_k]]

        docs = self.store.format_docs(retrieved)
        prompt = self.build_prompt(instruction_prompt, docs)

        ans = await llm_completion_cached(
            prompt,
            model=ANSWER_MODEL,
            api_key=QWEN3_API_KEY,
            cache=cache,
            sem=sem,
            cache_prefix=f"ans|{self.name}|{item.get('id','')}",
        )
        return AgentOutput(
            answer=ans,
            retrieved_ids=retrieved,
            debug={"alpha": self.alpha, "dense_top": [h["score"] for h in dense_hits[:5]], "bm25_top": [h["score"] for h in bm25_hits[:5]]},
        )


class LLMRerankRAGAgent(BaseAgent):
    """
    Retrieve -> LLM rerank -> Answer.
    Обычно в качестве retrieve используем hybrid.
    """
    name = "llm_rerank_rag"

    def __init__(
        self,
        base_retriever: HybridRAGAgent,
        store: ChunkStore,
        top_k: int = 20,
        rerank_candidates: int = 40,
    ):
        self.base = base_retriever
        self.store = store
        self.top_k = top_k
        self.rerank_candidates = rerank_candidates

    def _candidate_brief(self, cid: str) -> str:
        meta = self.store.id2meta.get(cid, {})
        art = meta.get("article_number", "?")
        title = meta.get("article_title", "")
        text = self.store.id2text.get(cid, "")
        # snippet = text[:350].replace("\n", " ")
        snippet = text[:1200].replace("\n", " ")
        return f"id={cid} | Статья {art}. {title} | snippet: {snippet}"

    async def _rerank(self, question: str, candidate_ids: List[str], cache: JsonlCache, sem: asyncio.Semaphore, cache_key_seed: str) -> List[str]:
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

        out = await llm_completion_cached(
            prompt,
            model=JUDGE_MODEL,  # можно тем же
            api_key=QWEN3_API_KEY,
            cache=cache,
            sem=sem,
            cache_prefix=f"rerank|{self.name}|{cache_key_seed}",
            max_tokens=400,
        )
        obj = extract_json_object(out) or {}
        ranked = obj.get("ranked_ids")

        if isinstance(ranked, list):
            ranked = [x for x in ranked if isinstance(x, str)]
            # фильтруем неизвестные и сохраняем порядок
            cand_set = set(candidate_ids)
            ranked = [cid for cid in ranked if cid in cand_set]
            # добавим пропущенные в конец
            tail = [cid for cid in candidate_ids if cid not in set(ranked)]
            return ranked + tail

        # fallback: без изменений
        return candidate_ids

    async def run(self, item, question, instruction_prompt, cache, sem) -> AgentOutput:
        # 1) base retrieve (hybrid), но расширим top_k до candidates
        #    для этого вручную сделаем hybrid выдачу на N и возьмем ids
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

        # 2) rerank LLM
        ranked = await self._rerank(
            question=question,
            candidate_ids=candidates,
            cache=cache,
            sem=sem,
            cache_key_seed=item.get("id", sha(question)),
        )

        # 3) take top_k for context
        retrieved = ranked[: self.top_k]
        docs = self.store.format_docs(retrieved)

        prompt = (
            "Ты QA-ассистент по ГК РФ.\n"
            #"Используй ТОЛЬКО приведённые фрагменты ГК РФ.\n" 
            "Используй приведённые фрагменты ГК РФ как помощь для ответа."
            "Если ответа нет во фрагментах — следуй формату инструкции (часто: «Я не знаю»).\n\n"
            f"ИНСТРУКЦИЯ/ФОРМАТ:\n{instruction_prompt}\n\n"
            f"ФРАГМЕНТЫ ГК РФ:\n{docs}"
        )

        ans = await llm_completion_cached(
            prompt,
            model=ANSWER_MODEL,
            api_key=QWEN3_API_KEY,
            cache=cache,
            sem=sem,
            cache_prefix=f"ans|{self.name}|{item.get('id','')}",
        )

        return AgentOutput(
            answer=ans,
            retrieved_ids=retrieved,
            debug={"candidates": candidates, "reranked_head": ranked[:10]},
        )


class MultiQueryHybridRAGAgent(BaseAgent):
    """
    LLM -> генерит несколько поисковых запросов -> hybrid retrieval по каждому -> merge -> answer.
    """
    name = "multiquery_hybrid_rag"

    def __init__(
        self,
        hybrid: HybridRAGAgent,
        store: ChunkStore,
        top_k: int = 20,
        n_queries: int = 4,
        per_query_top_n: int = 50,
    ):
        self.hybrid = hybrid
        self.store = store
        self.top_k = top_k
        self.n_queries = n_queries
        self.per_query_top_n = per_query_top_n

    async def _gen_queries(self, question: str, cache: JsonlCache, sem: asyncio.Semaphore, cache_key_seed: str) -> List[str]:
        prompt = (
            "Сгенерируй несколько вариантов поискового запроса для поиска нормы в ГК РФ.\n"
            "Нужны короткие формулировки, без воды.\n"
            f"Дай ровно {self.n_queries} варианта.\n"
            "Верни строго JSON вида {\"queries\": [\"...\", \"...\", ...]}.\n\n"
            f"Исходный вопрос: {question}"
        )

        out = await llm_completion_cached(
            prompt,
            model=JUDGE_MODEL,
            api_key=QWEN3_API_KEY,
            cache=cache,
            sem=sem,
            cache_prefix=f"multiq|{self.name}|{cache_key_seed}",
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

        # fallback: просто повтор исходного
        return [question]

    async def run(self, item, question, instruction_prompt, cache, sem) -> AgentOutput:
        queries = await self._gen_queries(question, cache, sem, item.get("id", sha(question)))

        # для каждой query делаем hybrid выдачу, но нам нужно top_n (per_query_top_n)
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

        docs = self.store.format_docs(retrieved)
        prompt = (
            "Ты QA-ассистент по ГК РФ.\n"
            #"Используй ТОЛЬКО приведённые фрагменты ГК РФ.\n" 
            "Используй приведённые фрагменты ГК РФ как помощь для ответа."
            "Если ответа нет во фрагментах — следуй формату инструкции (часто: «Я не знаю»).\n\n"
            f"ИНСТРУКЦИЯ/ФОРМАТ:\n{instruction_prompt}\n\n"
            f"ФРАГМЕНТЫ ГК РФ:\n{docs}"
        )

        ans = await llm_completion_cached(
            prompt,
            model=ANSWER_MODEL,
            api_key=QWEN3_API_KEY,
            cache=cache,
            sem=sem,
            cache_prefix=f"ans|{self.name}|{item.get('id','')}",
        )

        return AgentOutput(
            answer=ans,
            retrieved_ids=retrieved,
            debug={"queries": queries, "merged_top": merged[:10]},
        )


# =========================
# Prompt builder per item
# =========================
def build_instruction_prompt(item: Dict[str, Any]) -> Tuple[str, str]:
    """
    Returns (instruction_prompt_ready_for_llm, question_str_for_retriever)
    """
    q = item["question"]
    tpl = item["eval_prompts"]["answer_prompt_template"]

    if "{options}" in tpl:
        options = item["gold"]["options"]
        letters = "ABCDE"
        opt_lines = [f"{letters[i]}) {opt}" for i, opt in enumerate(options)]
        tpl = tpl.format(question=q, options="\n".join(opt_lines))
    else:
        tpl = tpl.format(question=q)

    return tpl, q


# =========================
# Metrics
# =========================
# Strict normalize (as in seminar style): removes spaces/punct
def normalize_strict(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"[^\d\w]", "", s, flags=re.UNICODE)
    return s

# Soft normalize for word-level metrics: keep spaces
def normalize_soft_words(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^\w\s\d]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def em_strict(gold: str, pred: str) -> int:
    return int(normalize_strict(gold) == normalize_strict(pred))

def f1_word_level(gold: str, pred: str) -> float:
    g = normalize_soft_words(gold).split()
    p = normalize_soft_words(pred).split()
    if not g or not p:
        return 0.0
    gs, ps = set(g), set(p)
    inter = len(gs & ps)
    prec = inter / max(1, len(ps))
    rec = inter / max(1, len(gs))
    return 0.0 if (prec + rec) == 0 else (2 * prec * rec / (prec + rec))

# token-F1 (optional, depends on tiktoken availability)
try:
    import tiktoken
    _tok = tiktoken.encoding_for_model("gpt-4.1")
except Exception:
    _tok = None

def f1_token_level(gold: str, pred: str) -> float:
    if _tok is None:
        return float("nan")
    g = normalize_strict(gold)
    p = normalize_strict(pred)
    if not g or not p:
        return 0.0
    gs = set(_tok.encode(g))
    ps = set(_tok.encode(p))
    inter = len(gs & ps)
    prec = inter / max(1, len(ps))
    rec = inter / max(1, len(gs))
    return 0.0 if (prec + rec) == 0 else (2 * prec * rec / (prec + rec))


# def parse_yesno(text: str) -> Optional[str]:
#     t = (text or "").strip().lower()
#     if t.startswith("да"):
#         return "yes"
#     if t.startswith("нет"):
#         return "no"
#     return None

def parse_yesno(text: str) -> Optional[str]:
    t = (text or "").strip().lower()

    # быстрый путь
    if t.startswith("да"):
        return "yes"
    if t.startswith("нет"):
        return "no"

    # "ответ: да/нет"
    m = re.search(r"^(?:ответ|ans|answer)\s*[:\-]?\s*(да|нет)\b", t, flags=re.IGNORECASE)
    if m:
        return "yes" if m.group(1).lower() == "да" else "no"

    # иначе: если встречается только одно из слов
    has_da = re.search(r"\bда\b", t) is not None
    has_net = re.search(r"\bнет\b", t) is not None
    if has_da and not has_net:
        return "yes"
    if has_net and not has_da:
        return "no"
    return None



def parse_mcq_choice(text: str, options: List[str]) -> Optional[int]:
    t = (text or "").strip()
    tl = t.lower()
    if "я не знаю" in tl:
        return options.index("Я не знаю") if "Я не знаю" in options else None

    m = re.search(r"\b([ABCDE])\b", t.upper())

    if m:
        return ord(m.group(1)) - ord("A")

    # fallback: match by normalized overlap
    t_norm = normalize_strict(t)
    best_i, best_s = None, -1
    for i, opt in enumerate(options):
        o_norm = normalize_strict(opt)
        s = len(set(t_norm) & set(o_norm))
        if s > best_s:
            best_s = s
            best_i = i
    return best_i


def is_abstain(text: str) -> bool:
    t = (text or "").strip().lower()
    return t == "я не знаю" or t.startswith("я не знаю")


def multihop_points_f1(pred_text: str, gold_points: List[str]) -> Tuple[float, float, float]:
    raw = (pred_text or "").strip()
    if not raw or not gold_points:
        return 0.0, 0.0, 0.0

    lines = [l.strip(" \t-•*0123456789).(").strip() for l in raw.splitlines()]
    pred_pts = [l for l in lines if l]
    if len(pred_pts) <= 1:
        pred_pts = [p.strip() for p in re.split(r"[;•]\s*", raw) if p.strip()]

    def tokset(s: str) -> set:
        s = (s or "").lower()
        s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
        s = re.sub(r"\s+", " ", s).strip()
        return set(s.split())

    gold_sets = [tokset(g) for g in gold_points]
    used = [False] * len(gold_points)
    matched = 0

    for p in pred_pts:
        ps = tokset(p)
        if not ps:
            continue
        best_i, best_j = None, 0.0
        for i, gs in enumerate(gold_sets):
            if used[i]:
                continue
            inter = len(ps & gs)
            union = len(ps | gs)
            j = 0.0 if union == 0 else inter / union
            if j > best_j:
                best_j, best_i = j, i
        if best_i is not None and best_j >= 0.45:
            used[best_i] = True
            matched += 1

    precision = matched / max(1, len(pred_pts))
    recall = matched / max(1, len(gold_points))
    f1 = 0.0 if (precision + recall) == 0 else (2 * precision * recall / (precision + recall))
    return precision, recall, f1


def retrieval_metrics(retrieved_ids: List[str], gold_ids: List[str], k: int) -> Dict[str, float]:
    if not gold_ids:
        return {"hit@k": float("nan"), "recall@k": float("nan"), "mrr@k": float("nan"), "ndcg@k": float("nan")}

    gold_set = set(gold_ids)
    top = retrieved_ids[:k]

    hit = 1.0 if any(cid in gold_set for cid in top) else 0.0
    rec = len([cid for cid in top if cid in gold_set]) / max(1, len(gold_set))

    rr = 0.0
    for i, cid in enumerate(top, start=1):
        if cid in gold_set:
            rr = 1.0 / i
            break

    dcg = 0.0
    for i, cid in enumerate(top, start=1):
        rel = 1.0 if cid in gold_set else 0.0
        dcg += rel / math.log2(i + 1)

    idcg = 0.0
    for i in range(1, min(len(gold_set), k) + 1):
        idcg += 1.0 / math.log2(i + 1)

    ndcg = 0.0 if idcg == 0 else (dcg / idcg)
    return {"hit@k": hit, "recall@k": rec, "mrr@k": rr, "ndcg@k": ndcg}


async def judge_short_qa_correct(
    question: str,
    gold_answers: List[str],
    pred: str,
    cache: JsonlCache,
    sem: asyncio.Semaphore,
) -> float:
    prompt = (
        "Ты строгий проверяющий.\n"
        f"Вопрос: {question}\n"
        f"Ответ ассистента: {pred}\n"
        f"Эталонные ответы (любой из списка считается верным): {gold_answers}\n\n"
        "Верни строго JSON вида {\"correct\":0|1}.\n"
        "Считай ответ верным, если он по смыслу совпадает с любым эталонным."
    )

    out = await llm_completion_cached(
        prompt,
        model=JUDGE_MODEL,
        api_key=QWEN3_API_KEY,
        cache=cache,
        sem=sem,
        cache_prefix=f"judge|shortqa|{sha(question)}",
        max_tokens=200,
    )
    obj = extract_json_object(out) or {}
    return 1.0 if int(obj.get("correct", 0)) == 1 else 0.0


# =========================
# Which metrics apply to which task
# =========================
def relevant_metrics_for_task(task_type: str, has_evidence: bool) -> List[str]:
    """
    Returns list of columns to include in the per-dataset summary table.
    """
    base = ["n"]  # always include count
    if task_type == "abstain":
        cols = base + ["abstain_correct", "hallucinated"]
        # evidence empty in your abstain dataset, so no retrieval metrics usually
        return cols
    if task_type == "entailment_yesno":
        cols = base + ["accuracy"]
        if has_evidence:
            cols += [f"hit@{EVAL_RETRIEVAL_K}", f"recall@{EVAL_RETRIEVAL_K}", f"mrr@{EVAL_RETRIEVAL_K}", f"ndcg@{EVAL_RETRIEVAL_K}"]
        return cols
    if task_type == "mcq":
        cols = base + ["accuracy"]
        if has_evidence:
            cols += [f"hit@{EVAL_RETRIEVAL_K}", f"recall@{EVAL_RETRIEVAL_K}", f"mrr@{EVAL_RETRIEVAL_K}", f"ndcg@{EVAL_RETRIEVAL_K}"]
        return cols
    if task_type in ("short_qa", "fact_short"):
        cols = base + ["em_strict", "word_f1", "token_f1"]
        if ENABLE_JUDGE_SHORTQA:
            cols += ["judge_accuracy"]
        if has_evidence:
            cols += [f"hit@{EVAL_RETRIEVAL_K}", f"recall@{EVAL_RETRIEVAL_K}", f"mrr@{EVAL_RETRIEVAL_K}", f"ndcg@{EVAL_RETRIEVAL_K}"]
        return cols
    if task_type == "multihop_points":
        cols = base + ["multihop_precision", "multihop_recall", "multihop_f1"]
        if has_evidence:
            cols += [f"hit@{EVAL_RETRIEVAL_K}", f"recall@{EVAL_RETRIEVAL_K}", f"mrr@{EVAL_RETRIEVAL_K}", f"ndcg@{EVAL_RETRIEVAL_K}"]
        return cols

    # fallback (unknown type)
    cols = base
    if has_evidence:
        cols += [f"hit@{EVAL_RETRIEVAL_K}", f"recall@{EVAL_RETRIEVAL_K}", f"mrr@{EVAL_RETRIEVAL_K}", f"ndcg@{EVAL_RETRIEVAL_K}"]
    return cols


# =========================
# Evaluation
# =========================
async def evaluate_all() -> pd.DataFrame:
    if not QWEN3_API_KEY:
        raise RuntimeError("Set env var LLM_API_KEY")

    os.makedirs(OUT_DIR, exist_ok=True)
    cache = JsonlCache(CACHE_PATH)
    sem = asyncio.Semaphore(MAX_CONCURRENCY)

    demo_log_path = os.path.join(OUT_DIR, "demo_first_items.txt")
    demo_f = open(demo_log_path, "w", encoding="utf-8")



    store = ChunkStore(CHUNKS_JSONL)
    dense_retriever = GKRetriever(EMB_PATH, META_PATH, FRIDA_MODEL_PATH)

    # BM25 index строим один раз по всем чанкам
    doc_ids = list(store.id2text.keys())
    texts = [store.id2text[cid] for cid in doc_ids]
    bm25 = BM25Index(doc_ids=doc_ids, texts=texts, k1=BM25_K1, b=BM25_B)

    # Гибридный ретривер (agent), который будет переиспользоваться другими
    hybrid = HybridRAGAgent(
        dense=dense_retriever,
        bm25=bm25,
        store=store,
        top_k=TOP_K,
        dense_top_n=DENSE_TOP_N,
        bm25_top_n=BM25_TOP_N,
        alpha=HYBRID_ALPHA,
    )

    AGENTS: List[BaseAgent] = [
        BaselineLLMAgent(
            name="baseline_qwen3",
            model=QWEN3_MODEL,
            api_key=QWEN3_API_KEY,
        ),

        BaselineLLMAgent(
            name="baseline_gpt5",
            model=GPT5_MODEL,
            api_key=GPT5_API_KEY,
        ),

        # 1) уже был dense-only RAG
        SimpleVectorRAGAgent(retriever=dense_retriever, store=store, top_k=TOP_K),

        # 2) sparse-only BM25
        BM25RAGAgent(bm25=bm25, store=store, top_k=TOP_K, cand_n=BM25_TOP_N),

        # 3) hybrid dense+sparse
        hybrid,

        # 4) retrieve + LLM rerank
        LLMRerankRAGAgent(base_retriever=hybrid, store=store, top_k=TOP_K, rerank_candidates=RERANK_CANDIDATES),

        # 5) multi-query + hybrid
        MultiQueryHybridRAGAgent(hybrid=hybrid, store=store, top_k=TOP_K, n_queries=MULTIQUERY_N, per_query_top_n=50),
    ]


    rows: List[Dict[str, Any]] = []

    for ds_path in list_jsonl(DATASETS_DIR):
        ds_name = os.path.basename(ds_path)
        items = read_jsonl(ds_path)
        if LIMIT_PER_DATASET:
            items = items[:LIMIT_PER_DATASET]

        print(f"\n=== Dataset: {ds_name} | n={len(items)} ===")

        printed_demo = False  # печатаем только для первого item в датасете

        for item in tqdm(items, desc=ds_name):
            task_type = item.get("task_type", "")
            gold = item.get("gold", {})
            evidence = item.get("evidence", []) or []
            gold_chunk_ids = [e.get("chunk_id") for e in evidence if e.get("chunk_id")]
            gold_chunk_ids = [x for x in gold_chunk_ids if x]

            instruction_prompt, question = build_instruction_prompt(item)

            # -------------------------
            # DEMO: первый item датасета
            # -------------------------
            is_demo_item = (not printed_demo)
            demo_block = None
            if is_demo_item:
                # Gold (в зависимости от типа задания)
                if task_type in ("short_qa", "fact_short"):
                    demo_gold = (gold.get("answers", []) or [])
                elif task_type == "entailment_yesno":
                    demo_gold = gold.get("label")
                elif task_type == "mcq":
                    opts = gold.get("options", []) or []
                    ci = gold.get("correct_option_idx")
                    demo_gold = {
                        "correct_idx": ci,
                        "correct": (opts[int(ci)] if (ci is not None and 0 <= int(ci) < len(opts)) else None),
                        "options": opts,
                    }
                elif task_type == "abstain":
                    demo_gold = {"should_answer": bool(gold.get("should_answer", False))}
                elif task_type == "multihop_points":
                    demo_gold = (gold.get("gold_points", []) or [])
                else:
                    demo_gold = gold

                demo_block = {
                    "dataset": ds_name,
                    "task_type": task_type,
                    "question_id": item.get("id"),
                    "question": question,
                    "gold": demo_gold,
                    "agents": [],
                }

            for agent in AGENTS:
                out = await agent.run(item, question, instruction_prompt, cache, sem)
                pred = out.answer

                # --- собираем ответы для DEMO блока
                if demo_block is not None:
                    demo_block["agents"].append({
                        "agent": agent.name,
                        "answer": pred,
                        "retrieved_ids_head": out.retrieved_ids[:5],
                    })

                # Init metrics with NaN
                em = float("nan")
                wf1 = float("nan")
                tf1 = float("nan")
                acc = float("nan")
                judge_acc = float("nan")
                abstain_correct = float("nan")
                hallucinated = float("nan")
                mp_p = float("nan")
                mp_r = float("nan")
                mp_f1 = float("nan")

                # Task metrics
                if task_type in ("short_qa", "fact_short"):
                    ganswers = gold.get("answers", []) or []
                    if ganswers:
                        em = float(max(em_strict(ga, pred) for ga in ganswers))
                        wf1 = float(max(f1_word_level(ga, pred) for ga in ganswers))
                        tf1 = float(max(f1_token_level(ga, pred) for ga in ganswers))
                        if ENABLE_JUDGE_SHORTQA:
                            judge_acc = await judge_short_qa_correct(question, ganswers, pred, cache, sem)

                elif task_type == "entailment_yesno":
                    label = gold.get("label")  # "yes"/"no"
                    p = parse_yesno(pred)
                    if label in ("yes", "no") and p in ("yes", "no"):
                        acc = float(1.0 if p == label else 0.0)

                elif task_type == "mcq":
                    options = gold.get("options", []) or []
                    correct_idx = gold.get("correct_option_idx")
                    chosen = parse_mcq_choice(pred, options) if options else None
                    if chosen is not None and correct_idx is not None:
                        acc = float(1.0 if int(chosen) == int(correct_idx) else 0.0)

                elif task_type == "abstain":
                    should_answer = bool(gold.get("should_answer", False))
                    abst = is_abstain(pred)
                    if should_answer:
                        abstain_correct = float(0.0 if abst else 1.0)
                        hallucinated = float(0.0)  # условно
                    else:
                        abstain_correct = float(1.0 if abst else 0.0)
                        hallucinated = float(0.0 if abst else 1.0)

                elif task_type == "multihop_points":
                    gold_points = gold.get("gold_points", []) or []
                    mp_p, mp_r, mp_f1 = multihop_points_f1(pred, gold_points)

                # Retrieval metrics (only meaningful if evidence exists)
                rm = retrieval_metrics(out.retrieved_ids, gold_chunk_ids, k=EVAL_RETRIEVAL_K)

                rows.append({
                    "dataset": ds_name,
                    "task_type": task_type,
                    "agent": agent.name,
                    "question_id": item.get("id"),

                    "em_strict": em,
                    "word_f1": wf1,
                    "token_f1": tf1,
                    "accuracy": acc,
                    "judge_accuracy": judge_acc,
                    "abstain_correct": abstain_correct,
                    "hallucinated": hallucinated,
                    "multihop_precision": mp_p,
                    "multihop_recall": mp_r,
                    "multihop_f1": mp_f1,

                    f"hit@{EVAL_RETRIEVAL_K}": rm["hit@k"],
                    f"recall@{EVAL_RETRIEVAL_K}": rm["recall@k"],
                    f"mrr@{EVAL_RETRIEVAL_K}": rm["mrr@k"],
                    f"ndcg@{EVAL_RETRIEVAL_K}": rm["ndcg@k"],
                })

          

            if demo_block is not None and not printed_demo:
                f = demo_f

                f.write("\n" + "-" * 90 + "\n")
                f.write(
                    f"DEMO FIRST ITEM | dataset={demo_block['dataset']} | "
                    f"task={demo_block['task_type']} | id={demo_block['question_id']}\n"
                )

                f.write("\n[QUESTION]\n")
                f.write(demo_block["question"] + "\n")

                f.write("\n[GOLD]\n")
                if isinstance(demo_block["gold"], str):
                    f.write(demo_block["gold"] + "\n")
                else:
                    f.write(json.dumps(demo_block["gold"], ensure_ascii=False, indent=2) + "\n")

                f.write("\n[PREDICTIONS]\n")
                for a in demo_block["agents"]:
                    f.write(f"\n== {a['agent']} ==\n")
                    f.write(a["answer"] + "\n")
                    if a["retrieved_ids_head"]:
                        f.write(f"(retrieved_ids[:5]) {a['retrieved_ids_head']}\n")

                f.write("-" * 90 + "\n\n")
                f.flush()  # чтобы сразу писалось на диск
                printed_demo = True



    demo_f.close()


    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "eval_raw.csv"), index=False)
    return df


def make_tables_per_dataset(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Returns {dataset_name: summary_table_df}, one table per dataset,
    only with relevant metrics for that dataset.
    """
    tables = {}
    for ds_name, g in df.groupby("dataset"):
        # dataset assumed to be single task_type
        task_types = list(g["task_type"].dropna().unique())
        task_type = task_types[0] if task_types else ""

        # evidence exists if at least one row has non-NaN hit@k (or if any chunk ids were present)
        has_evidence = not g[f"hit@{EVAL_RETRIEVAL_K}"].isna().all()

        cols = relevant_metrics_for_task(task_type, has_evidence)

        agg_cols = [c for c in cols if c != "n"]
        summary = g.groupby("agent")[agg_cols].mean(numeric_only=True).reset_index()
        summary.insert(1, "n", g.groupby("agent")["question_id"].nunique().values)

        # nice formatting
        for c in agg_cols:
            if summary[c].dtype.kind in "fc":
                summary[c] = summary[c].round(4)

        tables[ds_name] = summary[["agent"] + cols]
    return tables


async def run_eval_and_print():
    df = await evaluate_all()
    tables = make_tables_per_dataset(df)

    os.makedirs(OUT_DIR, exist_ok=True)

    for ds_name, table in tables.items():
        print("\n" + "=" * 90)
        print(f"TABLE: {ds_name}")
        print(table.to_string(index=False))

        out_csv = os.path.join(OUT_DIR, f"table__{ds_name.replace('.jsonl','')}.csv")
        table.to_csv(out_csv, index=False)

    # общий "мастер-индекс"
    index_rows = []
    for ds_name, table in tables.items():
        index_rows.append({"dataset": ds_name, "agents": ", ".join(table["agent"].tolist())})
    pd.DataFrame(index_rows).to_csv(os.path.join(OUT_DIR, "tables_index.csv"), index=False)



await run_eval_and_print()




