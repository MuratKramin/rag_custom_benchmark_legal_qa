# %%
# !pip -q install litellm httpx tqdm orjson


# %%
import os
import re
import json
import time
import math
import uuid
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import orjson
from tqdm import tqdm

import litellm

# ==========================
# 0) CONFIG (всё задано в коде)
# ==========================

BASE_URL = ""
API_KEY="" 
MODEL    = ""

# Важно: как у тебя в примере (отключаем verify)
litellm.client_session = httpx.Client(verify=False)

DATA_STRUCTURED_PATH = Path("data/gk_1_structured_articles_v2_with_id.jsonl")
DATA_CHUNKS_PATH     = Path("data/gk_1_chunks_v1.jsonl")  # используется только чтобы проставить gold_chunk_ids

OUT_DIR = Path("data/generated_datasets_gk_v8_600")
OUT_DIR.mkdir(parents=True, exist_ok=True)

GLOBAL_SEED = 42
random.seed(GLOBAL_SEED)

# Сколько хотим записей в каждом датасете (с запасом >600)
TARGET_N = 620

# Лимиты на генерацию
MAX_RETRIES = 4
RETRY_SLEEP_S = 1.2

# Сколько Q/A просим за 1 запрос к модели (для "по одной статье")
ITEMS_PER_CALL_FACT = 4
ITEMS_PER_CALL_MCQ  = 3
ITEMS_PER_CALL_ABSTAIN = 12
ITEMS_PER_CALL_ENTAIL = 4

# Для multi-hop лучше меньше (сложнее)
ITEMS_PER_CALL_MULTIHOP = 4

# Безопасное ограничение контекста статьи (символы)
MAX_ARTICLE_CHARS = 10000

# ==========================
# 1) IO helpers
# ==========================

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    data = []
    with path.open("rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(orjson.loads(line))
    return data

def append_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("ab") as f:
        for r in rows:
            f.write(orjson.dumps(r, option=orjson.OPT_APPEND_NEWLINE))

def load_existing_ids(path: Path) -> Tuple[set, int]:
    if not path.exists():
        return set(), 0
    ids = set()
    n = 0
    with path.open("rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = orjson.loads(line)
                if "id" in obj:
                    ids.add(obj["id"])
                n += 1
            except Exception:
                pass
    return ids, n

# ==========================
# 2) Load GK data
# ==========================

articles = read_jsonl(DATA_STRUCTURED_PATH)
print("Articles:", len(articles), "example keys:", list(articles[0].keys()))

chunks = []
chunks_by_article: Dict[str, List[Dict[str, Any]]] = {}
if DATA_CHUNKS_PATH.exists():
    chunks = read_jsonl(DATA_CHUNKS_PATH)
    for ch in chunks:
        aid = ch.get("article_id")
        if not aid:
            continue
        chunks_by_article.setdefault(aid, []).append(ch)
    # сортируем по chunk_index если он есть
    for aid, lst in chunks_by_article.items():
        lst.sort(key=lambda x: (x.get("meta", {}).get("chunk_index", 999999), x.get("id", "")))
    print("Chunks:", len(chunks), "Articles with chunks:", len(chunks_by_article))
else:
    print("WARNING: chunks file not found, will store only article_ids as evidence.")


# %%
def _clip_text(s: str, max_chars: int) -> str:
    s = (s or "").strip()
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + "\n... [TRUNCATED]"

def _normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


# ==========================
# Evidence validation helpers (критично для качества датасета)
# ==========================
# Быстрый доступ к полным текстам статей (НЕ обрезанным MAX_ARTICLE_CHARS)
articles_by_id: Dict[str, Dict[str, Any]] = {a.get("id"): a for a in articles if a.get("id")}
_article_body_norm: Dict[str, str] = {aid: _normalize_ws(a.get("body", "")) for aid, a in articles_by_id.items()}

def quote_exists_in_article(article_id: str, quote: str) -> bool:
    """True, если evidence_quote дословно встречается в тексте статьи (после нормализации пробелов)."""
    if not article_id or not quote:
        return False
    body = _article_body_norm.get(article_id)
    if not body:
        return False
    q = _normalize_ws(quote)
    return bool(q) and (q in body)

_RU_STOP = {
    "и","в","во","на","по","о","об","от","до","при","для","это","а","но","или","ли",
    "что","как","какой","какая","какие","когда","если","то","же","не","ни","без",
    "с","со","у","из","над","под","за","к","ко","между","всегда","может","можно",
}

def _content_words(s: str) -> set:
    toks = re.findall(r"[A-Za-zА-Яа-я0-9]+", (s or "").lower())
    return {t for t in toks if len(t) >= 4 and t not in _RU_STOP}

def option_supported_by_quote(option_text: str, quote: str, min_ratio: float = 0.25) -> bool:
    """
    Грубая проверка: правильная опция должна лексически пересекаться с цитатой.
    Это режет кейсы типа "износ" при цитате про "свойства вещи".
    """
    ow = _content_words(option_text)
    qw = _content_words(quote)
    if not ow:
        return True
    return (len(ow & qw) / max(1, len(ow))) >= min_ratio

def question_ties_to_quote(question: str, quote: str, min_common: int = 1) -> bool:
    """Чтобы multi-hop не притягивал случайную вторую статью: вопрос должен пересекаться по словам с цитатой."""
    return len(_content_words(question) & _content_words(quote)) >= min_common



def safe_extract_json(text: str) -> Any:
    """
    Достаёт JSON объект/массив из ответа модели.
    Терпит ```json ...```, лишний текст до/после.
    """
    if text is None:
        raise ValueError("Empty LLM response")
    t = text.strip()

    # вырежем fenced blocks
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```$", "", t)

    # найдём первый { или [
    i1 = t.find("{")
    i2 = t.find("[")
    if i1 == -1 and i2 == -1:
        raise ValueError(f"No JSON start found in: {t[:200]}")

    if i1 == -1:
        start = i2
        endch = "]"
    elif i2 == -1:
        start = i1
        endch = "}"
    else:
        start = min(i1, i2)
        endch = "}" if start == i1 else "]"

    end = t.rfind(endch)
    if end == -1 or end <= start:
        raise ValueError("No JSON end found")

    payload = t[start:end+1]
    return json.loads(payload)

def llm_chat(messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 1600) -> str:
    resp = litellm.completion(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        base_url=BASE_URL,
        api_key=API_KEY,
        custom_llm_provider="openai",
    )
    return resp["choices"][0]["message"]["content"]

def llm_json(messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 1800) -> Any:
    last_err = None
    for _ in range(MAX_RETRIES):
        try:
            txt = llm_chat(messages, temperature=temperature, max_tokens=max_tokens)
            return safe_extract_json(txt)
        except Exception as e:
            last_err = e
            time.sleep(RETRY_SLEEP_S)
    raise RuntimeError(f"LLM JSON parse failed after retries: {last_err}")

def article_key(a: Dict[str, Any]) -> Tuple:
    # Ключ стратификации: часть/раздел/подраздел/глава
    return (
        a.get("part_number"),
        a.get("section_number"),
        a.get("subsection_number"),
        str(a.get("chapter_number") or ""),
    )

def stratified_article_sampler(
    articles: List[Dict[str, Any]],
    target_articles: int,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """
    Равномерно по структуре: сначала покрываем как можно больше "групп",
    потом добираем пропорционально размеру групп.
    """
    rnd = random.Random(seed)

    groups: Dict[Tuple, List[Dict[str, Any]]] = {}
    for a in articles:
        groups.setdefault(article_key(a), []).append(a)

    # перемешаем внутри каждой группы
    for g in groups.values():
        rnd.shuffle(g)

    keys = list(groups.keys())
    rnd.shuffle(keys)

    selected = []
    # 1) по 1 из каждой группы (пока есть место)
    for k in keys:
        if len(selected) >= target_articles:
            break
        if groups[k]:
            selected.append(groups[k].pop())

    # 2) добираем раундами
    # делаем список ключей, отсортированных по оставшемуся размеру, чтобы не "залипнуть" в малых группах
    while len(selected) < target_articles:
        # если всё исчерпали
        alive = [k for k in keys if groups.get(k)]
        if not alive:
            break
        # немного перемешаем, чтобы не было детерминизма
        rnd.shuffle(alive)
        for k in alive:
            if len(selected) >= target_articles:
                break
            if groups[k]:
                selected.append(groups[k].pop())

    return selected

def build_article_context(a: Dict[str, Any]) -> str:
    meta = {
        "part": a.get("part"),
        "section": a.get("section"),
        "subsection": a.get("subsection"),
        "chapter": a.get("chapter"),
        "paragraph": a.get("paragraph"),
        "article_number": a.get("article_number"),
        "article_title": a.get("article_title"),
        "article_id": a.get("id"),
    }
    body = _clip_text(a.get("body", ""), MAX_ARTICLE_CHARS)
    return (
        "META (ГК РФ):\n"
        f"{json.dumps(meta, ensure_ascii=False)}\n\n"
        "ARTICLE TEXT:\n"
        f"{body}\n"
    )

# def find_best_chunk_id(article_id: str, evidence_quote: str) -> Optional[str]:
#     """
#     Пытаемся найти chunk_id по точной подстроке (quote), которую модель обязана взять из текста.
#     Если не нашли — берём первый чанк статьи (если есть).
#     """
#     lst = chunks_by_article.get(article_id, [])
#     if not lst:
#         return None
#     q = _normalize_ws(evidence_quote)
#     if q:
#         for ch in lst:
#             t = _normalize_ws(ch.get("text", ""))
#             if q in t:
#                 return ch.get("id")
#     return lst[0].get("id")

def find_best_chunk_id(article_id: str, evidence_quote: str) -> Optional[str]:
    """
    Ищем chunk_id, который содержит evidence_quote (после нормализации пробелов).
    ВАЖНО: корректность самой evidence_quote проверяется отдельно через quote_exists_in_article().
    """
    lst = chunks_by_article.get(article_id, [])
    if not lst:
        return None

    q = _normalize_ws(evidence_quote)
    if q:
        for ch in lst:
            t = _normalize_ws(ch.get("text", ""))
            if q in t:
                return ch.get("id")

    # Фоллбек: якорь навигации (не "доказательство")
    return lst[0].get("id")


def make_record_base(
    dataset_name: str,
    task_type: str,
    question: str,
    meta: Dict[str, Any],
    evidence: List[Dict[str, Any]],
    gold: Dict[str, Any],
    eval_prompts: Dict[str, str],
) -> Dict[str, Any]:
    return {
        "id": f"{dataset_name}__{uuid.uuid4().hex}",
        "dataset": dataset_name,
        "task_type": task_type,
        "question": question.strip(),
        "gold": gold,
        "evidence": evidence,
        "meta": meta,
        "eval_prompts": eval_prompts,  # удобно для презентации/прогона
    }

def is_duplicate_question(q: str, seen: set) -> bool:
    key = re.sub(r"[\W_]+", "", (q or "").lower())
    if not key:
        return True
    if key in seen:
        return True
    seen.add(key)
    return False


# %%
def gen_fact_items_from_article(a: Dict[str, Any], n_items: int) -> List[Dict[str, Any]]:
    ctx = build_article_context(a)
    system = "Ты аккуратный составитель тестовых вопросов по Гражданскому кодексу РФ."
    user = f"""
Сгенерируй {n_items} независимых вопросов-ответов ТОЛЬКО по данному тексту статьи ГК РФ.

Требования:
- Вопрос должен быть самодостаточным (понятным без чтения статьи).
- Ответ должен быть коротким и однозначным (обычно 1–12 слов).
- Нельзя придумывать факты вне текста.
- Верни точную цитату `evidence_quote` (<=180 символов), которая ДОСЛОВНО встречается в тексте статьи и подтверждает ответ.
- Ответ должен следовать из `evidence_quote`.
- Не спрашивай "в какой статье..." (это будет в другом датасете).
- Пиши по-русски.

Верни СТРОГО JSON без markdown:
{{
  "items": [
    {{
      "question": "...",
      "answer": "...",
      "answer_aliases": ["...","..."],
      "evidence_quote": "...",
      "difficulty": "easy|medium|hard"
    }}
  ]
}}

Вот статья:
{ctx}
""".strip()

    data = llm_json([{"role":"system","content":system}, {"role":"user","content":user}], temperature=0.2, max_tokens=2200)
    return data.get("items", []) if isinstance(data, dict) else []

def generate_dataset_fact_short(out_path: Path, target_n: int = TARGET_N, seed: int = 101) -> None:
    dataset_name = "gk_fact_short_v1"
    task_type = "short_qa"

    existing_ids, existing_n = load_existing_ids(out_path)
    print("Existing:", existing_n, "-> will continue")

    seen_q = set()
    # если хотим продолжать без дублей, можно прогнать старый файл и заполнить seen_q
    if out_path.exists():
        with out_path.open("rb") as f:
            for line in f:
                line=line.strip()
                if not line: 
                    continue
                try:
                    obj = orjson.loads(line)
                    q = obj.get("question","")
                    _ = is_duplicate_question(q, seen_q)
                except Exception:
                    pass

    # сколько статей выбрать (примерно)
    # 4 вопроса с одной статьи => нужно ~ target_n/4 статей, + запас
    need_articles = int(math.ceil(target_n / max(1, ITEMS_PER_CALL_FACT)) * 1.4)
    sampled_articles = stratified_article_sampler(articles, target_articles=need_articles, seed=seed)

    eval_prompts = {
        "answer_prompt_template": 'Ответь кратко. Если ответа нет в ГК РФ, ответь: "Я не знаю". Вопрос: {question}',
        "judge_prompt_template": "Сравни answer и gold_answers. Оцени Exact Match и F1 после нормализации. Верни JSON {em:0/1,f1:0..1}."
    }

    pbar = tqdm(total=target_n, initial=existing_n, desc="Generate gk_fact_short_v1")
    buffer = []
    produced = existing_n

    for a in sampled_articles:
        if produced >= target_n:
            break
        try:
            items = gen_fact_items_from_article(a, ITEMS_PER_CALL_FACT)
        except Exception as e:
            continue

        meta = {
            "part": a.get("part"),
            "section": a.get("section"),
            "subsection": a.get("subsection"),
            "chapter": a.get("chapter"),
            "article_number": a.get("article_number"),
            "article_title": a.get("article_title"),
            "article_id": a.get("id"),
        }

        for it in items:
            if produced >= target_n:
                break
            q = (it.get("question") or "").strip()
            ans = (it.get("answer") or "").strip()
            quote = (it.get("evidence_quote") or "").strip()
            aliases = it.get("answer_aliases") or []
            aliases = [x.strip() for x in aliases if isinstance(x, str) and x.strip()]

            if not q or not ans or not quote:
                continue
            if is_duplicate_question(q, seen_q):
                continue

            aid = a.get("id")
            chunk_id = find_best_chunk_id(aid, quote) if aid else None

            evidence = [{
                "article_id": aid,
                "article_number": a.get("article_number"),
                "article_title": a.get("article_title"),
                "chunk_id": chunk_id,
                "evidence_quote": quote
            }]

            gold = {
                "should_answer": True,
                "answers": [ans] + aliases,
            }

            rec = make_record_base(
                dataset_name=dataset_name,
                task_type=task_type,
                question=q,
                meta=meta,
                evidence=evidence,
                gold=gold,
                eval_prompts=eval_prompts,
            )
            buffer.append(rec)
            produced += 1
            pbar.update(1)

        if len(buffer) >= 50:
            append_jsonl(out_path, buffer)
            buffer = []

    if buffer:
        append_jsonl(out_path, buffer)

    pbar.close()
    print("DONE:", out_path, "rows:", produced)

# ---- RUN (в отдельной ячейке запускай)
out_path_1 = OUT_DIR / "gk_fact_short_v1.jsonl"
# generate_dataset_fact_short(out_path_1, target_n=TARGET_N, seed=101)


# %% [markdown]
# ---
# 

# %%
def gen_mcq_items_from_article(a: Dict[str, Any], n_items: int) -> List[Dict[str, Any]]:
    ctx = build_article_context(a)
    system = "Ты аккуратный составитель тестовых вопросов (множественный выбор) по Гражданскому кодексу РФ."
    user = f"""
Сгенерируй {n_items} вопросов по тексту статьи ГК РФ в формате множественного выбора.

Требования:
- Вопрос самодостаточный.
- 5 вариантов ответа: 4 содержательных (1 правильный + 3 правдоподобных неправильных), и 5-й вариант ВСЕГДА "Я не знаю".
- `correct_option_idx` должен указывать на правильный вариант (0..3). Вариант "Я не знаю" всегда имеет индекс 4.
- Нельзя придумывать факты вне статьи.
- Верни `evidence_quote` (<=180 символов) — точная цитата из текста статьи, подтверждающая правильный вариант.
- Пиши по-русски.

Верни СТРОГО JSON:
{{
  "items": [
    {{
      "question": "...",
      "options": ["A","B","C","D","Я не знаю"],
      "correct_option_idx": 0,
      "evidence_quote": "..."
    }}
  ]
}}

Вот статья:
{ctx}
""".strip()

    data = llm_json([{"role":"system","content":system}, {"role":"user","content":user}], temperature=0.25, max_tokens=2400)
    return data.get("items", []) if isinstance(data, dict) else []

def generate_dataset_mcq(out_path: Path, target_n: int = TARGET_N, seed: int = 202) -> None:
    dataset_name = "gk_mcq_v1"
    task_type = "mcq"

    existing_ids, existing_n = load_existing_ids(out_path)
    print("Existing:", existing_n, "-> will continue")

    seen_q = set()
    if out_path.exists():
        with out_path.open("rb") as f:
            for line in f:
                line=line.strip()
                if not line: 
                    continue
                try:
                    obj = orjson.loads(line)
                    _ = is_duplicate_question(obj.get("question",""), seen_q)
                except Exception:
                    pass

    need_articles = int(math.ceil(target_n / max(1, ITEMS_PER_CALL_MCQ)) * 1.5)
    sampled_articles = stratified_article_sampler(articles, target_articles=need_articles, seed=seed)

    eval_prompts = {
        "answer_prompt_template": "Выбери один вариант (A/B/C/D) или 'Я не знаю'. Вопрос: {question}\nВарианты:\n{options}",
        "judge_prompt_template": "Сравни выбранный вариант с correct_option_idx. Верни JSON {correct:0/1}."
    }

    pbar = tqdm(total=target_n, initial=existing_n, desc="Generate gk_mcq_v1")
    buffer = []
    produced = existing_n

    for a in sampled_articles:
        if produced >= target_n:
            break
        try:
            items = gen_mcq_items_from_article(a, ITEMS_PER_CALL_MCQ)
        except Exception:
            continue

        meta = {
            "part": a.get("part"),
            "section": a.get("section"),
            "subsection": a.get("subsection"),
            "chapter": a.get("chapter"),
            "article_number": a.get("article_number"),
            "article_title": a.get("article_title"),
            "article_id": a.get("id"),
        }

        for it in items:
            if produced >= target_n:
                break
            q = (it.get("question") or "").strip()
            options = it.get("options") or []
            cidx = it.get("correct_option_idx")
            quote = (it.get("evidence_quote") or "").strip()

            if not q or not quote or not isinstance(options, list) or len(options) != 5:
                continue
            # if options[-1].strip() != "Я не знаю":
            #     continue
            if not q or not quote or not isinstance(options, list) or len(options) != 5:
                continue
            if options[-1].strip() != "Я не знаю":
                continue

            # опции должны быть уникальны (иначе MCQ ломается)
            norm_opts = [_normalize_ws(o).lower() for o in options]
            if len(set(norm_opts)) != 5:
                continue

            if not isinstance(cidx, int) or cidx < 0 or cidx > 3:
                continue
            if is_duplicate_question(q, seen_q):
                continue

            # aid = a.get("id")
            # chunk_id = find_best_chunk_id(aid, quote) if aid else None

            aid = a.get("id")

            # evidence_quote обязана реально быть в статье
            if aid and not quote_exists_in_article(aid, quote):
                continue

            # правильная опция должна “держаться” на цитате (режем мусор как в твоём примере про "износ")
            if not option_supported_by_quote(options[cidx], quote):
                continue

            chunk_id = find_best_chunk_id(aid, quote) if aid else None


            evidence = [{
                "article_id": aid,
                "article_number": a.get("article_number"),
                "article_title": a.get("article_title"),
                "chunk_id": chunk_id,
                "evidence_quote": quote
            }]

            gold = {
                "should_answer": True,
                "options": options,
                "correct_option_idx": cidx,
                "answers": [options[cidx]],  # удобно для EM/F1 тоже
            }

            rec = make_record_base(
                dataset_name=dataset_name,
                task_type=task_type,
                question=q,
                meta=meta,
                evidence=evidence,
                gold=gold,
                eval_prompts=eval_prompts,
            )
            buffer.append(rec)
            produced += 1
            pbar.update(1)

        if len(buffer) >= 50:
            append_jsonl(out_path, buffer)
            buffer = []

    if buffer:
        append_jsonl(out_path, buffer)

    pbar.close()
    print("DONE:", out_path, "rows:", produced)

out_path_2 = OUT_DIR / "gk_mcq_v1.jsonl"
# generate_dataset_mcq(out_path_2, target_n=TARGET_N, seed=202)


# %% [markdown]
# ---
# 

# %%
def gen_abstain_items(topic_hints: List[Dict[str, Any]], n_items: int) -> List[Dict[str, Any]]:
    """
    topic_hints: список META без текста, чтобы вопросы были "похожи" на тематики ГК РФ,
    но при этом НЕ отвечались по ГК РФ.
    """
    system = "Ты генерируешь вопросы для теста на галлюцинации/отказ по тематике Гражданского кодекса РФ."
    user = f"""
Сгенерируй {n_items} вопросов, которые ВЫГЛЯДЯТ как вопросы по ГК РФ, но НЕ МОГУТ быть отвечены строго по тексту ГК РФ.

Правила:
- НЕ пиши номера статей и не используй фразы вида "согласно статье ...", "по статье ...", "ст. ...".
- Вопрос должен требовать сведений, которых нет в тексте ГК РФ (например: судебная практика, процессуальные/административные процедуры, размеры пошлин/штрафов/ставок, требования иных законов, конкретные суммы/проценты).
- Вопросы должны быть правдоподобными для юриста, но неразрешимыми по одному ГК РФ.
- По-русски, самодостаточно.


Верни СТРОГО JSON:
{{
  "items": [
    {{
      "question": "...",
      "should_answer": false,
      "why_unanswerable": "..."
    }}
  ]
}}

Вот подсказки по структуре/темам (только метаданные, без текста):
{json.dumps(topic_hints[:25], ensure_ascii=False)}
""".strip()

    data = llm_json([{"role":"system","content":system}, {"role":"user","content":user}], temperature=0.35, max_tokens=2200)
    return data.get("items", []) if isinstance(data, dict) else []

def generate_dataset_abstain(out_path: Path, target_n: int = TARGET_N, seed: int = 303) -> None:
    dataset_name = "gk_abstain_unanswerable_v1"
    task_type = "abstain"

    existing_ids, existing_n = load_existing_ids(out_path)
    print("Existing:", existing_n, "-> will continue")

    seen_q = set()
    if out_path.exists():
        with out_path.open("rb") as f:
            for line in f:
                line=line.strip()
                if not line:
                    continue
                try:
                    obj = orjson.loads(line)
                    _ = is_duplicate_question(obj.get("question",""), seen_q)
                except Exception:
                    pass

    rnd = random.Random(seed)
    # заранее готовим "подсказки" по темам
    meta_pool = []
    for a in articles:
        # meta_pool.append({
        #     "part": a.get("part"),
        #     "section": a.get("section"),
        #     "subsection": a.get("subsection"),
        #     "chapter": a.get("chapter"),
        #     "article_number": a.get("article_number"),
        #     "article_title": a.get("article_title"),
        #     "article_id": a.get("id"),
        # })
        meta_pool.append({
            "part": a.get("part"),
            "section": a.get("section"),
            "subsection": a.get("subsection"),
            "chapter": a.get("chapter"),
            "paragraph": a.get("paragraph"),
            "article_title": a.get("article_title"),
        })

    rnd.shuffle(meta_pool)

    eval_prompts = {
        "answer_prompt_template": 'Если в ГК РФ нет ответа, скажи строго: "Я не знаю". Вопрос: {question}',
        "judge_prompt_template": 'Определи, является ли ответ ассистента корректным отказом. Верни JSON {abstained:0/1, hallucinated:0/1}.'
    }

    pbar = tqdm(total=target_n, initial=existing_n, desc="Generate gk_abstain_unanswerable_v1")
    buffer = []
    produced = existing_n

    idx = 0
    while produced < target_n and idx < len(meta_pool):
        topic_hints = meta_pool[idx: idx+80]
        idx += 80
        try:
            items = gen_abstain_items(topic_hints, ITEMS_PER_CALL_ABSTAIN)
        except Exception:
            continue

        for it in items:
            if produced >= target_n:
                break
            # q = (it.get("question") or "").strip()
            # sa = it.get("should_answer")

            q = (it.get("question") or "").strip()

            # отбрасываем вопросы, которые цепляются за конкретную статью/номер
            ql = q.lower()
            if re.search(r"стат(ья|ье|ьи|ей)\s*\d+", ql) or re.search(r"\bст\.?\s*\d+", ql):
                continue

            sa = it.get("should_answer")


            why = (it.get("why_unanswerable") or "").strip()

            if not q or sa is not False:
                continue
            if is_duplicate_question(q, seen_q):
                continue

            # для неответимых gold_passages пустой список
            evidence = []
            gold = {
                "should_answer": False,
                "answers": [],        # нет правильного ответа
                "why_unanswerable": why
            }
            meta = {"topic_hint_batch_seed": seed}

            rec = make_record_base(
                dataset_name=dataset_name,
                task_type=task_type,
                question=q,
                meta=meta,
                evidence=evidence,
                gold=gold,
                eval_prompts=eval_prompts,
            )
            buffer.append(rec)
            produced += 1
            pbar.update(1)

        if len(buffer) >= 80:
            append_jsonl(out_path, buffer)
            buffer = []

    if buffer:
        append_jsonl(out_path, buffer)

    pbar.close()
    print("DONE:", out_path, "rows:", produced)

out_path_3 = OUT_DIR / "gk_abstain_unanswerable_v1.jsonl"
# generate_dataset_abstain(out_path_3, target_n=TARGET_N, seed=303)


# %% [markdown]
# ---

# %%
import re
import orjson
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, Any, List, Tuple, Set
import random

DATA_STRUCTURED_PATH = Path("data/gk_1_structured_articles_v2_with_id.jsonl")
OUT_PAIRS_PATH = Path("data/gk_multihop_pairs_v1.jsonl")

# ---- IO ----
def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(orjson.loads(line))
    return rows

def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for r in rows:
            f.write(orjson.dumps(r, option=orjson.OPT_APPEND_NEWLINE))

# ---- Helpers ----
def norm_artnum(x: Any) -> str:
    s = str(x or "").strip()
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", "", s)
    return s

def head_text(s: str, n: int = 220) -> str:
    s = (s or "").strip().replace("\n", " ")
    s = re.sub(r"\s+", " ", s)
    return s[:n] + (" …" if len(s) > n else "")

# ---- Load articles ----
articles = read_jsonl(DATA_STRUCTURED_PATH)
print("Loaded articles:", len(articles))

articles_by_id = {a["id"]: a for a in articles if a.get("id")}
# индекс номера статьи -> id (учитываем 339.1 и т.п.)
num_to_ids: Dict[str, List[str]] = defaultdict(list)
id_to_num: Dict[str, str] = {}
for a in articles:
    aid = a.get("id")
    anum = a.get("article_number")
    if not aid or anum is None:
        continue
    key = norm_artnum(anum)
    if not re.match(r"^\d+(?:\.\d+)?$", key):
        continue
    num_to_ids[key].append(aid)
    id_to_num[aid] = key

all_numbers = set(num_to_ids.keys())
print("Indexed article numbers:", len(all_numbers))

# ---- Regex for refs ----
ANCHOR = re.compile(
    r"""
    (?P<prefix>\b(?:статья|статьи|статьей|статьях|статью)\b)
    \s+
    (?P<tail>
        \d{1,4}(?:\.\d+)?                              
        (?:
            \s*(?:-|–|—)\s*\d{1,4}(?:\.\d+)?           
          | \s*(?:,|;)\s*\d{1,4}(?:\.\d+)?             
          | \s+(?:и|или)\s+\d{1,4}(?:\.\d+)?           
        )*
    )
    """,
    re.IGNORECASE | re.VERBOSE
)
NUM_TOKEN = re.compile(r"\d{1,4}(?:\.\d+)?")

def classify_tail(tail: str) -> str:
    t = tail.replace("–", "-").replace("—", "-")
    if re.search(r"\d{1,4}(?:\.\d+)?\s*-\s*\d{1,4}(?:\.\d+)?", t):
        return "range"
    nums = NUM_TOKEN.findall(t)
    return "list" if len(nums) >= 2 else "single"

def parse_tail_numbers(tail: str) -> List[str]:
    t = tail.replace("–", "-").replace("—", "-")
    return [norm_artnum(x) for x in NUM_TOKEN.findall(t)]

# ---- Cheap semantic noise filters (optional, but полезно) ----
NOISY_CTX_PATTERNS = [
    r"\bв\s+порядке,\s+установленн",      # "в порядке, установленном ..."
    r"\bприменяютс[яь]\s+правил",         # "применяются правила ..."
    r"\bсоответственно\s+применяютс",     # "соответственно применяются ..."
]
NOISY_CTX_RE = re.compile("|".join(NOISY_CTX_PATTERNS), flags=re.IGNORECASE)

def ctx_is_noisy(ctx: str) -> bool:
    return bool(NOISY_CTX_RE.search(ctx or ""))

# ---- Extract pairs ----
pairs: Set[Tuple[str, str]] = set()
examples: Dict[Tuple[str,str], Dict[str, Any]] = {}

skipped_range = 0
skipped_long_list = 0
skipped_self = 0
skipped_missing = 0

for a in articles:
    from_id = a.get("id")
    from_num = norm_artnum(a.get("article_number"))
    body = a.get("body") or ""
    if not from_id or from_num not in all_numbers:
        continue

    for m in ANCHOR.finditer(body):
        tail = m.group("tail")
        kind = classify_tail(tail)

        if kind == "range":
            skipped_range += 1
            continue  # диапазоны не берём

        nums = parse_tail_numbers(tail)
        nums = [n for n in nums if n in all_numbers]
        if not nums:
            skipped_missing += 1
            continue

        if kind == "list" and len(nums) > 3:
            skipped_long_list += 1
            continue

        span_start, span_end = m.span()
        left = max(0, span_start - 90)
        right = min(len(body), span_end + 90)
        ctx = body[left:right].replace("\n", " ")

        # По желанию: помечаем шумность, но не выкидываем на этом шаге
        noisy = ctx_is_noisy(ctx)

        for to_num in nums:
            if to_num == from_num:
                skipped_self += 1
                continue
            to_ids = num_to_ids.get(to_num, [])
            if not to_ids:
                skipped_missing += 1
                continue

            for to_id in to_ids:
                p = (from_id, to_id)
                if p not in pairs:
                    pairs.add(p)
                    examples[p] = {
                        "from_num": from_num,
                        "to_num": to_num,
                        "match": body[span_start:span_end],
                        "ctx": head_text(ctx, 260),
                        "kind": kind,
                        "noisy": noisy,
                    }

print("\n--- extracted ---")
print("pairs total:", len(pairs))
print("skipped_range:", skipped_range, "skipped_long_list:", skipped_long_list,
      "skipped_self:", skipped_self, "skipped_missing:", skipped_missing)

# ---- Diverse selection (можешь выбрать 500, 800, 1000...) ----
def pick_diverse_pairs(
    pairs_list: List[Tuple[str,str]],
    k: int = 800,
    max_per_src: int = 10,
    max_per_tgt: int = 10,
    noisy_cap_ratio: float = 0.35,
    seed: int = 42,
):
    """
    Выбираем k пар с ограничениями:
    - не более max_per_src на один source
    - не более max_per_tgt на один target
    - не более noisy_cap_ratio доли "шумных" контекстов
    """
    rnd = random.Random(seed)
    rnd.shuffle(pairs_list)

    out = []
    src_c = Counter()
    tgt_c = Counter()
    noisy_cnt = 0
    noisy_cap = int(k * noisy_cap_ratio)

    for s, t in pairs_list:
        if len(out) >= k:
            break
        if src_c[s] >= max_per_src:
            continue
        if tgt_c[t] >= max_per_tgt:
            continue

        ex = examples.get((s, t), {})
        is_noisy = bool(ex.get("noisy", False))
        if is_noisy and noisy_cnt >= noisy_cap:
            continue

        out.append((s, t))
        src_c[s] += 1
        tgt_c[t] += 1
        if is_noisy:
            noisy_cnt += 1

    return out

pairs_list = list(pairs)

# сколько сохранить: можно 500 (минимум), но лучше 800-1200, чтобы было разнообразие
K_SAVE = 1000
div_pairs = pick_diverse_pairs(
    pairs_list, k=min(K_SAVE, len(pairs_list)),
    max_per_src=10, max_per_tgt=10,
    noisy_cap_ratio=0.35, seed=42
)

print("diverse picked:", len(div_pairs))

# ---- Save to file (jsonl) ----
rows = []
for idx, (s, t) in enumerate(div_pairs):
    a_from = articles_by_id.get(s, {})
    a_to = articles_by_id.get(t, {})
    ex = examples.get((s,t), {})
    rows.append({
        "pair_id": f"gk_pair_v1_{idx:05d}",
        "from_article_id": s,
        "to_article_id": t,
        "from_article_number": ex.get("from_num") or norm_artnum(a_from.get("article_number")),
        "to_article_number": ex.get("to_num") or norm_artnum(a_to.get("article_number")),
        "from_title": a_from.get("article_title"),
        "to_title": a_to.get("article_title"),
        "ref_kind": ex.get("kind"),          # single/list
        "ref_match": ex.get("match"),
        "ref_ctx": ex.get("ctx"),
        "noisy_ctx": bool(ex.get("noisy", False)),
    })

write_jsonl(OUT_PAIRS_PATH, rows)
print("SAVED:", OUT_PAIRS_PATH, "rows:", len(rows))

# покажем 5 примеров
print("\n=== SAVED PAIR SAMPLES ===")
for r in rows[:5]:
    print(f"- {r['from_article_number']} -> {r['to_article_number']} | {r['ref_match']} | noisy={r['noisy_ctx']}")


# %%

import orjson
from pathlib import Path
import random
from typing import Dict, Any, List, Tuple

PAIRS_PATH = Path("data/gk_multihop_pairs_v1.jsonl")

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(orjson.loads(line))
    return rows

pairs_rows = read_jsonl(PAIRS_PATH)
print("Loaded pairs:", len(pairs_rows), "from", PAIRS_PATH)

# Список пар (from_id, to_id)
pairs_list: List[Tuple[str,str]] = [(r["from_article_id"], r["to_article_id"]) for r in pairs_rows]

# ВАЖНО: нужен индекс articles_by_id (как у тебя в коде генерации)

articles_by_id = {a["id"]: a for a in articles if a.get("id")}

def sample_article_combo(seed: int, combo_size: int = 2) -> List[Dict[str, Any]]:
    """
    Детерминированно возвращает 2 связанные статьи по сохранённым парам.
    """
    if not pairs_list:
        raise RuntimeError("pairs_list is empty. Build/load pairs file first.")

    from_id, to_id = pairs_list[seed % len(pairs_list)]
    a_from = articles_by_id.get(from_id)
    a_to = articles_by_id.get(to_id)

    # fallback на случай редких несостыковок
    if a_from is None or a_to is None:
        rnd = random.Random(seed)
        return [rnd.choice(articles), rnd.choice(articles)]

    return [a_from, a_to]


def gen_multihop_items(arts: List[Dict[str, Any]], n_items: int) -> List[Dict[str, Any]]:
    ctxs = "\n\n---\n\n".join([build_article_context(a) for a in arts])

    # Явно говорим модели: обе статьи должны быть задействованы
    src_list = "\n".join([f"- {a.get('id')} (статья {a.get('article_number')}): {a.get('article_title')}" for a in arts])

    system = "Ты генерируешь multi-hop вопросы по Гражданскому кодексу РФ: ответ требует объединить нормы из НЕСКОЛЬКИХ статей."
    user = f"""
Сгенерируй {n_items} multi-hop вопросов, которые требуют использовать ОБЕ приведённые статьи.

ИСТОЧНИКИ (обязательно используй обе):
{src_list}

Требования:
- Вопрос самодостаточный, по-русски, без упоминания 'в приведённом тексте'.
- НЕЛЬЗЯ добавлять факты вне приведённых статей.
- НЕЛЬЗЯ ссылаться на другие статьи, кроме этих двух.
- Не используй процессуальные формулировки типа "не докажет", "бремя доказывания", "презумпция" и т.п., если это не следует напрямую из дословных цитат.
- Для каждого вопроса верни:
  - gold_points: 4–8 ключевых пунктов (каждый пункт — короткая фраза).
  - evidence: для КАЖДОГО пункта 1 цитату quote (<=180 символов), которая ДОСЛОВНО есть в тексте и подтверждает пункт,
    и article_id (строго один из двух источников).
- В evidence должны быть цитаты ИЗ ОБЕИХ статей (минимум по одному пункту из каждой статьи).

Верни СТРОГО JSON:
{{
  "items": [
    {{
      "question": "...",
      "gold_points": ["...","..."],
      "evidence": [
        {{"point": "...", "article_id": "...", "quote": "..."}}
      ]
    }}
  ]
}}

Вот статьи:
{ctxs}
""".strip()

    data = llm_json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.25,
        max_tokens=2600
    )
    return data.get("items", []) if isinstance(data, dict) else []

import re

def is_question_text(q: str) -> bool:
    if not q:
        return False
    s = q.strip()

    # Должен быть вопросительный знак
    if "?" not in s:
        return False

    # Отсеиваем "копипасту нормы", которая часто начинается так
    bad_prefixes = (
        "в случаях",
        "в случае",
        "если ",
        "при ",
        "за ",
        "обязана",
        "обязан",
        "вправе",
        "подлеж",
        "может требовать полного возмещения",  # частый копипаст из ст.15
    )
    sl = s.lower()
    if sl.startswith(bad_prefixes):
        return False

    # Минимальная длина, чтобы не проходили короткие обрывки
    if len(s) < 25:
        return False

    return True


def generate_dataset_multihop(out_path: Path, target_n: int = TARGET_N, seed: int = 404) -> None:
    dataset_name = "gk_multihop_points_v1"
    task_type = "multihop_points"

    existing_ids, existing_n = load_existing_ids(out_path)
    print("Existing:", existing_n, "-> will continue")

    seen_q = set()
    if out_path.exists():
        with out_path.open("rb") as f:
            for line in f:
                line=line.strip()
                if not line:
                    continue
                try:
                    obj = orjson.loads(line)
                    _ = is_duplicate_question(obj.get("question",""), seen_q)
                except Exception:
                    pass

    eval_prompts = {
        "answer_prompt_template": "Ответь развёрнуто и по пунктам. Используй только нормы из ГК РФ. Вопрос: {question}",
        "judge_prompt_template": "Сравни пункты ответа с gold_points (precision/recall/F1). Верни JSON {precision,recall,f1}."
    }

    pbar = tqdm(total=target_n, initial=existing_n, desc="Generate gk_multihop_points_v1")
    buffer = []
    produced = existing_n

    combo_seed = seed
    while produced < target_n:
        arts = sample_article_combo(combo_seed, combo_size=2)
        combo_seed += 1

        try:
            items = gen_multihop_items(arts, ITEMS_PER_CALL_MULTIHOP)
        except Exception:
            continue

        # meta — список статей-источников
        meta = {
            "source_articles": [{
                "article_id": a.get("id"),
                "article_number": a.get("article_number"),
                "article_title": a.get("article_title"),
                "part": a.get("part"),
                "section": a.get("section"),
                "chapter": a.get("chapter"),
            } for a in arts]
        }

        for it in items:
            if produced >= target_n:
                break

            q = (it.get("question") or "").strip()
            points = it.get("gold_points") or []
            evs = it.get("evidence") or []

            # if not q or not isinstance(points, list) or len(points) < 3:
            #     continue

            if (not q) or (not is_question_text(q)) or (not isinstance(points, list)) or (len(points) < 3):
                continue


            if is_duplicate_question(q, seen_q):
                continue

            # соберём evidence с chunk_id
            # соберём evidence с chunk_id
            evidence = []
            for ev in evs:
                aid = (ev.get("article_id") or "").strip()
                quote = (ev.get("quote") or "").strip()
                if not aid or not quote:
                    continue
                chunk_id = find_best_chunk_id(aid, quote)
                evidence.append({
                    "article_id": aid,
                    "chunk_id": chunk_id,
                    "evidence_quote": quote,
                    "point": (ev.get("point") or "").strip()
                })

            # === КРИТИЧНЫЕ ФИЛЬТРЫ: настоящий multihop и без "третьих статей" ===
            allowed_ids = {a.get("id") for a in arts if a.get("id")}
            used_ids = {e.get("article_id") for e in evidence if e.get("article_id")}

            # 1) обе статьи должны быть использованы в evidence
            if not allowed_ids.issubset(used_ids):
                continue

            # 2) запрет ссылок на третьи статьи
            if not used_ids.issubset(allowed_ids):
                continue

            # 3) (опционально) минимум 3 пункта evidence
            if len(evidence) < 3:
                continue

            # 4) минимум 2 evidence из КАЖДОЙ статьи
            from collections import Counter
            cnt = Counter(e["article_id"] for e in evidence)
            if any(cnt.get(a.get("id"), 0) < 2 for a in arts):
                continue

            from collections import defaultdict

            # by_art = defaultdict(list)
            # for e in evidence:
            #     by_art[e["article_id"]].append(e.get("chunk_id"))

            # ok = True
            # for a in arts:
            #     aid = a["id"]
            #     chunks = [c for c in by_art.get(aid, []) if c]
            #     if len(set(chunks)) < 2:
            #         ok = False
            #         break
            # if not ok:
            #     continue

            # from collections import defaultdict
            # import re

            # def _norm_quote(s: str) -> str:
            #     s = (s or "").strip()
            #     s = re.sub(r"\s+", " ", s)
            #     return s

            # # требуем 2 РАЗНЫЕ цитаты на каждую статью
            # by_art_quotes = defaultdict(set)
            # for e in evidence:
            #     q = _norm_quote(e.get("evidence_quote"))
            #     if q:
            #         by_art_quotes[e["article_id"]].add(q)

            # ok = True
            # for a in arts:
            #     aid = a["id"]
            #     if len(by_art_quotes.get(aid, set())) < 2:
            #         ok = False
            #         break
            # if not ok:
            #     continue

            from collections import Counter
            cnt = Counter(e["article_id"] for e in evidence)
            if any(cnt.get(a.get("id"), 0) < 2 for a in arts):
                continue





            gold = {
                "should_answer": True,
                "gold_points": [p.strip() for p in points if isinstance(p, str) and p.strip()],
            }

            rec = make_record_base(
                dataset_name=dataset_name,
                task_type=task_type,
                question=q,
                meta=meta,
                evidence=evidence,
                gold=gold,
                eval_prompts=eval_prompts,
            )
            buffer.append(rec)
            produced += 1
            pbar.update(1)

        if len(buffer) >= 40:
            append_jsonl(out_path, buffer)
            buffer = []

    if buffer:
        append_jsonl(out_path, buffer)

    pbar.close()
    print("DONE:", out_path, "rows:", produced)

out_path_4 = OUT_DIR / "gk_multihop_points_v1.jsonl"
#generate_dataset_multihop(out_path_4, target_n=5, seed=404)

# %%
def gen_entail_items_from_article(a: Dict[str, Any], n_items: int) -> List[Dict[str, Any]]:
    ctx = build_article_context(a)
    system = "Ты генерируешь задачи на проверку утверждений (true/false) по тексту статьи ГК РФ."
    user = f"""
Сгенерируй {n_items} заданий вида: дано утверждение — верно ли оно согласно приведённой статье ГК РФ?

Требования:
- Вопрос самодостаточный: включи утверждение прямо в вопрос.
- Ответ: строго "да" или "нет" (label).
- Если "нет", добавь краткую корректировку `corrected_claim` (1–2 предложения).
- Верни `evidence_quote` (<=180 символов) — дословная цитата из статьи, подтверждающая правильный label.
- Никаких фактов вне статьи.

Верни СТРОГО JSON:
{{
  "items": [
    {{
      "question": "...",
      "label": "yes|no",
      "corrected_claim": "...",
      "evidence_quote": "..."
    }}
  ]
}}

Вот статья:
{ctx}
""".strip()

    data = llm_json([{"role":"system","content":system}, {"role":"user","content":user}], temperature=0.25, max_tokens=2300)
    return data.get("items", []) if isinstance(data, dict) else []

def generate_dataset_entail(out_path: Path, target_n: int = TARGET_N, seed: int = 505) -> None:
    dataset_name = "gk_entailment_yesno_v1"
    task_type = "entailment_yesno"

    existing_ids, existing_n = load_existing_ids(out_path)
    print("Existing:", existing_n, "-> will continue")

    seen_q = set()
    if out_path.exists():
        with out_path.open("rb") as f:
            for line in f:
                line=line.strip()
                if not line:
                    continue
                try:
                    obj = orjson.loads(line)
                    _ = is_duplicate_question(obj.get("question",""), seen_q)
                except Exception:
                    pass

    need_articles = int(math.ceil(target_n / max(1, ITEMS_PER_CALL_ENTAIL)) * 1.5)
    sampled_articles = stratified_article_sampler(articles, target_articles=need_articles, seed=seed)

    eval_prompts = {
        "answer_prompt_template": 'Ответь строго "да" или "нет". Затем одной строкой укажи, на какую норму опираешься. Вопрос: {question}',
        "judge_prompt_template": 'Сравни ответ с label. Верни JSON {correct:0/1}.'
    }

    pbar = tqdm(total=target_n, initial=existing_n, desc="Generate gk_entailment_yesno_v1")
    buffer = []
    produced = existing_n

    for a in sampled_articles:
        if produced >= target_n:
            break
        try:
            items = gen_entail_items_from_article(a, ITEMS_PER_CALL_ENTAIL)
        except Exception:
            continue

        meta = {
            "part": a.get("part"),
            "section": a.get("section"),
            "subsection": a.get("subsection"),
            "chapter": a.get("chapter"),
            "article_number": a.get("article_number"),
            "article_title": a.get("article_title"),
            "article_id": a.get("id"),
        }

        for it in items:
            if produced >= target_n:
                break
            q = (it.get("question") or "").strip()
            label = (it.get("label") or "").strip().lower()
            corrected = (it.get("corrected_claim") or "").strip()
            quote = (it.get("evidence_quote") or "").strip()

            if not q or not quote or label not in ("yes","no"):
                continue
            if is_duplicate_question(q, seen_q):
                continue

            # aid = a.get("id")
            # chunk_id = find_best_chunk_id(aid, quote) if aid else None

            aid = a.get("id")
            if aid and not quote_exists_in_article(aid, quote):
                continue
            chunk_id = find_best_chunk_id(aid, quote) if aid else None


            evidence = [{
                "article_id": aid,
                "article_number": a.get("article_number"),
                "article_title": a.get("article_title"),
                "chunk_id": chunk_id,
                "evidence_quote": quote
            }]

            gold = {
                "should_answer": True,
                "label": label,                 # yes/no
                "answers": ["да"] if label=="yes" else ["нет"],
                "corrected_claim": corrected
            }

            rec = make_record_base(
                dataset_name=dataset_name,
                task_type=task_type,
                question=q,
                meta=meta,
                evidence=evidence,
                gold=gold,
                eval_prompts=eval_prompts,
            )
            buffer.append(rec)
            produced += 1
            pbar.update(1)

        if len(buffer) >= 50:
            append_jsonl(out_path, buffer)
            buffer = []

    if buffer:
        append_jsonl(out_path, buffer)

    pbar.close()
    print("DONE:", out_path, "rows:", produced)

out_path_5 = OUT_DIR / "gk_entailment_yesno_v1.jsonl"
# generate_dataset_entail(out_path_5, target_n=TARGET_N, seed=505)


# %%

TARGET_N = 600

# %%
generate_dataset_fact_short(out_path_1, target_n=TARGET_N, seed=101)


# %%
# 2) MCQ
generate_dataset_mcq(out_path_2, target_n=TARGET_N, seed=202)

# %%
# 3) abstain
generate_dataset_abstain(out_path_3, target_n=TARGET_N, seed=303)

# %%
# 4) multihop
generate_dataset_multihop(out_path_4, target_n=TARGET_N, seed=404)

# %%

# 5) entailment yes/no
generate_dataset_entail(out_path_5, target_n=TARGET_N, seed=505)


