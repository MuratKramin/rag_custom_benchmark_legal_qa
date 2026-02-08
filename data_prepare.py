# %%
import re
from pathlib import Path

INPUT_PATH = Path("data/gk_1_cleaned3.txt")

def force_article_newlines(text: str) -> str:
    # Добавляем перенос перед "Статья N." если до этого нет \n
    # Учитываем также "Статья 8.1."
    pattern = re.compile(r"(?<!\n)(Статья\s+\d+(?:\.\d+)?\.)")
    text = pattern.sub(r"\n\1", text)
    # Схлопываем слишком длинные пачки переносов
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def main():
    raw = INPUT_PATH.read_text(encoding="utf-8", errors="ignore")
    fixed = force_article_newlines(raw)
    out_path = INPUT_PATH.with_name(INPUT_PATH.stem + "_articles.txt")
    out_path.write_text(fixed, encoding="utf-8")
    print(f"Готово: {out_path}")

if __name__ == "__main__":
    main()


# %%
import re
import json
from pathlib import Path

INPUT_PATH = Path("data/gk_1_cleaned3_articles.txt")
OUTPUT_PATH = Path("data/gk_1_structured_articles_v2.jsonl")
OUTPUT_PATH_WITH_ID = Path("data/gk_1_structured_articles_v2_with_id.jsonl")


ORDINAL_MAP = {
    "первая": 1,
    "вторая": 2,
    "третья": 3,
    "четвертая": 4,
    "пятая": 5,
    "шестая": 6,
}


def roman_to_int(s: str) -> int | None:
    if not s:
        return None
    s = s.upper()
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    prev = 0
    for ch in reversed(s):
        v = values.get(ch, 0)
        if v < prev:
            total -= v
        else:
            total += v
            prev = v
    return total or None


def sanitize_num(s: str) -> str:
    """
    Нормализация числовых фрагментов для id:
    "8.1" -> "8_1", "123.16-3" -> "123_16_3"
    """
    s = s.strip()
    # заменяем точки и дефисы на "_"
    s = re.sub(r"[.\-]", "_", s)
    # убираем всё, кроме цифр и "_" (на всякий)
    s = re.sub(r"[^0-9_]", "", s)
    # убираем возможные двойные "_"
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


def make_id(art: dict) -> str:
    """
    Строим детерминированный ID на основе структуры:
    gk_rf_p1_s1_ss2_ch4_par1_art50
    """
    parts = ["gk_rf"]

    if art.get("part_number") is not None:
        parts.append(f"p{art['part_number']}")

    if art.get("section_number") is not None:
        parts.append(f"s{art['section_number']}")

    if art.get("subsection_number") is not None:
        parts.append(f"ss{art['subsection_number']}")

    chapter_number = art.get("chapter_number")
    if chapter_number:
        parts.append(f"ch{sanitize_num(str(chapter_number))}")

    paragraph_number = art.get("paragraph_number")
    if paragraph_number:
        parts.append(f"par{sanitize_num(str(paragraph_number))}")

    article_number = art.get("article_number")
    if article_number:
        parts.append(f"art{sanitize_num(str(article_number))}")

    return "_".join(parts)


def main():
    text = INPUT_PATH.read_text(encoding="utf-8")
    text = text.replace("\xa0", " ")

    # Разрывы строк перед ключевыми заголовками
    keywords = ["Раздел ", "Подраздел ", "Глава ", "§ ", "Статья "]
    for kw in keywords:
        text = re.sub(r"\s+(" + re.escape(kw) + r")", r"\n\1", text)

    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]

    # --- Регекспы для структуры ---

    part_re = re.compile(r"^(Часть\s+(первая|вторая|третья|четвертая))\b", re.IGNORECASE)
    section_re = re.compile(r"^(Раздел\s+([IVXLCDM]+)\.?\s*(.*))")
    subsection_re = re.compile(r"^(Подраздел\s+(\d+)\.?\s*(.*))")
    chapter_re = re.compile(r"^(Глава\s+(\d+(?:\.\d+)?)\.?\s*(.*))")
    paragraph_re = re.compile(r"^[–\-]?\s*(§\s*(\d+(?:\.\d+)?))\.?\s*(.*)")
    article_re = re.compile(r"^Статья\s+([\d][\d\.\-]*)\.?\s*(.+)")

    # --- Текущее состояние структуры ---

    current_part = None
    current_part_number = None

    current_section = None
    current_section_number = None
    current_section_roman = None
    current_section_title = None

    current_subsection = None
    current_subsection_number = None
    current_subsection_title = None

    current_chapter = None
    current_chapter_number = None
    current_chapter_title = None

    current_paragraph = None
    current_paragraph_number = None
    current_paragraph_title = None

    current_article = None
    current_body_lines: list[str] = []
    articles: list[dict] = []

    def flush_article():
        nonlocal current_article, current_body_lines, articles
        if current_article is not None:
            body = " ".join(current_body_lines).strip()
            current_article["body"] = body
            # генерируем ID
            current_article["id"] = make_id(current_article)
            articles.append(current_article)
            current_article = None
            current_body_lines = []

    for line in lines:
        # --- Часть ---
        m = part_re.match(line)
        if m:
            flush_article()
            current_part = m.group(1).strip()
            ordinal_word = m.group(2).lower()
            current_part_number = ORDINAL_MAP.get(ordinal_word)
            continue

        # --- Раздел ---
        m = section_re.match(line)
        if m:
            flush_article()
            current_section = m.group(1).strip()
            current_section_roman = m.group(2)
            current_section_number = roman_to_int(current_section_roman)
            title = m.group(3).strip() if m.group(3) else None
            current_section_title = title or None
            continue

        # --- Подраздел ---
        m = subsection_re.match(line)
        if m:
            flush_article()
            current_subsection = m.group(1).strip()
            current_subsection_number = int(m.group(2))
            title = m.group(3).strip() if m.group(3) else None
            current_subsection_title = title or None
            continue

        # --- Глава ---
        m = chapter_re.match(line)
        if m:
            flush_article()
            current_chapter = m.group(1).strip()
            current_chapter_number = m.group(2).strip()
            title = m.group(3).strip() if m.group(3) else None
            current_chapter_title = title or None
            # при смене главы сбрасываем параграф
            current_paragraph = None
            current_paragraph_number = None
            current_paragraph_title = None
            continue

        # --- Параграф (§ ...) ---
        m = paragraph_re.match(line)
        if m:
            flush_article()
            current_paragraph = m.group(1).strip()
            current_paragraph_number = m.group(2).strip()
            title = m.group(3).strip() if m.group(3) else None
            current_paragraph_title = title or None
            continue

        # --- Статья ---
        m = article_re.match(line)
        if m:
            flush_article()
            article_number = m.group(1).strip()
            if article_number.endswith('.'):
                article_number = article_number[:-1]

            rest = m.group(2).strip()
            title = rest
            first_body_fragment = ""

            body_start = re.search(r"\s(\d+)\.\s", rest)
            if body_start and body_start.group(1) == "1":
                title = rest[:body_start.start()].strip()
                first_body_fragment = rest[body_start.start(1):].strip()

            current_article = {
                "part": current_part,
                "part_number": current_part_number,

                "section": current_section,
                "section_number": current_section_number,
                "section_roman": current_section_roman,
                "section_title": current_section_title,

                "subsection": current_subsection,
                "subsection_number": current_subsection_number,
                "subsection_title": current_subsection_title,

                "chapter": current_chapter,
                "chapter_number": current_chapter_number,
                "chapter_title": current_chapter_title,

                "paragraph": current_paragraph,
                "paragraph_number": current_paragraph_number,
                "paragraph_title": current_paragraph_title,

                "article_number": article_number,
                "article_title": title,
            }
            current_body_lines = []
            if first_body_fragment:
                current_body_lines.append(first_body_fragment)
            continue

        # --- Обычный текст ---
        if current_article is not None:
            current_body_lines.append(line)
        else:
            continue

    flush_article()

    # Пишем два файла: без id и с id
    with OUTPUT_PATH.open("w", encoding="utf-8") as f_plain, \
         OUTPUT_PATH_WITH_ID.open("w", encoding="utf-8") as f_with_id:

        for art in articles:
            # версия с id
            f_with_id.write(json.dumps(art, ensure_ascii=False))
            f_with_id.write("\n")

            # версия без id (копия, чтобы не мутировать исходный dict)
            art_no_id = dict(art)
            art_no_id.pop("id", None)
            f_plain.write(json.dumps(art_no_id, ensure_ascii=False))
            f_plain.write("\n")

    print(f"Готово. Статей распарсено: {len(articles)}")
    print(f"Без id: {OUTPUT_PATH}")
    print(f"С id:   {OUTPUT_PATH_WITH_ID}")


if __name__ == "__main__":
    main()


# %%
import json
from pathlib import Path

# ====== настройки чанкинга ======
INPUT_PATH = Path("data/gk_1_structured_articles_v2_with_id.jsonl")
OUTPUT_PATH = Path("data/gk_1_chunks_v1.jsonl")

MAX_CHARS = 2000   # целевой размер чанка (можно подстроить)
OVERLAP_CHARS = 0  # перекрытие между чанками, чтобы не рвать смысл


def normalize_whitespace(text: str) -> str:
    """Схлопываем лишние пробелы и переводы строк в один пробел."""
    # Если хочешь сохранить переводы строк внутри статьи — убери .replace("\n", " ")
    return " ".join(text.replace("\n", " ").split())


def split_into_chunks(text: str, max_size: int = MAX_CHARS, overlap: int = OVERLAP_CHARS):
    """
    Разбиение по символам с попыткой не рвать предложения.
    Важно: не двигаем start назад (чтобы не плодить сильные дубли).
    """
    text = normalize_whitespace(text)
    n = len(text)
    if n <= max_size:
        return [text]

    chunks = []
    start = 0
    prev_end = 0

    while start < n:
        end = min(start + max_size, n)

        # Пытаемся найти красивую границу внутри [start:end]
        if end < n:
            window = text[start:end]
            candidates = [
                window.rfind(". "),
                window.rfind("? "),
                window.rfind("! "),
                window.rfind("; "),
                window.rfind(": "),
            ]
            last_boundary = max(candidates)

            if last_boundary != -1 and last_boundary > max_size * 0.3:
                end = start + last_boundary + 1  # включаем знак

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= n:
            break

        prev_end = end
        # следующий start – с overlap, но не меньше предыдущего end
        next_start = end - overlap if overlap > 0 else end
        start = max(prev_end, next_start)

    return chunks



def make_chunk_text(article: dict, body_chunk: str) -> str:
    """
    Добавляем в текст чанка заголовок статьи, чтобы RAG видел номер и название.
    """
    art_num = article.get("article_number")
    art_title = article.get("article_title") or ""
    header_parts = []

    if art_num:
        header_parts.append(f"Статья {art_num}.")
    if art_title:
        header_parts.append(art_title)

    header = " ".join(header_parts).strip()
    if header:
        return header + "\n\n" + body_chunk
    else:
        return body_chunk


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Не найден входной файл: {INPUT_PATH}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    total_articles = 0
    total_chunks = 0

    with INPUT_PATH.open("r", encoding="utf-8") as fin, \
         OUTPUT_PATH.open("w", encoding="utf-8") as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue

            article = json.loads(line)
            total_articles += 1

            article_id = article.get("id")
            body = article.get("body", "")

            # 1) делаем чанки текста статьи
            body_chunks = split_into_chunks(body, MAX_CHARS, OVERLAP_CHARS)

            for idx, body_chunk in enumerate(body_chunks, start=1):
                chunk_id = f"{article_id}_c{idx}" if article_id else f"article_{total_articles}_c{idx}"
                text = make_chunk_text(article, body_chunk)

                # 2) собираем meta
                meta = {
                    "part": article.get("part"),
                    "part_number": article.get("part_number"),
                    "section": article.get("section"),
                    "section_number": article.get("section_number"),
                    "section_roman": article.get("section_roman"),
                    "section_title": article.get("section_title"),
                    "subsection": article.get("subsection"),
                    "subsection_number": article.get("subsection_number"),
                    "subsection_title": article.get("subsection_title"),
                    "chapter": article.get("chapter"),
                    "chapter_number": article.get("chapter_number"),
                    "chapter_title": article.get("chapter_title"),
                    "paragraph": article.get("paragraph"),
                    "paragraph_number": article.get("paragraph_number"),
                    "paragraph_title": article.get("paragraph_title"),
                    "article_id": article_id,
                    "article_number": article.get("article_number"),
                    "article_title": article.get("article_title"),
                    "chunk_index": idx,
                }

                chunk_obj = {
                    "id": chunk_id,
                    "article_id": article_id,
                    "text": text,
                    "meta": meta,
                }

                fout.write(json.dumps(chunk_obj, ensure_ascii=False) + "\n")
                total_chunks += 1

    print(f"Готово. Статей обработано: {total_articles}, чанков создано: {total_chunks}")
    print(f"Файл с чанками: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()


# %%
import json
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = "data/gk_1_chunks_v1.jsonl"
EMB_PATH = "data/gk_1_chunks_frida_embeddings.npy"
META_PATH = "data/gk_1_chunks_frida_meta.jsonl"

def load_chunks(path):
    texts = []
    metas = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            texts.append(obj["text"])
            # всё остальное — как мета
            metas.append({
                "id": obj["id"],
                "article_id": obj.get("article_id"),
                "meta": obj.get("meta", {}),
            })
    return texts, metas

def main():
    # 1. Загружаем чанки
    texts, metas = load_chunks(CHUNKS_PATH)
    print(f"Loaded {len(texts)} chunks")

    # 2. Загружаем модель эмбеддингов (как у препода)
    model = SentenceTransformer("ai-forever/FRIDA",device='mps')

    # 3. Считаем эмбеддинги
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # удобно для dot-product ~ cosine
    )

    print("Embeddings shape:", embeddings.shape)

    # 4. Сохраняем вектора отдельно
    np.save(EMB_PATH, embeddings)
    print(f"Saved embeddings to {EMB_PATH}")

    # 5. Сохраняем мета-инфу без векторов
    with open(META_PATH, "w", encoding="utf-8") as f_out:
        for m in metas:
            f_out.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"Saved meta to {META_PATH}")

if __name__ == "__main__":
    main()



