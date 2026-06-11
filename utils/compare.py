"""Кросс-язычное сравнение оригинала и перевода.

Семантика — через LaBSE (sentence-transformers), выровненные на параллельных
корпусах эмбеддинги держат смысл через языки. Выравнивание предложений — монотонный
DP по матрице косинусных сходств (vecalign-подобный подход). Word alignment — SimAlign
(multilingual BERT, без обучения). Структурные метрики агрегируются из utils.nlp.

Модуль не импортирует streamlit — тяжёлые модели грузятся лениво синглтонами
(как _get_spacy в nlp.py); кеширование вычислений делает app.py.
"""

from __future__ import annotations

import numpy as np

from .nlp import (
    function_word_ratio,
    get_pos_tags,
    lexical_diversity,
    mattr,
    split_sentences,
    syntactic_metrics,
    tokenize,
)

# ── Ленивые синглтоны тяжёлых моделей ────────────────────────────────────────
_labse = None
_aligner = None


def _get_labse():
    """LaBSE — cross-lingual sentence embeddings (109 языков, обучена на bitext)."""
    global _labse
    if _labse is None:
        from sentence_transformers import SentenceTransformer
        _labse = SentenceTransformer("sentence-transformers/LaBSE")
    return _labse


def _get_aligner():
    """SimAlign на multilingual BERT — word alignment без обучения."""
    global _aligner
    if _aligner is None:
        from simalign import SentenceAligner
        _aligner = SentenceAligner(
            model="bert", token_type="bpe", matching_methods="i"
        )
    return _aligner


# ── Эмбеддинги и сходство ────────────────────────────────────────────────────
def embed_sentences(sentences: list[str]) -> np.ndarray:
    """Вернуть нормализованные эмбеддинги предложений (n × d)."""
    if not sentences:
        return np.zeros((0, 768), dtype=np.float32)
    model = _get_labse()
    return model.encode(
        sentences,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


def similarity_matrix(emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    """Матрица косинусных сходств (эмбеддинги уже нормализованы → dot product)."""
    if emb_a.size == 0 or emb_b.size == 0:
        return np.zeros((emb_a.shape[0], emb_b.shape[0]), dtype=np.float32)
    return emb_a @ emb_b.T


# ── Выравнивание предложений (монотонный DP) ─────────────────────────────────
def align_sentences(
    emb_orig: np.ndarray,
    emb_trans: np.ndarray,
    skip_penalty: float = 0.4,
) -> list[dict]:
    """Монотонное выравнивание предложений по матрице сходств.

    Операции: 1-1, 1-0 (пропуск в оригинале), 0-1 (вставка в переводе),
    1-2 и 2-1 (одно предложение ↔ два). Возвращает список пар
    {orig_idx, trans_idx, score}, где idx — список индексов (может быть пустым
    для пропусков/вставок). vecalign-подобная схема через эмбеддинги.

    skip_penalty — «стоимость» сходства для операций пропуска/вставки; чем
    выше, тем неохотнее DP оставляет предложение без пары.
    """
    n, m = emb_orig.shape[0], emb_trans.shape[0]
    if n == 0 and m == 0:
        return []
    if n == 0:
        return [{"orig_idx": [], "trans_idx": [j], "score": 0.0} for j in range(m)]
    if m == 0:
        return [{"orig_idx": [i], "trans_idx": [], "score": 0.0} for i in range(n)]

    sim = similarity_matrix(emb_orig, emb_trans)

    def pair_sim(i: int, j: int) -> float:
        return float(sim[i, j])

    def pair_sim_merge(i: int, js: list[int]) -> float:
        # Сходство одного предложения с усреднённым эмбеддингом двух соседних.
        merged = emb_trans[js].mean(axis=0)
        merged /= (np.linalg.norm(merged) + 1e-9)
        return float(emb_orig[i] @ merged)

    def pair_sim_merge_o(idx_i: list[int], j: int) -> float:
        merged = emb_orig[idx_i].mean(axis=0)
        merged /= (np.linalg.norm(merged) + 1e-9)
        return float(merged @ emb_trans[j])

    NEG = -1e9
    # dp[i][j] — лучший суммарный «выигрыш» по сходству для первых i и j предложений.
    dp = np.full((n + 1, m + 1), NEG, dtype=np.float64)
    back: dict[tuple[int, int], tuple] = {}
    dp[0][0] = 0.0

    for i in range(n + 1):
        for j in range(m + 1):
            if dp[i][j] <= NEG:
                continue
            cur = dp[i][j]
            # 1-1
            if i < n and j < m:
                s = cur + pair_sim(i, j)
                if s > dp[i + 1][j + 1]:
                    dp[i + 1][j + 1] = s
                    back[(i + 1, j + 1)] = ("1-1", i, j)
            # 1-0 (пропуск предложения оригинала)
            if i < n:
                s = cur - skip_penalty
                if s > dp[i + 1][j]:
                    dp[i + 1][j] = s
                    back[(i + 1, j)] = ("1-0", i, j)
            # 0-1 (вставка предложения перевода)
            if j < m:
                s = cur - skip_penalty
                if s > dp[i][j + 1]:
                    dp[i][j + 1] = s
                    back[(i, j + 1)] = ("0-1", i, j)
            # 1-2
            if i < n and j + 1 < m:
                s = cur + pair_sim_merge(i, [j, j + 1])
                if s > dp[i + 1][j + 2]:
                    dp[i + 1][j + 2] = s
                    back[(i + 1, j + 2)] = ("1-2", i, j)
            # 2-1
            if i + 1 < n and j < m:
                s = cur + pair_sim_merge_o([i, i + 1], j)
                if s > dp[i + 2][j + 1]:
                    dp[i + 2][j + 1] = s
                    back[(i + 2, j + 1)] = ("2-1", i, j)

    # Восстановление пути.
    pairs: list[dict] = []
    i, j = n, m
    while (i, j) != (0, 0):
        op, pi, pj = back[(i, j)]
        if op == "1-1":
            pairs.append({"orig_idx": [pi], "trans_idx": [pj], "score": round(pair_sim(pi, pj), 4)})
        elif op == "1-0":
            pairs.append({"orig_idx": [pi], "trans_idx": [], "score": 0.0})
        elif op == "0-1":
            pairs.append({"orig_idx": [], "trans_idx": [pj], "score": 0.0})
        elif op == "1-2":
            pairs.append({"orig_idx": [pi], "trans_idx": [pj, pj + 1],
                          "score": round(pair_sim_merge(pi, [pj, pj + 1]), 4)})
        elif op == "2-1":
            pairs.append({"orig_idx": [pi, pi + 1], "trans_idx": [pj],
                          "score": round(pair_sim_merge_o([pi, pi + 1], pj), 4)})
        i, j = pi, pj

    pairs.reverse()
    return pairs


def document_similarity(pairs: list[dict]) -> float:
    """Среднее сходство по выровненным парам (пропуски/вставки считаются как 0)."""
    if not pairs:
        return 0.0
    scores = [p["score"] for p in pairs]
    return round(sum(scores) / len(scores), 4)


# ── Структурно-лексические метрики ───────────────────────────────────────────
def structural_metrics(text: str, lang: str) -> dict:
    """Метрики, считаемые на одном тексте (для последующего сравнения)."""
    tokens = tokenize(text, lang)
    pos_tags = get_pos_tags(text, lang)
    sentences = split_sentences(text, lang)

    n_tokens = len(tokens)
    avg_word_len = round(sum(len(t) for t in tokens) / n_tokens, 2) if n_tokens else 0.0
    avg_sent_len = round(n_tokens / len(sentences), 2) if sentences else 0.0
    syn = syntactic_metrics(text, lang)

    return {
        "tokens": n_tokens,
        "types": len(set(tokens)),
        "sentences": len(sentences),
        "ttr": lexical_diversity(tokens),
        "mattr": mattr(tokens),
        "avg_sent_len": avg_sent_len,
        "avg_word_len": avg_word_len,
        "function_word_ratio": function_word_ratio(pos_tags),
        "mean_tree_depth": syn["mean_tree_depth"],
        "mean_clauses": syn["mean_clauses"],
    }


# Человекочитаемые названия метрик + признак «больше = богаче» для нормировки.
METRIC_LABELS: dict[str, str] = {
    "ttr": "TTR (лекс. разнообразие)",
    "mattr": "MATTR (скольз. TTR)",
    "avg_sent_len": "Сред. длина предложения",
    "avg_word_len": "Сред. длина слова",
    "function_word_ratio": "Доля служебных слов",
    "mean_tree_depth": "Глубина синт. дерева",
    "mean_clauses": "Клауз на предложение",
}


# ── Word alignment ───────────────────────────────────────────────────────────
def word_align(src_tokens: list[str], tgt_tokens: list[str]) -> list[tuple[int, int]]:
    """Выравнивание слов между предложениями: список пар индексов (src_i, tgt_j)."""
    if not src_tokens or not tgt_tokens:
        return []
    aligner = _get_aligner()
    result = aligner.get_word_aligns(src_tokens, tgt_tokens)
    # matching_methods="i" → доступен метод "itermax".
    aligns = result.get("itermax") or next(iter(result.values()), [])
    return [(int(a), int(b)) for a, b in aligns]
