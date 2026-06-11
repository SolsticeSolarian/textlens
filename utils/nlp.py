"""NLP utilities: tokenization, POS tagging, lemmatization, frequency, KWIC."""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from typing import Literal

from natasha import (
    Doc,
    MorphVocab,
    NewsEmbedding,
    NewsMorphTagger,
    NewsSyntaxParser,
    Segmenter,
)

# ── Natasha pipeline (loaded once) ──────────────────────────────────────────
_segmenter = Segmenter()
_morph_vocab = MorphVocab()
_emb = NewsEmbedding()
_morph_tagger = NewsMorphTagger(_emb)
# Syntax parser reuses the already-loaded NewsEmbedding; built lazily so that
# текстов, где синтаксис не нужен, не платят за загрузку.
_syntax_parser: NewsSyntaxParser | None = None


def _get_syntax_parser() -> NewsSyntaxParser:
    global _syntax_parser
    if _syntax_parser is None:
        _syntax_parser = NewsSyntaxParser(_emb)
    return _syntax_parser


# Closed-class UD parts of speech → "функциональные" (служебные) слова.
_FUNCTION_POS = {"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"}

# Dependency relations that introduce a clause (used to count клаузы).
# Покрываем и UD-метки natasha, и метки spaCy (relcl, csubjpass).
_CLAUSAL_DEPS = {
    "root", "ccomp", "xcomp", "advcl", "acl", "acl:relcl", "relcl",
    "csubj", "csubjpass", "csubj:pass",
}

# ── spaCy loaded lazily so startup is fast if only RU is used ───────────────
_spacy_nlp = None


def _get_spacy():
    global _spacy_nlp
    if _spacy_nlp is None:
        import spacy
        _spacy_nlp = spacy.load("en_core_web_sm")
    return _spacy_nlp


# POS labels → human-readable (universal tagset)
_POS_LABELS: dict[str, str] = {
    "NOUN": "Существительное",
    "VERB": "Глагол",
    "ADJ": "Прилагательное",
    "ADV": "Наречие",
    "PROPN": "Собственное имя",
    "PRON": "Местоимение",
    "DET": "Детерминатив",
    "ADP": "Предлог",
    "CCONJ": "Союз (сочинит.)",
    "SCONJ": "Союз (подчинит.)",
    "PART": "Частица",
    "INTJ": "Междометие",
    "NUM": "Числительное",
    "PUNCT": "Пунктуация",
    "X": "Прочее",
    "SYM": "Символ",
    "AUX": "Вспом. глагол",
}

# Russian stop-words (compact set)
_RU_STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со",
    "как", "а", "то", "все", "она", "так", "его", "но", "да",
    "ты", "к", "у", "же", "вы", "за", "бы", "по", "только",
    "её", "мне", "было", "вот", "от", "меня", "ещё", "нет",
    "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг",
    "ли", "если", "уже", "или", "ни", "быть", "был", "него",
    "до", "вас", "нибудь", "опять", "уж", "вам", "ведь", "там",
    "потом", "себя", "ничего", "ей", "может", "они", "тут", "где",
    "есть", "надо", "ней", "для", "мы", "тебя", "их", "чем",
    "была", "сам", "чтоб", "без", "будто", "чего", "раз", "тоже",
    "себе", "под", "будет", "ж", "тогда", "кто", "этот", "того",
    "потому", "этого", "какой", "совсем", "ним", "здесь", "этом",
    "один", "почти", "мой", "тем", "чтобы", "нее", "сейчас",
    "были", "куда", "зачем", "всех", "никогда", "можно", "при",
    "наконец", "два", "об", "другой", "хоть", "после", "над",
    "больше", "тот", "через", "эти", "нас", "про", "всего",
    "него", "какая", "много", "разве", "три", "эту", "моя",
    "впрочем", "хорошо", "свою", "этой", "перед", "иногда",
    "лучше", "чуть", "том", "нельзя", "такой", "им", "более",
    "всегда", "конечно", "всю", "между",
}


def detect_lang(text: str) -> Literal["ru", "en"]:
    """Heuristic: count Cyrillic vs Latin letters."""
    cyrillic = sum(1 for c in text if "Ѐ" <= c <= "ӿ")
    latin = sum(1 for c in text if "a" <= c.lower() <= "z")
    return "ru" if cyrillic >= latin else "en"


def tokenize(text: str, lang: str) -> list[str]:
    """Return list of word tokens (no punct, lowercase)."""
    if lang == "ru":
        return [t.lower() for t in re.findall(r"[А-Яа-яёЁA-Za-z\-]+", text) if len(t) > 1]
    else:
        doc = _get_spacy()(text)
        return [t.lower_ for t in doc if t.is_alpha and len(t.text) > 1]


def get_pos_tags(text: str, lang: str) -> list[dict]:
    """Return list of {word, lemma, pos, pos_label} dicts."""
    results: list[dict] = []

    if lang == "ru":
        doc = Doc(text)
        doc.segment(_segmenter)
        doc.tag_morph(_morph_tagger)
        for token in doc.tokens:
            token.lemmatize(_morph_vocab)
            pos = token.pos or "X"
            if re.fullmatch(r"[А-Яа-яёЁA-Za-z\-]+", token.text) and len(token.text) > 1:
                results.append({
                    "word": token.text.lower(),
                    "lemma": (token.lemma or token.text).lower(),
                    "pos": pos,
                    "pos_label": _POS_LABELS.get(pos, pos),
                })
    else:
        spacy_doc = _get_spacy()(text)
        for token in spacy_doc:
            if token.is_alpha and len(token.text) > 1:
                pos = token.pos_
                results.append({
                    "word": token.lower_,
                    "lemma": token.lemma_.lower(),
                    "pos": pos,
                    "pos_label": _POS_LABELS.get(pos, pos),
                })

    return results


def get_frequency(tokens: list[str], n: int = 50) -> Counter:
    return Counter(tokens).most_common(n)  # type: ignore[return-value]


def get_stopwords(lang: str) -> set[str]:
    if lang == "ru":
        return _RU_STOPWORDS
    else:
        from spacy.lang.en.stop_words import STOP_WORDS
        return set(STOP_WORDS)


def clean_text(
    text: str,
    lang: str,
    remove_stopwords: bool = False,
    remove_punct: bool = False,
    remove_numbers: bool = False,
    lowercase: bool = False,
    lemmatize: bool = False,
    extra_stopwords: set[str] = frozenset(),
) -> str:
    """Apply cleaning steps in order and return cleaned text.

    extra_stopwords — additional words/lemmas to always remove
    (used for user-defined words and POS-based exclusions).
    """
    if lowercase:
        text = text.lower()

    if remove_numbers:
        text = re.sub(r"\b\d+\b", "", text)

    if remove_punct:
        text = re.sub(r"[^\w\s\-]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

    stopwords = (get_stopwords(lang) if remove_stopwords else set()) | set(extra_stopwords)
    need_filter = bool(stopwords)

    if lemmatize or need_filter:
        if lemmatize and lang == "ru":
            doc = Doc(text)
            doc.segment(_segmenter)
            doc.tag_morph(_morph_tagger)
            for token in doc.tokens:
                token.lemmatize(_morph_vocab)
            words = []
            for token in doc.tokens:
                lemma = (token.lemma or token.text).lower()
                if need_filter and lemma in stopwords:
                    continue
                words.append(lemma)
            text = " ".join(words)

        elif lemmatize and lang == "en":
            spacy_doc = _get_spacy()(text)
            words = []
            for token in spacy_doc:
                if not token.is_space:
                    lemma = token.lemma_.lower()
                    if need_filter and lemma in stopwords:
                        continue
                    words.append(lemma)
            text = " ".join(words)

        elif need_filter:
            tokens = text.split()
            text = " ".join(t for t in tokens if t.lower() not in stopwords)

    return text.strip()


def kwic_search(
    text: str,
    query: str,
    window: int = 5,
    use_regex: bool = False,
) -> list[dict]:
    """Return KWIC contexts as list of {left, match, right, position}."""
    words = re.findall(r"\S+", text)
    results = []

    if use_regex:
        pattern = re.compile(query, re.IGNORECASE)
        matcher = lambda w: bool(pattern.search(w))
    else:
        q_lower = query.lower()
        matcher = lambda w: w.lower() == q_lower or q_lower in w.lower()

    for i, word in enumerate(words):
        if matcher(word):
            left = " ".join(words[max(0, i - window): i])
            right = " ".join(words[i + 1: i + 1 + window])
            results.append({
                "position": i,
                "left": left,
                "match": word,
                "right": right,
            })

    return results


def lexical_diversity(tokens: list[str]) -> float:
    """Type-Token Ratio."""
    if not tokens:
        return 0.0
    return round(len(set(tokens)) / len(tokens), 4)


def mattr(tokens: list[str], window: int = 50) -> float:
    """Moving-Average Type-Token Ratio.

    Среднее TTR по скользящему окну фиксированной длины — устойчивее к длине
    текста, чем обычный TTR (который падает с ростом N). Если токенов меньше
    окна, возвращаем обычный TTR.
    """
    if not tokens:
        return 0.0
    if len(tokens) <= window:
        return lexical_diversity(tokens)
    ratios = [
        len(set(tokens[i:i + window])) / window
        for i in range(len(tokens) - window + 1)
    ]
    return round(sum(ratios) / len(ratios), 4)


def split_sentences(text: str, lang: str) -> list[str]:
    """Разбить текст на предложения (RU — natasha, EN — spaCy)."""
    text = text.strip()
    if not text:
        return []
    if lang == "ru":
        doc = Doc(text)
        doc.segment(_segmenter)
        return [s.text.strip() for s in doc.sents if s.text.strip()]
    else:
        spacy_doc = _get_spacy()(text)
        return [s.text.strip() for s in spacy_doc.sents if s.text.strip()]


def _ru_syntax_sentences(text: str) -> list[list[dict]]:
    """Распарсить RU-текст и вернуть список предложений, каждое — список
    токенов с полями {id, head_id, rel}. Идентификаторы локальны для предложения.
    """
    doc = Doc(text)
    doc.segment(_segmenter)
    doc.parse_syntax(_get_syntax_parser())
    sentences: list[list[dict]] = []
    for sent in doc.sents:
        toks = []
        for t in sent.tokens:
            # natasha id вида "1_3" (sent_index_token_index); берём локальную часть.
            local_id = t.id.split("_")[-1]
            head = t.head_id.split("_")[-1] if t.head_id else "0"
            toks.append({"id": local_id, "head_id": head, "rel": (t.rel or "").lower()})
        if toks:
            sentences.append(toks)
    return sentences


def _tree_depth(tokens: list[dict]) -> int:
    """Максимальная глубина дерева зависимостей предложения.

    tokens — список {id, head_id, rel}; head_id == "0" (или == id) у корня.
    """
    head_of = {t["id"]: t["head_id"] for t in tokens}

    def depth(node_id: str, seen: frozenset) -> int:
        head = head_of.get(node_id, "0")
        if head in ("0", node_id) or head not in head_of or node_id in seen:
            return 0
        return 1 + depth(head, seen | {node_id})

    return max((depth(t["id"], frozenset()) for t in tokens), default=0)


def _count_clauses(rels: list[str]) -> int:
    """Число клауз в предложении ≈ количество клаузальных отношений (минимум 1)."""
    n = sum(1 for r in rels if r in _CLAUSAL_DEPS)
    return max(1, n)


def syntactic_metrics(text: str, lang: str) -> dict:
    """Средняя глубина дерева зависимостей и среднее число клауз на предложение."""
    depths: list[int] = []
    clauses: list[int] = []

    if lang == "ru":
        for toks in _ru_syntax_sentences(text):
            depths.append(_tree_depth(toks))
            clauses.append(_count_clauses([t["rel"] for t in toks]))
    else:
        spacy_doc = _get_spacy()(text)
        for sent in spacy_doc.sents:
            toks = [
                {"id": str(t.i), "head_id": str(t.head.i) if t.head.i != t.i else "0",
                 "rel": t.dep_.lower()}
                for t in sent
            ]
            if not toks:
                continue
            depths.append(_tree_depth(toks))
            clauses.append(_count_clauses([t["rel"] for t in toks]))

    return {
        "mean_tree_depth": round(sum(depths) / len(depths), 2) if depths else 0.0,
        "mean_clauses": round(sum(clauses) / len(clauses), 2) if clauses else 0.0,
    }


def function_word_ratio(pos_tags: list[dict]) -> float:
    """Доля служебных (функциональных) слов от всех токенов с POS."""
    if not pos_tags:
        return 0.0
    fn = sum(1 for t in pos_tags if t["pos"] in _FUNCTION_POS)
    return round(fn / len(pos_tags), 4)
