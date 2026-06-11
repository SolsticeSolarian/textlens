"""Text Analysis Tool — Streamlit app entry point."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from utils.io_helpers import (
    df_to_csv_bytes,
    df_to_excel_bytes,
    fig_to_png_bytes,
    pil_to_png_bytes,
    read_uploaded_file,
    text_to_bytes,
)
from utils.compare import (
    METRIC_LABELS,
    align_sentences,
    document_similarity,
    embed_sentences,
    similarity_matrix,
    structural_metrics,
    word_align,
)
from utils.nlp import (
    clean_text,
    detect_lang,
    get_frequency,
    get_pos_tags,
    kwic_search,
    lexical_diversity,
    split_sentences,
    tokenize,
)
from utils.viz import (
    alignment_heatmap,
    freq_bar,
    metrics_diff_chart,
    pos_bar,
    pos_pie,
    segment_similarity_bar,
    word_alignment_plot,
    wordcloud_img,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TextLens — Анализ текста",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject CSS ───────────────────────────────────────────────────────────────
_css_path = Path(__file__).parent / "styles" / "theme.css"
if _css_path.exists():
    st.markdown(f"<style>{_css_path.read_text()}</style>", unsafe_allow_html=True)


# ── Session state defaults ───────────────────────────────────────────────────
def _init_state():
    defaults = {
        "raw_text": "",
        "lang": "ru",
        "tokens": [],
        "pos_tags": [],
        "freq": Counter(),
        "analyzed": False,
        "lang2": "en",
        "cmp_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ── Cached NLP ───────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _run_nlp(text: str, lang: str):
    tokens = tokenize(text, lang)
    pos_tags = get_pos_tags(text, lang)
    freq = Counter(dict(get_frequency(tokens, n=200)))
    return tokens, pos_tags, freq


# ── Cached cross-lingual comparison (модели грузятся лениво внутри utils) ─────
@st.cache_data(show_spinner=False)
def _run_comparison(text1: str, lang1: str, text2: str, lang2: str):
    """Сегментация → LaBSE-эмбеддинги → выравнивание предложений → метрики.

    Возвращает dict с предложениями, матрицей сходств, выровненными парами,
    общим сходством и структурными метриками обоих текстов.
    """
    sents1 = split_sentences(text1, lang1)
    sents2 = split_sentences(text2, lang2)
    emb1 = embed_sentences(sents1)
    emb2 = embed_sentences(sents2)
    sim = similarity_matrix(emb1, emb2)
    pairs = align_sentences(emb1, emb2)
    return {
        "sents1": sents1,
        "sents2": sents2,
        "sim": sim,
        "pairs": pairs,
        "doc_sim": document_similarity(pairs),
        "metrics1": structural_metrics(text1, lang1),
        "metrics2": structural_metrics(text2, lang2),
    }


@st.cache_data(show_spinner=False)
def _run_word_align(src: str, src_lang: str, tgt: str, tgt_lang: str):
    """Пословное выравнивание двух предложений через SimAlign."""
    src_tokens = tokenize(src, src_lang)
    tgt_tokens = tokenize(tgt, tgt_lang)
    aligns = word_align(src_tokens, tgt_tokens)
    return src_tokens, tgt_tokens, aligns


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## TextLens")
    st.markdown("---")
    st.markdown("## Ввод текста")

    lang_choice = st.radio(
        "Язык",
        ["Авто", "Русский", "English"],
        horizontal=True,
    )

    uploaded = st.file_uploader(
        "Загрузить файл (.txt, .csv)",
        type=["txt", "csv"],
        help="CSV: будет использован первый текстовый столбец",
    )
    if uploaded:
        loaded_text = read_uploaded_file(uploaded)
        st.session_state["raw_text"] = loaded_text
        st.success(f"Загружено: {len(loaded_text)} символов")

    text_input = st.text_area(
        "Или вставьте текст:",
        value=st.session_state["raw_text"],
        height=200,
        placeholder="Введите или вставьте текст для анализа...",
    )

    analyze_btn = st.button("Анализировать", use_container_width=True)

    if analyze_btn:
        raw = text_input.strip()
        if not raw:
            st.error("Введите текст для анализа.")
        else:
            st.session_state["raw_text"] = raw
            if lang_choice == "Авто":
                lang = detect_lang(raw)
            elif lang_choice == "Русский":
                lang = "ru"
            else:
                lang = "en"
            st.session_state["lang"] = lang

            with st.spinner("Анализирую..."):
                tokens, pos_tags, freq = _run_nlp(raw, lang)

            st.session_state["tokens"] = tokens
            st.session_state["pos_tags"] = pos_tags
            st.session_state["freq"] = freq
            st.session_state["analyzed"] = True
            st.success(f"Готово! Язык: {'RU' if lang == 'ru' else 'EN'}")

    st.markdown("---")
    if st.session_state["analyzed"]:
        t = st.session_state["tokens"]
        st.markdown(f"**Токены:** {len(t)}")
        st.markdown(f"**Уникальные:** {len(set(t))}")
        st.markdown(f"**TTR:** {lexical_diversity(t):.3f}")


# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown('<div class="app-title">TextLens</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Интерактивный инструмент анализа текста</div>',
            unsafe_allow_html=True)

if not st.session_state["analyzed"]:
    st.info("Введите текст в боковой панели и нажмите **Анализировать**.")
    st.stop()

# ── Pull from state ──────────────────────────────────────────────────────────
raw_text = st.session_state["raw_text"]
lang = st.session_state["lang"]
tokens = st.session_state["tokens"]
pos_tags = st.session_state["pos_tags"]
freq: Counter = st.session_state["freq"]

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Частотный анализ",
    "🏷️ Части речи",
    "🔍 Поиск слов",
    "✂️ Очистка текста",
    "⚖️ Сравнение текстов",
])

# ════════════════════════════════════════════════════════════════════════════
# Вкладка 1 — Частотный анализ
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    top_n = st.slider("Топ N слов", 10, min(100, len(freq)), min(30, len(freq)), key="top_n")
    top_items = freq.most_common(top_n)

    col_a, col_b = st.columns([3, 2])

    with col_a:
        st.markdown('<div class="section-title">Частотный график</div>', unsafe_allow_html=True)
        fig_bar = freq_bar(top_items)
        st.plotly_chart(fig_bar, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "⬇ PNG графика",
                data=fig_to_png_bytes(fig_bar),
                file_name="freq_bar.png",
                mime="image/png",
            )

    with col_b:
        st.markdown('<div class="section-title">Таблица частот</div>', unsafe_allow_html=True)
        df_freq = pd.DataFrame(top_items, columns=["Слово", "Частота"])
        df_freq.index = df_freq.index + 1
        st.dataframe(df_freq, use_container_width=True, height=380)
        st.download_button(
            "⬇ CSV таблицы",
            data=df_to_csv_bytes(df_freq),
            file_name="frequency.csv",
            mime="text/csv",
        )

    st.markdown("---")
    st.markdown('<div class="section-title">Облако слов</div>', unsafe_allow_html=True)
    if st.button("Сгенерировать облако слов"):
        with st.spinner("Рисую..."):
            wc_img = wordcloud_img(dict(top_items), lang)
        st.image(wc_img, use_container_width=True)
        st.download_button(
            "⬇ PNG облака",
            data=pil_to_png_bytes(wc_img),
            file_name="wordcloud.png",
            mime="image/png",
        )

# ════════════════════════════════════════════════════════════════════════════
# Вкладка 2 — Части речи
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    if not pos_tags:
        st.warning("Нет данных. Запустите анализ.")
    else:
        pos_counts: dict[str, int] = {}
        for t in pos_tags:
            label = t["pos_label"]
            pos_counts[label] = pos_counts.get(label, 0) + 1

        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(pos_pie(pos_counts), use_container_width=True)
        with col_b:
            st.plotly_chart(pos_bar(pos_counts), use_container_width=True)

        st.markdown("---")
        st.markdown('<div class="section-title">Фильтр по части речи</div>', unsafe_allow_html=True)

        all_labels = sorted(pos_counts.keys(), key=lambda x: -pos_counts[x])
        selected_pos = st.selectbox("Выберите часть речи", ["Все"] + all_labels)

        df_pos = pd.DataFrame(pos_tags)[["word", "lemma", "pos", "pos_label"]]
        df_pos.columns = ["Слово", "Лемма", "POS", "Часть речи"]

        # Aggregate by word
        df_agg = (
            df_pos.groupby(["Слово", "Лемма", "POS", "Часть речи"])
            .size()
            .reset_index(name="Частота")
            .sort_values("Частота", ascending=False)
        )

        if selected_pos != "Все":
            df_agg = df_agg[df_agg["Часть речи"] == selected_pos]

        st.dataframe(df_agg, use_container_width=True, height=350)

        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "⬇ CSV",
                data=df_to_csv_bytes(df_agg),
                file_name="pos_tags.csv",
                mime="text/csv",
            )
        with c2:
            st.download_button(
                "⬇ Excel",
                data=df_to_excel_bytes(df_agg, "Части речи"),
                file_name="pos_tags.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

# ════════════════════════════════════════════════════════════════════════════
# Вкладка 3 — Поиск слов (KWIC)
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">Конкордансный поиск (KWIC)</div>',
                unsafe_allow_html=True)

    col_q, col_w, col_r = st.columns([3, 1, 1])
    with col_q:
        query = st.text_input("Поисковый запрос", placeholder="Введите слово или регулярное выражение...")
    with col_w:
        window = st.number_input("Контекст (слов)", min_value=2, max_value=15, value=5)
    with col_r:
        use_regex = st.checkbox("Regex")

    if query:
        results = kwic_search(raw_text, query, window=int(window), use_regex=use_regex)
        st.markdown(f"**Найдено вхождений:** {len(results)}")

        if results:
            kwic_html = ""
            for r in results:
                left = re.sub(r"&", "&amp;", r["left"])
                match = re.sub(r"&", "&amp;", r["match"])
                right = re.sub(r"&", "&amp;", r["right"])
                kwic_html += (
                    f'<div class="kwic-context">'
                    f'{left} <span class="kwic-match">{match}</span> {right}'
                    f'</div>'
                )
            st.markdown(kwic_html, unsafe_allow_html=True)

            df_kwic = pd.DataFrame(results)[["position", "left", "match", "right"]]
            df_kwic.columns = ["Позиция", "Левый контекст", "Совпадение", "Правый контекст"]

            st.download_button(
                "⬇ Скачать контексты CSV",
                data=df_to_csv_bytes(df_kwic),
                file_name="kwic_results.csv",
                mime="text/csv",
            )
        else:
            st.info("Совпадений не найдено.")

# ════════════════════════════════════════════════════════════════════════════
# Вкладка 4 — Очистка текста
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-title">Базовые параметры</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        opt_lower = st.checkbox("Нижний регистр", value=True)
        opt_punct = st.checkbox("Удалить пунктуацию", value=True)
        opt_numbers = st.checkbox("Удалить числа")
    with col2:
        opt_stopwords = st.checkbox("Удалить стандартные стоп-слова")
        opt_lemma = st.checkbox("Лемматизировать")

    st.markdown('<div class="section-title" style="margin-top:1rem">Удалить по части речи</div>',
                unsafe_allow_html=True)

    # POS options with friendly labels — ordered by how often you'd want to remove them
    _POS_OPTIONS = {
        "PART":  "Частицы (не, же, бы, ли…)",
        "ADP":   "Предлоги (в, на, с, из…)",
        "CCONJ": "Сочинительные союзы (и, но, а…)",
        "SCONJ": "Подчинительные союзы (что, если, когда…)",
        "PRON":  "Местоимения (он, она, это…)",
        "DET":   "Детерминативы (весь, каждый…)",
        "AUX":   "Вспомогательные глаголы (быть, стать…)",
        "INTJ":  "Междометия (ой, ах, эй…)",
        "NUM":   "Числительные (один, два, первый…)",
        "PUNCT": "Пунктуация (., !, ?…)",
        "SYM":   "Символы (%, $, №…)",
    }

    # Only show POS that actually exist in the current text
    present_pos = {t["pos"] for t in pos_tags} if pos_tags else set()
    available_pos = {k: v for k, v in _POS_OPTIONS.items() if k in present_pos}

    selected_remove_pos = st.multiselect(
        "Выбранные части речи будут полностью удалены из текста",
        options=list(available_pos.keys()),
        format_func=lambda k: available_pos[k],
        default=[],
        key="remove_pos_select",
    )

    st.markdown('<div class="section-title" style="margin-top:1rem">Свои стоп-слова</div>',
                unsafe_allow_html=True)
    custom_sw_raw = st.text_area(
        "Слова через запятую (регистр не важен)",
        placeholder="например: очень, однако, просто, именно",
        height=80,
        key="custom_sw",
    )

    if st.button("Применить очистку"):
        # Build extra exclusion set from POS selection
        pos_words: set[str] = set()
        if selected_remove_pos and pos_tags:
            pos_set = set(selected_remove_pos)
            for t in pos_tags:
                if t["pos"] in pos_set:
                    pos_words.add(t["word"])
                    pos_words.add(t["lemma"])

        # Parse user-defined stop words
        user_words: set[str] = {
            w.strip().lower() for w in custom_sw_raw.split(",") if w.strip()
        }

        extra_sw = pos_words | user_words

        with st.spinner("Очищаю..."):
            cleaned = clean_text(
                raw_text,
                lang,
                remove_stopwords=opt_stopwords,
                remove_punct=opt_punct,
                remove_numbers=opt_numbers,
                lowercase=opt_lower,
                lemmatize=opt_lemma,
                extra_stopwords=extra_sw,
            )

        col_orig, col_clean = st.columns(2)
        with col_orig:
            st.markdown('<div class="section-title">Оригинал</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="diff-original">{raw_text[:3000]}{"…" if len(raw_text) > 3000 else ""}</div>',
                unsafe_allow_html=True,
            )
            st.caption(f"{len(raw_text)} символов")

        with col_clean:
            st.markdown('<div class="section-title">Очищенный</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="diff-clean">{cleaned[:3000]}{"…" if len(cleaned) > 3000 else ""}</div>',
                unsafe_allow_html=True,
            )
            st.caption(f"{len(cleaned)} символов")

        st.download_button(
            "⬇ Скачать очищенный текст",
            data=text_to_bytes(cleaned),
            file_name="cleaned_text.txt",
            mime="text/plain",
        )

# ════════════════════════════════════════════════════════════════════════════
# Вкладка 5 — Сравнение текстов
# ════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-title">Сравнение оригинала и перевода</div>', unsafe_allow_html=True)

    st.markdown("""
<div class="glass-card" style="font-size:0.9rem; line-height:1.8; margin-bottom:1.2rem">
<strong>Кросс-язычное сравнение</strong> (оригинал ↔ перевод, в т.ч. русский ↔ английский):<br>
• <strong>Семантическое сходство</strong> — сегменты кодируются кросс-язычной моделью
  <em>LaBSE</em>; косинусная близость держит смысл через языки (reference-free).<br>
• <strong>Выравнивание предложений</strong> — монотонный DP по матрице сходств показывает,
  какому предложению перевода соответствует предложение оригинала.<br>
• <strong>Структурные метрики</strong> — TTR, MATTR, длина предложения/слова, доля служебных
  слов, синтаксическая сложность; считаются отдельно и сравниваются на графике.<br>
• <strong>Пословное выравнивание</strong> (<em>SimAlign</em>) — какое слово оригинала какому
  слову перевода соответствует.
</div>
""", unsafe_allow_html=True)

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        lbl1 = st.text_input("Название Текст 1", value="Оригинал", key="lbl1")
        st.text_area(
            "Текст 1 (оригинал, из сайдбара)",
            value=raw_text[:500] + ("…" if len(raw_text) > 500 else ""),
            height=160,
            disabled=True,
            key="t1_prev",
        )

    with col_t2:
        lbl2 = st.text_input("Название Текст 2", value="Перевод", key="lbl2")
        text2_input = st.text_area(
            "Текст 2 (перевод)",
            height=160,
            placeholder="Вставьте перевод здесь...",
            key="t2_area",
        )
        uploaded2 = st.file_uploader("Или загрузите файл 2", type=["txt", "csv"], key="f2")
        if uploaded2:
            text2_input = read_uploaded_file(uploaded2)

    if st.button("Сравнить тексты"):
        if not raw_text.strip():
            st.error("Сначала введите и проанализируйте оригинал в сайдбаре.")
        elif not text2_input.strip():
            st.error("Введите Текст 2 (перевод).")
        else:
            lang2 = detect_lang(text2_input)
            with st.spinner("LaBSE-эмбеддинги, выравнивание предложений и метрики…"):
                res = _run_comparison(raw_text.strip(), lang, text2_input.strip(), lang2)
            st.session_state["cmp_result"] = {
                **res,
                "lbl1": lbl1, "lbl2": lbl2,
                "lang1": lang, "lang2": lang2,
                "text1": raw_text.strip(), "text2": text2_input.strip(),
            }

    res = st.session_state.get("cmp_result")
    if res:
        lbl1, lbl2 = res["lbl1"], res["lbl2"]
        lang1, lang2 = res["lang1"], res["lang2"]
        sents1, sents2, pairs = res["sents1"], res["sents2"], res["pairs"]

        _lang_name = {"ru": "русский", "en": "английский"}
        st.caption(
            f"Язык оригинала: **{_lang_name.get(lang1, lang1)}** ({len(sents1)} предл.) · "
            f"язык перевода: **{_lang_name.get(lang2, lang2)}** ({len(sents2)} предл.)"
        )

        # ── A. Семантическое сходство ────────────────────────────────────────
        st.markdown('<div class="section-title">A. Семантическое сходство</div>',
                    unsafe_allow_html=True)

        aligned = [p for p in pairs if p["orig_idx"] and p["trans_idx"]]
        weak = [p for p in aligned if p["score"] < 0.6]
        skipped = [p for p in pairs if not p["orig_idx"] or not p["trans_idx"]]

        mc1, mc2, mc3 = st.columns(3)
        for col, label, val in [
            (mc1, "Общее сходство", f"{res['doc_sim']:.2%}"),
            (mc2, "Слабых сегментов (<0.6)", len(weak)),
            (mc3, "Пропусков / вставок", len(skipped)),
        ]:
            col.markdown(
                f'<div class="metric-card"><div class="value">{val}</div>'
                f'<div class="label">{label}</div></div>',
                unsafe_allow_html=True,
            )

        if len(sents1) <= 40 and len(sents2) <= 40:
            st.plotly_chart(
                alignment_heatmap(res["sim"], sents1, sents2),
                use_container_width=True,
            )
        else:
            st.caption("Тепловая карта скрыта: слишком много предложений (>40).")

        if aligned:
            st.plotly_chart(segment_similarity_bar(pairs), use_container_width=True)

        # Таблица выровненных пар
        rows = []
        for p in pairs:
            o = " ".join(sents1[i] for i in p["orig_idx"]) if p["orig_idx"] else "— (пропуск)"
            t = " ".join(sents2[j] for j in p["trans_idx"]) if p["trans_idx"] else "— (вставка)"
            rows.append({
                f"{lbl1}": o,
                f"{lbl2}": t,
                "Сходство": p["score"] if p["orig_idx"] and p["trans_idx"] else None,
            })
        df_align = pd.DataFrame(rows)
        st.dataframe(df_align, use_container_width=True, height=320)

        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "⬇ CSV выравнивания",
                data=df_to_csv_bytes(df_align),
                file_name="alignment.csv",
                mime="text/csv",
            )
        with c2:
            st.download_button(
                "⬇ Excel выравнивания",
                data=df_to_excel_bytes(df_align, "Выравнивание"),
                file_name="alignment.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

        # ── B. Структурные метрики ───────────────────────────────────────────
        st.markdown('<div class="section-title">B. Структурные метрики</div>',
                    unsafe_allow_html=True)

        m1, m2 = res["metrics1"], res["metrics2"]
        df_metrics = pd.DataFrame({
            "Метрика": [METRIC_LABELS[k] for k in METRIC_LABELS],
            lbl1: [m1.get(k, 0) for k in METRIC_LABELS],
            lbl2: [m2.get(k, 0) for k in METRIC_LABELS],
        })
        df_metrics["Разница"] = (df_metrics[lbl1] - df_metrics[lbl2]).round(4)
        st.dataframe(df_metrics, use_container_width=True, height=300)

        st.plotly_chart(
            metrics_diff_chart(m1, m2, METRIC_LABELS, lbl1, lbl2),
            use_container_width=True,
        )

        # ── C. Пословное выравнивание ────────────────────────────────────────
        st.markdown('<div class="section-title">C. Пословное выравнивание (SimAlign)</div>',
                    unsafe_allow_html=True)

        if not aligned:
            st.caption("Нет однозначно выровненных пар предложений для пословного анализа.")
        else:
            options = {
                f"О{p['orig_idx'][0] + 1} ↔ П{p['trans_idx'][0] + 1}  ·  "
                f"{sents1[p['orig_idx'][0]][:50]}…": p
                for p in aligned
            }
            choice = st.selectbox("Пара предложений", list(options.keys()), key="wa_pair")
            p = options[choice]
            src_sent = " ".join(sents1[i] for i in p["orig_idx"])
            tgt_sent = " ".join(sents2[j] for j in p["trans_idx"])

            with st.spinner("Выравниваю слова…"):
                src_tokens, tgt_tokens, aligns = _run_word_align(
                    src_sent, lang1, tgt_sent, lang2
                )

            if not aligns:
                st.caption("Не удалось выровнять слова в этой паре.")
            else:
                st.plotly_chart(
                    word_alignment_plot(src_tokens, tgt_tokens, aligns),
                    use_container_width=True,
                )
                df_wa = pd.DataFrame({
                    lbl1: [src_tokens[i] for i, _ in aligns],
                    lbl2: [tgt_tokens[j] for _, j in aligns],
                })
                st.dataframe(df_wa, use_container_width=True, height=260)
