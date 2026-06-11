"""Visualization utilities: Plotly charts + WordCloud."""

from __future__ import annotations

from collections import Counter
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
from wordcloud import WordCloud

_ORANGE = "#F4631E"
_AMBER = "#FFB347"
_PALETTE = [
    "#F4631E", "#FFB347", "#FF8C42", "#FFC97A", "#E85D04",
    "#FF6B35", "#FFD166", "#F77F00", "#FCBF49", "#EAE2B7",
]
_FONT_FAMILY = "Inter, Segoe UI, system-ui, sans-serif"

_LAYOUT_BASE = dict(
    font_family=_FONT_FAMILY,
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=20, r=20, t=40, b=20),
)


def freq_bar(freq_items: list[tuple[str, int]], title: str = "Топ слов") -> go.Figure:
    words, counts = zip(*freq_items) if freq_items else ([], [])
    fig = go.Figure(go.Bar(
        x=list(counts)[::-1],
        y=list(words)[::-1],
        orientation="h",
        marker=dict(
            color=list(counts)[::-1],
            colorscale=[[0, _AMBER], [1, _ORANGE]],
            showscale=False,
        ),
        hovertemplate="%{y}: %{x} раз<extra></extra>",
    ))
    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(text=title, font_size=15, font_color=_ORANGE),
        xaxis_title="Частота",
        yaxis_title="",
        height=max(350, len(words) * 26),
        yaxis=dict(tickfont_size=12),
    )
    return fig


def pos_pie(pos_counts: dict[str, int]) -> go.Figure:
    labels = list(pos_counts.keys())
    values = list(pos_counts.values())
    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.42,
        marker_colors=_PALETTE[:len(labels)],
        textinfo="label+percent",
        hovertemplate="%{label}: %{value} токенов (%{percent})<extra></extra>",
    ))
    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(text="Распределение частей речи", font_size=15, font_color=_ORANGE),
        showlegend=False,
        height=400,
    )
    return fig


def pos_bar(pos_counts: dict[str, int]) -> go.Figure:
    items = sorted(pos_counts.items(), key=lambda x: -x[1])
    labels, values = zip(*items) if items else ([], [])
    fig = go.Figure(go.Bar(
        x=list(labels),
        y=list(values),
        marker_color=_PALETTE[:len(labels)],
        hovertemplate="%{x}: %{y}<extra></extra>",
    ))
    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(text="Частоты частей речи", font_size=15, font_color=_ORANGE),
        xaxis_title="Часть речи",
        yaxis_title="Количество",
        height=350,
    )
    return fig


def comparison_chart(
    freq1: Counter,
    freq2: Counter,
    label1: str = "Текст 1",
    label2: str = "Текст 2",
    top_n: int = 25,
) -> go.Figure:
    all_words = list({w for w, _ in freq1.most_common(top_n)} |
                     {w for w, _ in freq2.most_common(top_n)})
    all_words = sorted(all_words, key=lambda w: -(freq1.get(w, 0) + freq2.get(w, 0)))[:top_n]

    fig = go.Figure([
        go.Bar(name=label1, x=all_words,
               y=[freq1.get(w, 0) for w in all_words],
               marker_color=_ORANGE),
        go.Bar(name=label2, x=all_words,
               y=[freq2.get(w, 0) for w in all_words],
               marker_color=_AMBER),
    ])
    fig.update_layout(
        **_LAYOUT_BASE,
        barmode="group",
        title=dict(text="Сравнение частот", font_size=15, font_color=_ORANGE),
        xaxis_tickangle=-40,
        height=420,
        legend=dict(orientation="h", y=1.08),
    )
    return fig


def alignment_heatmap(
    sim_matrix,
    orig_labels: list[str],
    trans_labels: list[str],
) -> go.Figure:
    """Тепловая карта косинусных сходств предложений оригинала и перевода."""
    fig = go.Figure(go.Heatmap(
        z=sim_matrix,
        x=[f"П{j + 1}" for j in range(len(trans_labels))],
        y=[f"О{i + 1}" for i in range(len(orig_labels))],
        colorscale=[[0, "#FFF3E6"], [0.5, _AMBER], [1, _ORANGE]],
        zmin=0, zmax=1,
        colorbar=dict(title="cos"),
        hovertemplate="Оригинал %{y} ↔ Перевод %{x}<br>сходство: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(text="Матрица семантического сходства предложений",
                   font_size=15, font_color=_ORANGE),
        xaxis_title="Перевод",
        yaxis_title="Оригинал",
        yaxis=dict(autorange="reversed"),
        height=max(360, len(orig_labels) * 30),
    )
    return fig


def segment_similarity_bar(pairs: list[dict], threshold: float = 0.6) -> go.Figure:
    """Сходство по выровненным сегментам; слабые (< threshold) — красным."""
    labelled = [p for p in pairs if p["orig_idx"] and p["trans_idx"]]
    xs = [f"О{p['orig_idx'][0] + 1}" for p in labelled]
    ys = [p["score"] for p in labelled]
    colors = ["#E63946" if s < threshold else _ORANGE for s in ys]

    fig = go.Figure(go.Bar(
        x=xs, y=ys, marker_color=colors,
        hovertemplate="%{x}: %{y:.3f}<extra></extra>",
    ))
    fig.add_hline(y=threshold, line_dash="dash", line_color="#E63946",
                  annotation_text=f"порог {threshold}", annotation_position="top left")
    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(text="Семантическое сходство по сегментам",
                   font_size=15, font_color=_ORANGE),
        xaxis_title="Сегмент оригинала",
        yaxis_title="Косинусное сходство",
        yaxis=dict(range=[0, 1]),
        height=380,
    )
    return fig


def metrics_diff_chart(
    metrics1: dict,
    metrics2: dict,
    labels: dict[str, str],
    label1: str = "Оригинал",
    label2: str = "Перевод",
) -> go.Figure:
    """Радар нормированных структурных метрик двух текстов.

    Каждая метрика нормируется на максимум из двух значений → масштаб [0, 1],
    чтобы разнокалиберные показатели легли на одни оси.
    """
    keys = list(labels.keys())
    names = [labels[k] for k in keys]

    def norm(metrics):
        return [
            (metrics.get(k, 0) / max(metrics1.get(k, 0), metrics2.get(k, 0)))
            if max(metrics1.get(k, 0), metrics2.get(k, 0)) > 0 else 0
            for k in keys
        ]

    fig = go.Figure()
    for name, metrics, color in [
        (label1, metrics1, _ORANGE),
        (label2, metrics2, _AMBER),
    ]:
        vals = norm(metrics)
        fig.add_trace(go.Scatterpolar(
            r=vals + vals[:1],
            theta=names + names[:1],
            fill="toself",
            name=name,
            line_color=color,
            hovertemplate="%{theta}: %{r:.2f} (норм.)<extra></extra>",
        ))
    fig.update_layout(
        font_family=_FONT_FAMILY,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=80, r=80, t=70, b=70),
        title=dict(text="Структурные метрики (нормировано)",
                   font_size=15, font_color=_ORANGE,
                   x=0.5, xanchor="center", y=0.97, yanchor="top"),
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        legend=dict(orientation="h", yanchor="top", y=-0.05,
                    xanchor="center", x=0.5),
        height=520,
    )
    return fig


def word_alignment_plot(
    src_tokens: list[str],
    tgt_tokens: list[str],
    aligns: list[tuple[int, int]],
) -> go.Figure:
    """Двудольная диаграмма: слова оригинала слева, перевода справа, связи между ними."""
    fig = go.Figure()

    n_src, n_tgt = len(src_tokens), len(tgt_tokens)
    span = max(n_src, n_tgt, 1)
    # Вертикальные позиции (сверху вниз).
    src_y = [span - i * span / max(n_src, 1) for i in range(n_src)]
    tgt_y = [span - j * span / max(n_tgt, 1) for j in range(n_tgt)]

    for i, j in aligns:
        if i < n_src and j < n_tgt:
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[src_y[i], tgt_y[j]],
                mode="lines",
                line=dict(color=_AMBER, width=1.5),
                hoverinfo="skip",
                showlegend=False,
            ))

    fig.add_trace(go.Scatter(
        x=[0] * n_src, y=src_y, mode="markers+text",
        text=src_tokens, textposition="middle left",
        marker=dict(color=_ORANGE, size=9),
        hoverinfo="text", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=[1] * n_tgt, y=tgt_y, mode="markers+text",
        text=tgt_tokens, textposition="middle right",
        marker=dict(color=_ORANGE, size=9),
        hoverinfo="text", showlegend=False,
    ))
    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(text="Пословное выравнивание (оригинал ↔ перевод)",
                   font_size=15, font_color=_ORANGE),
        xaxis=dict(visible=False, range=[-0.5, 1.5]),
        yaxis=dict(visible=False),
        height=max(320, span * 26),
    )
    return fig


def wordcloud_img(freq_dict: dict[str, int], lang: str = "ru") -> Image.Image:
    if lang == "ru":
        try:
            import os
            font_candidates = [
                "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                "/Library/Fonts/Arial Unicode.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ]
            font_path = next((p for p in font_candidates if os.path.exists(p)), None)
        except Exception:
            font_path = None
    else:
        font_path = None

    wc_kwargs = dict(
        width=900,
        height=500,
        background_color="white",
        max_words=200,
        colormap="YlOrRd",
        prefer_horizontal=0.85,
        min_font_size=10,
    )
    if font_path:
        wc_kwargs["font_path"] = font_path

    wc = WordCloud(**wc_kwargs)
    wc.generate_from_frequencies(freq_dict)

    fig, ax = plt.subplots(figsize=(12, 6), facecolor="white")
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout(pad=0)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def fig_to_png_bytes(fig: go.Figure) -> bytes:
    return fig.to_image(format="png", scale=2)
