# Заметки по разработке TextLens

> Файл для подготовки отчёта по практике. Фиксирует принятые решения, обоснования, проблемы и пути их устранения.

---

## 1. Постановка задачи

Разработать интерактивный веб-инструмент для анализа текста в рамках учебной практики. Требования:

- Поддержка русского и английского языков
- NLP-функции: токенизация, частотный анализ, морфологический разбор, лемматизация, поиск с контекстом
- Визуализация результатов (графики, облако слов)
- Экспорт данных (CSV, Excel, PNG)
- Красивый UI (light theme, glass morphism, оранжевые акценты)
- Документация: README для пользователя, INSTRUCTIONS с описанием методов

---

## 2. Выбор технологического стека

### 2.1 UI-фреймворк — Streamlit

**Рассматривались:** Flask + Jinja2, FastAPI + React, Streamlit.

**Выбор: Streamlit.**

Обоснование:
- Минимальный boilerplate: одностраничное приложение пишется за часы, не дни
- Встроенные виджеты (`st.slider`, `st.dataframe`, `st.file_uploader`) без JavaScript
- `st.session_state` решает проблему персистентности между перерендерами
- `@st.cache_data` — нативное кеширование тяжёлых NLP-операций
- `st.markdown(unsafe_allow_html=True)` позволяет инжектировать произвольный CSS

Flask потребовал бы написание JS/HTML-шаблонов, сессионного слоя и отдельного API — избыточно для учебного проекта.

### 2.2 NLP для русского языка — Natasha + pymorphy2

**Рассматривались:** NLTK (слабая поддержка RU), MyStem (требует бинарник), Natasha, stanza.

**Выбор: Natasha + pymorphy2.**

Обоснование:
- `natasha` — лучшая open-source библиотека для русского NLP: нейросетевой теггер (`NewsMorphTagger`) на базе `navec` embeddings, точность ~98% на новостных текстах
- `MorphVocab` + `pymorphy2` обеспечивает лемматизацию (нормальная форма слова)
- Поддерживает Universal Dependencies (UD) tagset — совместим со стандартами лингвистической разметки
- Чистый Python-пакет, не требует внешних бинарников или Docker

Альтернатива stanza отличается более высоким потреблением памяти и требует загрузки отдельных весов модели.

### 2.3 NLP для английского языка — spaCy

**Выбор: spaCy `en_core_web_sm`.**

Обоснование:
- Отраслевой стандарт для English NLP в production
- Модель `en_core_web_sm` компактна (~12 MB) и покрывает tokenization, POS, lemmatization
- Тот же UD tagset, что и у Natasha → единый код обработки
- Встроенный список стоп-слов (`spacy.lang.en.stop_words.STOP_WORDS`)

### 2.4 Визуализация — Plotly + WordCloud

**Выбор: Plotly + wordcloud + matplotlib.**

Plotly выбран вместо matplotlib для основных графиков из-за:
- Интерактивности (hover, zoom, pan) прямо в браузере без дополнительного JS
- Нативной интеграции с Streamlit через `st.plotly_chart`
- Экспорта PNG через `fig.to_image()` (kaleido backend)

`wordcloud` используется для облака слов (нет интерактивного аналога), рендеринг через matplotlib в байтовый буфер.

### 2.5 Экспорт — pandas + openpyxl

`pandas` центральная структура для табличных данных — передаётся в `st.dataframe` и сериализуется в CSV/Excel.
`openpyxl` — движок для `.xlsx` (поддерживает кириллицу и форматирование ячеек).
CSV сохраняется с BOM (`encoding="utf-8-sig"`) для корректного открытия в Microsoft Excel на Windows.

### 2.6 Кросс-язычное сравнение — LaBSE + SimAlign

Старая вкладка сравнения была чисто лексической (пересечение слов, Jaccard). Для пары
русский ↔ английский это бессмысленно: общих слов нет, Jaccard ≈ 0. Потребовалось перейти на методы,
работающие **через языки**.

**Семантика — LaBSE** (`sentence-transformers/LaBSE`).

Рассматривались: `paraphrase-multilingual-mpnet-base-v2`, LaBSE.
Выбор — **LaBSE**: обучена непосредственно на параллельных корпусах (bitext) 109 языков и кодирует
предложения разных языков в общее пространство — лучший выбор для выравнивания оригинал↔перевод.
mpnet легче и быстрее, но чуть слабее именно на bitext-задаче.

**Выравнивание слов — SimAlign**, а не fast_align / eflomal.

fast_align и eflomal требуют компиляции C++ и статистического обучения на большом параллельном
корпусе — на одной паре текстов работают плохо и трудно встраиваются в Streamlit-приложение.
**SimAlign** ставится через pip, использует контекстные эмбеддинги multilingual BERT и не требует
ни обучения, ни параллельного корпуса — современная и практичная замена.

**Выравнивание предложений — собственный монотонный DP** по матрице эмбеддингов (vecalign-подобная
идея) вместо внешних hunalign/Bleualign/vecalign: не тянет бинарников и скриптов, операции 1-1, 1-0,
0-1, 1-2, 2-1 покрывают типичные расхождения перевода.

**Ленивая загрузка и вес.** torch + LaBSE (~1.8 ГБ) + multilingual BERT (~0.7 ГБ) — тяжёлые. Модели
грузятся синглтонами при первом сравнении (как `_get_spacy()`), функции сравнения обёрнуты
`@st.cache_data`. Рассчитано на локальный запуск; для Streamlit Cloud вес может упереться в лимиты.

---

## 3. Архитектура приложения

### 3.1 Разделение слоёв

```
app.py              — UI + state management
utils/nlp.py        — NLP-логика (без импортов Streamlit)
utils/viz.py        — построение графиков (без импортов Streamlit)
utils/io_helpers.py — загрузка файлов, сериализация данных
utils/__init__.py   — патчи совместимости (применяются первыми)
```

Принцип: `utils/` — чистый Python без зависимости от Streamlit. Это упрощает юнит-тестирование и потенциальный перенос логики в другой UI-фреймворк.

### 3.2 Управление состоянием

Streamlit перезапускает весь скрипт при каждом взаимодействии пользователя. Это требует явного управления состоянием.

**Решение: `st.session_state`** — словарь, сохраняемый между перерендерами в рамках одной сессии браузера.

Ключи состояния:

| Ключ | Тип | Описание |
|------|-----|----------|
| `raw_text` | `str` | Исходный текст |
| `lang` | `"ru"/"en"` | Определённый язык |
| `tokens` | `list[str]` | Токены в нижнем регистре |
| `pos_tags` | `list[dict]` | Слово + лемма + POS |
| `freq` | `Counter` | Топ-200 слов |
| `analyzed` | `bool` | Флаг завершения анализа |
| `lang2` | `"ru"/"en"` | Язык второго текста (перевода) |
| `cmp_result` | `dict` | Результат сравнения: предложения, матрица сходств, выровненные пары, метрики обоих текстов (хранится, чтобы пережить перерендеры при выборе пары предложений) |

### 3.3 Кеширование NLP

```python
@st.cache_data(show_spinner=False)
def _run_nlp(text: str, lang: str):
    tokens = tokenize(text, lang)
    pos_tags = get_pos_tags(text, lang)
    freq = Counter(dict(get_frequency(tokens, n=200)))
    return tokens, pos_tags, freq
```

`@st.cache_data` хранит результат по хешу аргументов. NLP-пайплайн (особенно `NewsMorphTagger`) занимает ~1–5 сек на больших текстах — без кеша каждое движение слайдера вызывало бы повторный разбор.

---

## 4. NLP-методы: детали реализации

### 4.1 Токенизация

**RU:** `re.findall(r"[А-Яа-яёЁA-Za-z\-]+", text)` после сегментации через `natasha.Segmenter`.
Регулярное выражение намеренно включает дефис для обработки дефисных слов (например, «из-за», «всё-таки»).
Фильтр `len(t) > 1` убирает одиночные буквы-предлоги, которые шумят в частотной статистике.

**EN:** `spaCy doc`, фильтр `token.is_alpha and len(token.text) > 1`.
spaCy обрабатывает клитики (it's → [it, 's]) и аббревиатуры как единые токены.

### 4.2 Морфологический анализ (POS-теггинг)

Оба языка возвращают теги в стандарте **Universal Dependencies (UD)**:

| Тег | Значение |
|-----|----------|
| NOUN | Существительное |
| VERB | Глагол |
| ADJ | Прилагательное |
| ADV | Наречие |
| PROPN | Имя собственное |
| PRON | Местоимение |
| ADP | Предлог |
| CCONJ/SCONJ | Союзы |
| PART | Частица |
| NUM | Числительное |
| PUNCT | Пунктуация |

**RU:** `NewsMorphTagger` — нейросетевой теггер на базе `NewsEmbedding` (векторные представления слов из новостного корпуса). Точность на новостных текстах ~98%, на разговорных ~93%.

**EN:** spaCy использует convolutional neural network (CNN) + transition-based parser. Точность на Penn Treebank ~97%.

### 4.3 Лемматизация

**RU:** `token.lemmatize(MorphVocab)` — нормализует словоформу:
- Существительные → именительный падеж, единственное число
- Глаголы → инфинитив
- Прилагательные → именительный падеж, единственное число, мужской род

**EN:** `token.lemma_` из spaCy — использует правила + WordNet lookup.

### 4.4 Частотный анализ

`collections.Counter` — O(n) по времени и памяти. Хранит топ-200 слов в `session_state`, что покрывает все практические нужды визуализации без лишней памяти.

**TTR (Type-Token Ratio):** `|V| / N`, где `|V|` — уникальные леммы, `N` — общий счёт токенов.
- Значение ~1.0 → каждое слово уникально (например, список терминов)
- Значение ~0.1–0.3 → высокая повторяемость (новостные тексты, разговорная речь)

### 4.5 KWIC (Key Word In Context)

Алгоритм конкордансного поиска:
1. Разбить текст на пробельно-разделённые единицы (сохраняя пунктуацию для читаемости)
2. Пройти по всем позициям, где токен совпадает с запросом
3. Извлечь окно `[i-window … i … i+window]`
4. Вернуть список `{position, left, match, right}`

Поддержка регулярных выражений: если пользователь включил флаг regex, запрос компилируется через `re.compile(query, re.IGNORECASE)`. Это позволяет искать словоформы (например, `город.*` найдёт «город», «города», «городов»).

### 4.6 Очистка текста

Порядок применения операций важен:
1. `lowercase` — первым, чтобы стоп-слова сравнивались корректно
2. `remove_numbers` — до пунктуации, чтобы «3.14» убралось целиком
3. `remove_punct` — regex `[^\w\s\-]`
4. `lemmatize` + `remove_stopwords` — последними, после приведения к нижнему регистру

---

## 5. Дизайн-система

### 5.1 Цветовая палитра

| Роль | Цвет | HEX |
|------|------|-----|
| Основной акцент | Оранжевый | `#F4631E` |
| Hover / градиент | Amber | `#FFB347` |
| Фон страницы | Тёплый белый | `#FAFAF8` |
| Вторичный фон | Светло-бежевый | `#F0EDE8` |
| Текст | Почти чёрный | `#1A1A1A` |
| Подписи | Серый | `#6B6B6B` |

### 5.2 Glass Morphism

Техника создаёт эффект «матового стекла» поверх фона:
```css
.glass-card {
    background: rgba(255, 255, 255, 0.65);    /* полупрозрачный белый */
    backdrop-filter: blur(14px);               /* размытие фона */
    border: 1px solid rgba(255, 255, 255, 0.4); /* белая обводка */
    box-shadow: 0 8px 32px rgba(244, 99, 30, 0.08); /* оранжевая тень */
    border-radius: 16px;
}
```

`backdrop-filter: blur()` работает только если у родительского элемента нет `overflow: hidden`. В Streamlit это иногда требует дополнительных CSS-оверрайдов.

### 5.3 Инжекция CSS в Streamlit

Streamlit не предоставляет официального CSS API. Используется:
```python
st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)
```

Это официально поддерживаемый паттерн, хотя и помечен как `unsafe`. Безопасен при использовании только собственного CSS из локального файла.

---

## 6. Проблемы совместимости и их решения

### 6.1 Проблема: pymorphy2 несовместим с Python 3.14

**Симптом 1:** `ModuleNotFoundError: No module named 'pkg_resources'`
**Причина:** `pkg_resources` входил в состав `setuptools`, который исключён из стандартной поставки Python 3.14. `pymorphy2` использует его для обнаружения словарного пакета через entry points.

**Симптом 2:** `AttributeError: module 'inspect' has no attribute 'getargspec'`
**Причина:** `inspect.getargspec` устарел в Python 3.0 и удалён в Python 3.11. `pymorphy2` (версия 0.9.1, 2019 год) использует его для интроспекции конструкторов.

**Решение:** monkey-patch в `utils/__init__.py`, применяемый до любых NLP-импортов:

```python
# Фикс 1 — inspect.getargspec
import inspect
from collections import namedtuple
if not hasattr(inspect, "getargspec"):
    _ArgSpec = namedtuple("ArgSpec", ["args", "varargs", "keywords", "defaults"])
    inspect.getargspec = lambda f: _ArgSpec(*inspect.getfullargspec(f)[:4])

# Фикс 2 — pkg_resources
import importlib.metadata, types, sys
if "pkg_resources" not in sys.modules:
    class _WorkingSet:
        def iter_entry_points(self, group, name=None):
            eps = importlib.metadata.entry_points(group=group)
            for e in eps:
                if name is None or e.name == name:
                    yield e
    _pkg = types.ModuleType("pkg_resources")
    _pkg.WorkingSet = _WorkingSet
    sys.modules["pkg_resources"] = _pkg
```

**Почему не переписать на pymorphy3:** `natasha.MorphVocab` внутренне создаёт `pymorphy2.MorphAnalyzer()` — это жёсткая зависимость библиотеки, которую нельзя переопределить без форка. Патч — наименее инвазивное решение.

**Почему не использовать старую версию Python:** на машине разработки установлена только Python 3.14. Установка 3.9/3.11 через pyenv решила бы проблему, но не была доступна в текущей среде.

### 6.2 Проблема: spaCy 3.7+ требует Python 3.10+

**Симптом:** `ERROR: No matching distribution found for thinc<8.4.0,>=8.3.12`
**Причина:** зависимость `thinc` (вычислительный бэкенд spaCy) с версии 8.3.10+ требует Python >=3.10.

**Решение:** установить актуальную spaCy напрямую для Python 3.14 через системный pip (не pip3 от Python 3.9):
```bash
pip3 install spacy
python3 -m spacy download en_core_web_sm --system
```

### 6.3 Проблема: несколько Python-интерпретаторов на машине

На машине оказались установлены два интерпретатора:
- `/usr/bin/python3` → Python 3.9.6 (системный macOS)
- `/Library/Frameworks/Python.framework/Versions/3.14/bin/python3` → Python 3.14.5

`streamlit` и другие пакеты были установлены в окружение Python 3.9, а `python3` в терминале указывал на 3.14.

**Решение:** явно использовать полный путь к интерпретатору или `pip3` из нужного окружения. В итоге все пакеты переустановлены под Python 3.14 (тот же, что запускает `streamlit run app.py`).

### 6.4 Проблема: кириллица в облаке слов

**Симптом:** wordcloud отображает кракозябры вместо кириллических символов при использовании шрифта по умолчанию.
**Причина:** шрифт по умолчанию (`DroidSansMono`) не содержит кириллических глифов.

**Решение:** перебор системных шрифтов с поддержкой Unicode в порядке приоритета:
```python
font_candidates = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
font_path = next((p for p in font_candidates if os.path.exists(p)), None)
```
Если ни один не найден — wordcloud работает без `font_path` (с риском нечитаемого текста), вместо падения с ошибкой.

---

## 7. Решения, принятые при проектировании UI

### 7.1 Сайдбар для ввода, вкладки для вывода

Ввод текста вынесен в боковую панель, чтобы он всегда оставался доступен при переключении между вкладками результатов. Это избавляет пользователя от прокрутки вверх.

### 7.2 Кнопка «Анализировать» как явный триггер

Streamlit поддерживает реактивный режим (автозапуск при изменении виджета), но для тяжёлых NLP-операций это неприемлемо: каждый набранный символ вызывал бы полный перезапуск. Явная кнопка — правильный паттерн для дорогих вычислений.

### 7.3 Флаг `analyzed` для защиты от пустого состояния

```python
if not st.session_state["analyzed"]:
    st.info("Введите текст...")
    st.stop()
```

`st.stop()` прерывает рендеринг Streamlit и предотвращает ошибки при обращении к пустым данным в остальных вкладках.

### 7.4 Отображение word cloud по требованию

WordCloud генерируется только при нажатии на отдельную кнопку, а не автоматически. Причина: `wordcloud_img()` занимает ~1–3 сек и использует matplotlib, который не интегрируется с Streamlit напрямую. Явный триггер улучшает воспринимаемую производительность.

### 7.5 Метрики через HTML вместо `st.metric`

```python
st.markdown(
    '<div class="metric-card"><div class="value">42</div>'
    '<div class="label">Общие слова</div></div>',
    unsafe_allow_html=True
)
```

`st.metric` имеет фиксированный стиль, не совместимый с дизайн-системой. Кастомные HTML-карточки дают полный контроль над оформлением.

---

## 8. Обработка входных данных

### 8.1 Детекция языка

```python
cyrillic = sum(1 for c in text if "Ѐ" <= c <= "ӿ")
latin    = sum(1 for c in text if "a" <= c.lower() <= "z")
return "ru" if cyrillic >= latin else "en"
```

Диапазон `U+0400–U+04FF` (Cyrillic block) охватывает весь русский алфавит включая ё/Ё. Сравнение по количеству символов даёт надёжный результат на текстах длиной от ~50 символов.

### 8.2 Загрузка TXT

Перебор кодировок: `UTF-8 → UTF-8-BOM → CP1251 → Latin-1`.
CP1251 необходим для файлов, созданных в Windows-приложениях (Word, Notepad на Windows). Latin-1 — финальный fallback, т.к. он декодирует любой байт без ошибок.

### 8.3 Загрузка CSV

После декодирования файл парсится `pandas.read_csv`. Из текстовых столбцов (dtype == object) выбирается тот, у которого наибольшая **средняя длина строки**:
```python
best = max(text_cols, key=lambda c: df[c].dropna().astype(str).str.len().mean())
```
Эвристика: столбец с длинными строками — почти всегда основной текст, а не ID, категория или дата.

---

## 9. Структура файлов проекта (итог)

```
Практика/
├── app.py                 # Точка входа, UI (≈280 строк)
├── utils/
│   ├── __init__.py        # Патчи Python 3.14 (≈40 строк)
│   ├── nlp.py             # NLP-логика (≈200 строк)
│   ├── viz.py             # Графики (≈130 строк)
│   └── io_helpers.py      # I/O (≈60 строк)
├── styles/
│   └── theme.css          # Стили (≈180 строк)
├── .streamlit/
│   └── config.toml        # Тема и настройки сервера
├── requirements.txt
├── README.md              # Документация пользователя
├── INSTRUCTIONS.md        # Архитектура + методы (для отчёта)
└── DEVNOTES.md            # Этот файл — заметки по разработке
```

---

## 10. Команды для воспроизведения среды

```bash
# Установить зависимости
pip3 install streamlit natasha pymorphy3 spacy plotly wordcloud \
             kaleido pandas openpyxl Pillow matplotlib \
             sentence-transformers simalign scikit-learn

# Скачать модель spaCy
python3 -m spacy download en_core_web_sm --system

# Запустить приложение
cd ~/Практика
streamlit run app.py
```

**Примечание:** `pymorphy3` в `requirements.txt` указан для документирования, но в коде используется `pymorphy2` (через patching). `pymorphy2` устанавливается автоматически как зависимость `natasha`.

---

## 11. Публикация приложения для отчёта

### 11.1 Сравнение вариантов

| Вариант | Сложность | Стоимость | Результат | Подходит для отчёта |
|---------|-----------|-----------|-----------|---------------------|
| Streamlit Community Cloud | Низкая | Бесплатно | Постоянный публичный URL | ✅ Лучший выбор |
| Hugging Face Spaces | Низкая | Бесплатно | Постоянный публичный URL | ✅ Хорошо |
| GitHub + инструкция по запуску | Низкая | Бесплатно | Код, нужна установка Python | ⚠️ Только как дополнение |
| Docker | Средняя | Бесплатно | Контейнер, нужен Docker Desktop | ⚠️ Избыточно для отчёта |
| ngrok (временная ссылка) | Низкая | Бесплатно | Ссылка активна пока открыт терминал | ❌ Нестабильно |

**Рекомендация для отчёта:** Streamlit Community Cloud даёт постоянный URL вида `https://имя-приложения.streamlit.app` — проверяющий просто переходит по ссылке, ничего не устанавливая.

---

### 11.2 Streamlit Community Cloud (основной вариант)

**Что получится:** ссылка `https://<username>-<repo>-app-<hash>.streamlit.app`, доступная всем без регистрации.

#### Шаг 1 — Подготовить репозиторий GitHub

```bash
cd ~/Практика
git init
git add app.py utils/ styles/ .streamlit/ requirements.txt packages.txt README.md INSTRUCTIONS.md DEVNOTES.md
git commit -m "Initial commit: TextLens NLP app"
# Создать репозиторий на github.com, затем:
git remote add origin https://github.com/<ваш-логин>/textlens.git
git push -u origin main
```

Что **не** включать в репозиторий (уже в `.gitignore`):
- `__pycache__/` — байткод Python
- `.DS_Store` — служебные файлы macOS

#### Шаг 2 — Задеплоить

1. Зайти на [share.streamlit.io](https://share.streamlit.io) → **Sign in with GitHub**
2. **New app** → выбрать репозиторий → Branch: `main` → Main file: `app.py`
3. Нажать **Deploy** → ждать ~3–5 минут

Streamlit Cloud использует **Python 3.12** по умолчанию. Патчи совместимости в `utils/__init__.py` обеспечивают работу `pymorphy2` на этой версии:
- `inspect.getargspec` удалён в Python 3.11 → патч через `getfullargspec` активируется
- `pkg_resources` доступен через setuptools в Python 3.12 → второй патч не мешает

#### Шаг 3 — Дополнительные файлы для сервера

**`packages.txt`** (уже создан) — устанавливает системные пакеты Ubuntu перед запуском:
```
fonts-dejavu-core
```
Нужен для кириллицы в облаке слов: на Linux-сервере нет macOS-шрифтов, но DejaVu Sans есть в репозитории Ubuntu и полностью покрывает кириллицу.

**Модель spaCy** — Streamlit Cloud загружает её автоматически, если добавить в `requirements.txt`:
```
en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

Обновлённый `requirements.txt` для деплоя:

```
streamlit>=1.40.0
natasha>=1.6.0
pymorphy3>=2.0.0
spacy>=3.7.0
en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
plotly>=5.18.0
wordcloud>=1.9.3
kaleido>=1.0.0
pandas>=2.1.0
openpyxl>=3.1.0
Pillow>=10.0.0
matplotlib>=3.8.0
```

---

### 11.3 Hugging Face Spaces (альтернатива)

Hugging Face Spaces — платформа для ML-демо, бесплатно поддерживает Streamlit.

1. Зарегистрироваться на [huggingface.co](https://huggingface.co)
2. **New Space** → SDK: **Streamlit** → Public
3. Клонировать репозиторий Space и скопировать файлы проекта
4. Запушить — Space соберётся автоматически

URL будет: `https://huggingface.co/spaces/<username>/textlens`

Особенность: Spaces имеют лимит RAM 16 GB на бесплатном плане — более чем достаточно для NLP-задач.

---

### 11.4 GitHub + локальный запуск (резервный вариант)

Если деплой на облако недоступен, в отчёт вставляется ссылка на GitHub с инструкцией:

```bash
git clone https://github.com/<логин>/textlens.git
cd textlens
pip install -r requirements.txt
python3 -m spacy download en_core_web_sm
streamlit run app.py
```

Для Windows получателя `python3` нужно заменить на `python`.

---

### 11.5 Быстрая демонстрация через ngrok (для живой защиты)

Если нужно показать работающее приложение с локальной машины прямо на защите:

```bash
# Установить ngrok (ngrok.com/download)
brew install ngrok  # macOS

# Запустить приложение и туннель параллельно
streamlit run app.py &
ngrok http 8501
```

ngrok выдаёт временный публичный URL вида `https://abc123.ngrok.io`. Работает пока открыт терминал. Подходит для демонстрации на проекторе или при видеозвонке.

---

### 11.6 Структура репозитория для публикации

```
textlens/                   ← корень репозитория
├── app.py
├── utils/
│   ├── __init__.py         ← патчи совместимости (критично!)
│   ├── nlp.py
│   ├── viz.py
│   └── io_helpers.py
├── styles/
│   └── theme.css
├── .streamlit/
│   └── config.toml
├── packages.txt            ← системные зависимости для Linux
├── requirements.txt        ← Python-зависимости + ссылка на spaCy модель
├── .gitignore
└── README.md
```

**Критически важно не забыть:**
- `utils/__init__.py` — без него приложение упадёт на Python 3.11+ из-за `pymorphy2`
- `packages.txt` — без него кириллица в облаке слов будет отображаться некорректно
- `.streamlit/config.toml` — без него будет тёмная тема по умолчанию

---

## 12. Возможные улучшения (за рамками практики)

- **Поддержка PDF** — через `pymupdf` или `pdfplumber`
- **Сентимент-анализ** — `dostoevsky` для RU, `textblob` для EN
- **Именованные сущности (NER)** — `natasha` поддерживает через `NewsNERTagger`
- **Параллельная обработка** — `multiprocessing` для больших корпусов
- **База данных сессий** — SQLite через `st.connection` для истории запросов
- **Docker-контейнер** — для воспроизводимого деплоя без проблем с версиями Python
