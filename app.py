"""
app.py — Streamlit-приложение для обнаружения фишинговых писем
Датасет: email_phishing_data.csv (числовые признаки)
Запуск: streamlit run app.py
"""

import base64
import tempfile
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import phishing_model as pm

# ── Конфигурация ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Phishing Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background:#0d1117; }
[data-testid="stSidebar"]          { background:#161b22; border-right:1px solid #30363d; }

.hero { text-align:center; padding:.4rem 0 1.2rem; }
.hero h1 { font-size:2.1rem; font-weight:800;
           background:linear-gradient(90deg,#58a6ff,#79c0ff);
           -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.hero p  { color:#8b949e; font-size:.92rem; }

.card { background:#21262d; border:1px solid #30363d; border-radius:12px;
        padding:.9rem 1.1rem; text-align:center; }
.card-val { font-size:1.9rem; font-weight:700; color:#58a6ff; }
.card-lbl { font-size:.75rem; color:#8b949e; margin-top:.15rem; }

.box-phish { background:#2d1515; border:2px solid #f85149; border-radius:14px;
             padding:1.1rem; color:#ffa198; font-size:1.05rem;
             font-weight:700; text-align:center; }
.box-legit { background:#152d1e; border:2px solid #3fb950; border-radius:14px;
             padding:1.1rem; color:#7ee787; font-size:1.05rem;
             font-weight:700; text-align:center; }

.sec { font-size:1rem; font-weight:700; color:#e6edf3;
       border-left:4px solid #58a6ff; padding-left:.6rem;
       margin:1rem 0 .6rem; }

.feat-desc { font-size:.8rem; color:#8b949e; margin:.1rem 0 .6rem; }
</style>
""", unsafe_allow_html=True)


# ── Вспомогательные функции ───────────────────────────────────────────────────

def model_ready() -> bool:
    return pm.MODEL_PATH.exists()

@st.cache_resource(show_spinner=False)
def get_model():
    return pm.load_model()

# Описания признаков на русском
FEAT_LABELS = {
    "num_words":           "Количество слов",
    "num_unique_words":    "Уникальных слов",
    "num_stopwords":       "Стоп-слов",
    "num_links":           "Ссылок (URL)",
    "num_unique_domains":  "Уникальных доменов",
    "num_email_addresses": "Email-адресов",
    "num_spelling_errors": "Ошибок правописания",
    "num_urgent_keywords": "Срочных ключевых слов",
}

FEAT_HELP = {
    "num_words":           "Общее число слов в письме",
    "num_unique_words":    "Число уникальных слов (лексическое разнообразие)",
    "num_stopwords":       "Число стоп-слов (the, a, is...)",
    "num_links":           "Число URL-ссылок в тексте",
    "num_unique_domains":  "Число уникальных доменов среди ссылок",
    "num_email_addresses": "Число email-адресов в тексте",
    "num_spelling_errors": "Число орфографических ошибок",
    "num_urgent_keywords": "Число слов срочности (urgent, verify, click...)",
}

# Типичные диапазоны для фишинговых vs легитимных писем
FEAT_RANGES = {
    "num_words":           (0, 1000),
    "num_unique_words":    (0, 500),
    "num_stopwords":       (0, 300),
    "num_links":           (0, 20),
    "num_unique_domains":  (0, 10),
    "num_email_addresses": (0, 10),
    "num_spelling_errors": (0, 50),
    "num_urgent_keywords": (0, 7),
}


def gauge(prob: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4, 2.2), subplot_kw={"aspect": "equal"})
    fig.patch.set_facecolor("#21262d"); ax.set_facecolor("#21262d")
    theta  = np.linspace(np.pi, 0, 300)
    ro, ri = 1.0, 0.62

    for t0, t1 in zip(theta[:-1], theta[1:]):
        ax.fill_between(
            [ri*np.cos(t0), ro*np.cos(t0), ro*np.cos(t1), ri*np.cos(t1)],
            [ri*np.sin(t0), ro*np.sin(t0), ro*np.sin(t1), ri*np.sin(t1)],
            color="#30363d")

    n = int(300 * (1 - prob))
    clr = "#3fb950" if prob < 0.4 else ("#f0883e" if prob < 0.7 else "#f85149")
    for t0, t1 in zip(theta[:n-1], theta[1:n]):
        ax.fill_between(
            [ri*np.cos(t0), ro*np.cos(t0), ro*np.cos(t1), ri*np.cos(t1)],
            [ri*np.sin(t0), ro*np.sin(t0), ro*np.sin(t1), ri*np.sin(t1)],
            color=clr)

    a = np.pi * (1 - prob)
    ax.annotate("", xy=(0.53*np.cos(a), 0.53*np.sin(a)), xytext=(0,0),
                arrowprops=dict(arrowstyle="->", color="white", lw=2.5))
    ax.text(0, -0.15, f"{prob*100:.1f}%", ha="center", va="center",
            color="white", fontsize=20, fontweight="bold")
    ax.text(0, -0.42, "Вероятность фишинга", ha="center", va="center",
            color="#8b949e", fontsize=8.5)
    ax.text(-1.15, 0.05, "0%",   color="#8b949e", fontsize=8, ha="center")
    ax.text( 1.15, 0.05, "100%", color="#8b949e", fontsize=8, ha="center")
    ax.text( 0,    1.12, "50%",  color="#8b949e", fontsize=8, ha="center")
    ax.set_xlim(-1.3,1.3); ax.set_ylim(-0.65,1.3); ax.axis("off")
    plt.tight_layout(pad=0.2)
    return fig


def prob_bar(p: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5, 0.85))
    fig.patch.set_facecolor("#21262d"); ax.set_facecolor("#21262d")
    ax.barh([""], [p],     color="#f85149", height=0.5, label="Phishing")
    ax.barh([""], [1-p],   color="#3fb950", height=0.5, left=[p], label="Legitimate")
    ax.text(p/2,   0, f"{p*100:.1f}%",   ha="center", va="center",
            color="white", fontsize=10, fontweight="bold")
    ax.text(p+(1-p)/2, 0, f"{(1-p)*100:.1f}%", ha="center", va="center",
            color="white", fontsize=10, fontweight="bold")
    ax.set_xlim(0,1); ax.axis("off")
    ax.legend(loc="upper right", fontsize=8, labelcolor="white",
              facecolor="#21262d", edgecolor="#30363d")
    plt.tight_layout(pad=0.1)
    return fig


def feat_importance_fig(importances: dict) -> plt.Figure:
    labels = [FEAT_LABELS[k] for k in importances]
    vals   = list(importances.values())
    idx    = np.argsort(vals)
    colors = ["#58a6ff" if v > np.mean(vals) else "#30363d" for v in np.array(vals)[idx]]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    fig.patch.set_facecolor("#21262d"); ax.set_facecolor("#21262d")
    bars = ax.barh(np.array(labels)[idx], np.array(vals)[idx],
                   color=colors, edgecolor="#30363d", height=0.6)
    for bar, v in zip(bars, np.array(vals)[idx]):
        ax.text(v + 0.002, bar.get_y() + bar.get_height()/2,
                f"{v:.3f}", va="center", color="#e6edf3", fontsize=8)
    ax.set_title("Важность признаков (Feature Importance)", color="#e6edf3", fontsize=10)
    ax.tick_params(colors="#8b949e", labelsize=8)
    ax.spines[:].set_color("#30363d")
    ax.set_xlabel("Importance", color="#8b949e", fontsize=8)
    plt.tight_layout()
    return fig


def cm_fig(cm: list) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4, 3.2))
    fig.patch.set_facecolor("#21262d"); ax.set_facecolor("#21262d")
    sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Legitimate","Phishing"],
                yticklabels=["Legitimate","Phishing"],
                linewidths=0.5, linecolor="#30363d")
    ax.set_xlabel("Predicted", color="#8b949e")
    ax.set_ylabel("Actual",    color="#8b949e")
    ax.set_title("Confusion Matrix", color="#e6edf3", pad=8)
    ax.tick_params(colors="#e6edf3")
    plt.tight_layout()
    return fig


def csv_link(df: pd.DataFrame, name="results.csv") -> str:
    b64 = base64.b64encode(df.to_csv(index=False).encode()).decode()
    return (f'<a href="data:file/csv;base64,{b64}" download="{name}" '
            f'style="color:#58a6ff;">⬇ Скачать CSV</a>')


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🛡️ Phishing Detector")
    st.markdown("---")

    page = st.radio("Навигация", [
        "🔍 Проверить письмо",
        "📂 Батч-анализ",
        "🏋️ Обучить модель",
        "📊 Информация о модели",
    ])

    st.markdown("---")
    st.markdown("### ⚙️ Настройки")

    # КОНТРОЛ 1 — порог фишинга
    threshold = st.slider(
        "Порог фишинга", 0.10, 0.90, 0.50, 0.05,
        help="Если вероятность фишинга ≥ порога — письмо считается фишинговым."
    )

    # КОНТРОЛ 2 — показывать важность признаков
    show_importance = st.toggle("Показывать важность признаков", value=True)

    st.markdown("---")
    if model_ready():
        st.success("✅ Модель загружена")
    else:
        st.warning("⚠️ Модель не найдена.\nПерейдите в «Обучить модель».")


# ── Шапка ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🛡️ Определение фишинговых писем</h1>
  <p>Random Forest · 8 числовых признаков · scikit-learn · 
  <a href="https://www.kaggle.com/datasets/ethancratchley/email-phishing-dataset"
     target="_blank" style="color:#58a6ff;">Kaggle Dataset</a></p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# СТРАНИЦА 1 — Проверить письмо
# ══════════════════════════════════════════════════════════════════════════════
if "🔍 Проверить письмо" in page:

    st.markdown('<div class="sec">Введите признаки письма</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="feat-desc">Заполните числовые характеристики письма, которое хотите проверить.</p>',
        unsafe_allow_html=True
    )

    # КОНТРОЛ 3 — пресеты примеров
    preset = st.selectbox("Загрузить пример", [
        "— выбрать пример —",
        "🚨 Фишинг — типичный",
        "🚨 Фишинг — агрессивный",
        "✅ Легитимное — деловое",
        "✅ Легитимное — короткое",
    ])

    PRESETS = {
        "🚨 Фишинг — типичный":      dict(num_words=95,  num_unique_words=60,  num_stopwords=20, num_links=4, num_unique_domains=3, num_email_addresses=1, num_spelling_errors=8,  num_urgent_keywords=4),
        "🚨 Фишинг — агрессивный":   dict(num_words=60,  num_unique_words=40,  num_stopwords=10, num_links=7, num_unique_domains=5, num_email_addresses=2, num_spelling_errors=15, num_urgent_keywords=7),
        "✅ Легитимное — деловое":    dict(num_words=250, num_unique_words=180, num_stopwords=80, num_links=1, num_unique_domains=1, num_email_addresses=1, num_spelling_errors=2,  num_urgent_keywords=0),
        "✅ Легитимное — короткое":   dict(num_words=40,  num_unique_words=35,  num_stopwords=15, num_links=0, num_unique_domains=0, num_email_addresses=0, num_spelling_errors=0,  num_urgent_keywords=0),
    }

    default = PRESETS.get(preset, {col: 0 for col in pm.FEATURE_COLS})

    # 8 числовых контролов — по 4 в строку
    vals = {}
    row1 = st.columns(4)
    row2 = st.columns(4)
    cols_all = row1 + row2

    for i, feat in enumerate(pm.FEATURE_COLS):
        lo, hi = FEAT_RANGES[feat]
        vals[feat] = cols_all[i].number_input(
            FEAT_LABELS[feat],
            min_value=0,
            max_value=999999,
            value=int(default.get(feat, 0)),
            step=1,
            help=FEAT_HELP[feat],
        )

    if st.button("🔍 Анализировать", type="primary", use_container_width=True):
        if not model_ready():
            st.error("Модель не найдена. Обучите её во вкладке «Обучить модель».")
        else:
            with st.spinner("Вычисляем…"):
                result = pm.predict_single(vals)

            prob  = result["phishing_prob"]
            label = 1 if prob >= threshold else 0

            st.markdown("---")
            left, right = st.columns([1, 1.4])

            with left:
                st.pyplot(gauge(prob), use_container_width=True); plt.close()
                st.pyplot(prob_bar(prob), use_container_width=True); plt.close()

                if label == 1:
                    st.markdown(
                        f'<div class="box-phish">🚨 ФИШИНГ<br>'
                        f'<small>Вероятность {prob*100:.1f}% ≥ порог {threshold*100:.0f}%</small></div>',
                        unsafe_allow_html=True)
                else:
                    st.markdown(
                        f'<div class="box-legit">✅ ЛЕГИТИМНОЕ ПИСЬМО<br>'
                        f'<small>Вероятность {prob*100:.1f}% &lt; порог {threshold*100:.0f}%</small></div>',
                        unsafe_allow_html=True)

            with right:
                st.markdown('<div class="sec">Результат</div>', unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                c1.metric("🚨 Фишинг",    f"{prob*100:.1f}%")
                c2.metric("✅ Легитимное", f"{result['legitimate_prob']*100:.1f}%")

                risk = "🟢 Низкий" if prob < 0.3 else ("🟡 Средний" if prob < 0.7 else "🔴 Высокий")
                st.info(f"Уровень риска: **{risk}**")

                st.markdown('<div class="sec">Введённые признаки</div>', unsafe_allow_html=True)
                feat_df = pd.DataFrame([
                    {"Признак": FEAT_LABELS[k], "Значение": v}
                    for k, v in vals.items()
                ])
                st.dataframe(feat_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# СТРАНИЦА 2 — Батч-анализ
# ══════════════════════════════════════════════════════════════════════════════
elif "📂 Батч-анализ" in page:

    st.markdown('<div class="sec">Загрузка CSV</div>', unsafe_allow_html=True)
    st.info(
        "Загрузите CSV-файл с колонками: "
        + ", ".join(f"`{c}`" for c in pm.FEATURE_COLS)
    )

    uploaded = st.file_uploader("Выберите CSV", type=["csv"])

    if uploaded:
        try:
            df_up = pd.read_csv(uploaded)
            st.success(f"Загружено {len(df_up):,} строк × {len(df_up.columns)} столбцов")
            st.dataframe(df_up.head(5), use_container_width=True)

            # Проверяем наличие нужных колонок
            missing_cols = [c for c in pm.FEATURE_COLS if c not in df_up.columns]
            if missing_cols:
                st.error(f"Отсутствуют колонки: {missing_cols}")
            elif not model_ready():
                st.error("Модель не найдена. Обучите её сначала.")
            else:
                if st.button("▶ Запустить предсказание", type="primary"):
                    with st.spinner("Вычисляем…"):
                        res = pm.predict_batch(df_up)
                        res["verdict"] = res["phishing_prob"].apply(
                            lambda p: "🚨 Фишинг" if p >= threshold else "✅ Легитимное"
                        )

                    n_phish = (res["phishing_prob"] >= threshold).sum()
                    n_legit = len(res) - n_phish

                    c1, c2, c3 = st.columns(3)
                    for col, val, lbl, clr in [
                        (c1, len(res),  "Всего",    "#58a6ff"),
                        (c2, n_phish,   "Фишинг",   "#f85149"),
                        (c3, n_legit,   "Легитимных","#3fb950"),
                    ]:
                        col.markdown(
                            f'<div class="card">'
                            f'<div class="card-val" style="color:{clr}">{val:,}</div>'
                            f'<div class="card-lbl">{lbl}</div></div>',
                            unsafe_allow_html=True)

                    # Pie chart
                    fig_pie, ax_pie = plt.subplots(figsize=(3.5, 2.8))
                    fig_pie.patch.set_facecolor("#21262d")
                    ax_pie.pie([n_phish, n_legit],
                               labels=["Фишинг","Легитимные"],
                               colors=["#f85149","#3fb950"],
                               autopct="%1.1f%%",
                               textprops={"color":"white"}, startangle=90)
                    ax_pie.set_title("Результаты", color="#e6edf3")
                    st.pyplot(fig_pie); plt.close()

                    st.markdown('<div class="sec">Таблица результатов</div>',
                                unsafe_allow_html=True)
                    show_cols = ["verdict","phishing_prob","legitimate_prob"] + pm.FEATURE_COLS
                    show_cols = [c for c in show_cols if c in res.columns]
                    st.dataframe(
                        res[show_cols].style.background_gradient(
                            subset=["phishing_prob"], cmap="RdYlGn_r"),
                        use_container_width=True, height=360)
                    st.markdown(csv_link(res), unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Ошибка: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# СТРАНИЦА 3 — Обучить модель
# ══════════════════════════════════════════════════════════════════════════════
elif "🏋️ Обучить модель" in page:

    st.markdown('<div class="sec">Обучение Random Forest</div>', unsafe_allow_html=True)
    st.info(
        "Загрузите `email_phishing_data.csv`. "
        "Ожидаемые колонки: " + ", ".join(f"`{c}`" for c in pm.FEATURE_COLS) + ", `label`"
    )

    train_file = st.file_uploader("Загрузить обучающий CSV", type=["csv"])

    col_ts, col_rs = st.columns(2)
    with col_ts:
        # КОНТРОЛ 4 — доля тестовой выборки
        test_size = st.slider("Доля тестовой выборки", 0.10, 0.40, 0.20, 0.05)
    with col_rs:
        rand_seed = st.number_input("Случайное зерно (seed)", 0, 9999, 42, step=1)

    if train_file and st.button("🚀 Обучить", type="primary"):
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".csv")
        try:
            os.write(tmp_fd, train_file.read())
        finally:
            os.close(tmp_fd)

        bar = st.progress(0, text="Загрузка данных…")
        try:
            bar.progress(20, text="Обучение Random Forest (524 846 строк)…")
            metrics = pm.train_model(
                tmp_path,
                test_size=float(test_size),
                random_state=int(rand_seed),
            )
            bar.progress(100, text="Готово!")
            st.cache_resource.clear()
            st.success("✅ Модель успешно обучена и сохранена!")

            c1, c2, c3, c4 = st.columns(4)
            for col, val, lbl in [
                (c1, f"{metrics['accuracy']*100:.2f}%",  "Accuracy"),
                (c2, f"{metrics['roc_auc']:.4f}",         "ROC-AUC"),
                (c3, f"{metrics['n_train']:,}",            "Обучающих"),
                (c4, f"{metrics['phishing_rate']*100:.1f}%","Доля фишинга"),
            ]:
                col.markdown(
                    f'<div class="card"><div class="card-val">{val}</div>'
                    f'<div class="card-lbl">{lbl}</div></div>',
                    unsafe_allow_html=True)

            st.markdown('<div class="sec">Важность признаков</div>', unsafe_allow_html=True)
            fig_imp = feat_importance_fig(metrics["feature_importances"])
            st.pyplot(fig_imp); plt.close()

            st.markdown('<div class="sec">Отчёт классификации</div>', unsafe_allow_html=True)
            st.code(metrics["classification_report"], language="text")

            st.markdown('<div class="sec">Матрица ошибок</div>', unsafe_allow_html=True)
            st.pyplot(cm_fig(metrics["confusion_matrix"])); plt.close()

        except Exception as e:
            st.error(f"Ошибка обучения: {e}")
            bar.empty()
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass


# ══════════════════════════════════════════════════════════════════════════════
# СТРАНИЦА 4 — Информация о модели
# ══════════════════════════════════════════════════════════════════════════════
elif "📊 Информация о модели" in page:

    st.markdown('<div class="sec">Параметры модели</div>', unsafe_allow_html=True)

    if not model_ready():
        st.warning("Модель не найдена. Сначала обучите её.")
    else:
        try:
            _, meta = get_model()

            c1, c2, c3, c4 = st.columns(4)
            for col, val, lbl in [
                (c1, f"{meta.get('accuracy',0)*100:.2f}%",  "Accuracy"),
                (c2, f"{meta.get('roc_auc',0):.4f}",         "ROC-AUC"),
                (c3, f"{meta.get('n_train',0):,}",            "Обучающих"),
                (c4, f"{meta.get('phishing_rate',0)*100:.1f}%","Доля фишинга"),
            ]:
                col.markdown(
                    f'<div class="card"><div class="card-val">{val}</div>'
                    f'<div class="card-lbl">{lbl}</div></div>',
                    unsafe_allow_html=True)

            st.markdown("---")
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("**Алгоритм:** Random Forest (200 деревьев)")
                st.json({
                    "n_estimators":    200,
                    "max_depth":       20,
                    "min_samples_leaf": 5,
                    "class_weight":    "balanced",
                    "features":        meta.get("feature_cols", pm.FEATURE_COLS),
                    "scaler":          "StandardScaler",
                })

                if "feature_importances" in meta and show_importance:
                    st.markdown('<div class="sec">Важность признаков</div>',
                                unsafe_allow_html=True)
                    fig_imp = feat_importance_fig(meta["feature_importances"])
                    st.pyplot(fig_imp); plt.close()

            with col_b:
                if "confusion_matrix" in meta:
                    st.pyplot(cm_fig(meta["confusion_matrix"])); plt.close()

            if "classification_report" in meta:
                st.markdown('<div class="sec">Отчёт классификации</div>',
                            unsafe_allow_html=True)
                st.code(meta["classification_report"], language="text")

            st.markdown('<div class="sec">Признаки модели</div>', unsafe_allow_html=True)
            feat_df = pd.DataFrame([
                {"Признак (EN)": k, "Описание": FEAT_LABELS[k], "Пояснение": FEAT_HELP[k]}
                for k in pm.FEATURE_COLS
            ])
            st.dataframe(feat_df, use_container_width=True, hide_index=True)

        except Exception as e:
            st.error(f"Ошибка загрузки модели: {e}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#8b949e;font-size:.8rem;">'
    'Phishing Email Detector · Random Forest · 8 числовых признаков · scikit-learn · Streamlit'
    '</div>',
    unsafe_allow_html=True)
