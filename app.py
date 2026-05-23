"""
Streamlit Dashboard — PUBG Mobile Sentiment Analysis
Naïve Bayes Classifier with N-Gram Feature Extraction

Main router with sidebar navigation and modern CSS theme.
"""
import streamlit as st
import os
import textwrap

from config.languages import get_lang, LANGUAGES
from model import NGRAM_OPTIONS

# View modules (named 'views' instead of 'pages' to avoid Streamlit auto-detection)
from views import (
    overview, upload_dataset, data_exploration,
    preprocessing_page, ngram_extraction, train_model, classification,
    evaluation, visualization, wordcloud_page,
    prediction, recommendations, about,
)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="PUBG Mobile Sentiment Analysis",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ══════════════════════════════════════════════════════════════════════════════
#  CSS THEME — Modern Glassmorphism Design (Loaded from assets/style.css)
# ══════════════════════════════════════════════════════════════════════════════
def inject_css():
    """Load and inject assets/style.css sheet into the Streamlit app context."""
    css_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


inject_css()


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
def init_session_state():
    defaults = {
        "df_raw": None,
        "df_processed": None,
        "model_result": None,
        "ngram_comparison": None,
        "lang": "id",
        "use_stemming": True,
        "current_page": "🏠 Overview",
        "prediction_history": [],
        "ngram_choice": "Unigram+Bigram (1,2)",
        "test_size": 0.2,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session_state()


# ══════════════════════════════════════════════════════════════════════════════
#  NAVIGATION CONFIG
# ══════════════════════════════════════════════════════════════════════════════
def get_menu_items(t):
    """Return ordered menu items grouped by category."""
    return {
        f"📊 {t['nav_cat_data']}": [
            f"🏠 {t['nav_overview']}",
            f"📂 {t['nav_upload']}",
            f"🔍 {t['nav_exploration']}",
        ],
        f"⚙️ {t['nav_cat_analysis']}": [
            f"🔧 {t['nav_preprocessing']}",
            f"🚀 {t['nav_train']}",
            f"🧠 {t['nav_classification']}",
            f"📐 {t['nav_ngram']}",
        ],
        f"📈 {t['nav_cat_results']}": [
            f"📋 {t['nav_evaluation']}",
            f"📊 {t['nav_visualization']}",
            f"☁️ {t['nav_wordcloud']}",
            f"🔮 {t['nav_prediction']}",
            f"💡 {t['nav_recommendations']}",
        ],
        f"ℹ️ {t['nav_cat_info']}": [
            f"📖 {t['nav_about']}",
        ],
    }


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
t = get_lang(st.session_state.lang)

with st.sidebar:
    # ── Brand ──
    st.markdown(textwrap.dedent("""
        <div class="sidebar-brand">
            <h2>🎮 PUBG Mobile</h2>
            <p>Sentiment Analysis Dashboard</p>
        </div>
    """), unsafe_allow_html=True)

    # ── Language Selector ──
    lang_options = {v["lang_name"]: k for k, v in LANGUAGES.items()}
    selected_lang_name = st.selectbox(
        t["language_label"],
        list(lang_options.keys()),
        index=list(lang_options.values()).index(st.session_state.lang),
    )
    new_lang = lang_options[selected_lang_name]
    if new_lang != st.session_state.lang:
        st.session_state.lang = new_lang
        st.rerun()

    # Refresh translations after language change
    t = get_lang(st.session_state.lang)

    st.markdown("---")

    # ── Navigation ──
    menu_items = get_menu_items(t)
    all_pages = []
    for category, pages in menu_items.items():
        all_pages.extend(pages)

    # Ensure current_page is valid
    if st.session_state.current_page not in all_pages:
        st.session_state.current_page = all_pages[0]

    # Single radio for all pages — CSS handles visual category separators
    st.markdown(f'<div class="nav-category">📊 {t["nav_cat_data"]}</div>', unsafe_allow_html=True)
    with st.container():
        selected_page = st.radio(
            "Navigation",
            all_pages,
            index=all_pages.index(st.session_state.current_page),
            label_visibility="collapsed",
        )
    if selected_page != st.session_state.current_page:
        st.session_state.current_page = selected_page
        st.rerun()

    st.markdown("---")

    # ── Data Status ──
    df = st.session_state.get("df_raw")
    model = st.session_state.get("model_result")

    if df is not None and len(df) > 0:
        st.markdown(f'<span class="status-pill status-active">● {t["data_loaded"]} ({len(df):,})</span>', unsafe_allow_html=True)
    else:
        st.markdown(f'<span class="status-pill status-inactive">○ {t["data_not_loaded"]}</span>', unsafe_allow_html=True)

    if model:
        st.markdown(f'<span class="status-pill status-active">● Model OK ({model["accuracy"]*100:.0f}%)</span>', unsafe_allow_html=True)
    else:
        st.markdown(f'<span class="status-pill status-inactive">○ Model —</span>', unsafe_allow_html=True)

    st.markdown("")

    st.markdown("---")
    st.caption(t["copyright"])


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE ROUTER
# ══════════════════════════════════════════════════════════════════════════════
# Build dispatch table: maps full page label → module
_dispatch = {}
_module_order = [
    overview, upload_dataset, data_exploration,
    preprocessing_page, train_model, classification, ngram_extraction,
    evaluation, visualization, wordcloud_page,
    prediction, recommendations, about,
]
for page_label, module in zip(all_pages, _module_order):
    _dispatch[page_label] = module

current = st.session_state.current_page
page_module = _dispatch.get(current, overview)
page_module.render(t)

