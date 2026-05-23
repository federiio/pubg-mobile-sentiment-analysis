"""Overview / Dashboard Home Page."""
import streamlit as st
import plotly.express as px
import textwrap

SENTIMENT_COLORS = {"Positif": "#10b981", "Netral": "#f59e0b", "Negatif": "#ef4444"}


def render(t):
    """Render the Overview dashboard page."""
    # Hero Banner
    st.markdown(textwrap.dedent(f"""
        <div class="hero-banner">
            <h1>{t['hero_title']}</h1>
            <p>{t['hero_desc']}</p>
        </div>
    """), unsafe_allow_html=True)

    df = st.session_state.get("df_raw")
    model = st.session_state.get("model_result")

    # ── 1. mulat cepat (Quick Start) & alur (System Workflow) ──
    if df is None or len(df) == 0:
        st.markdown(f"### 🚀 {t.get('quickstart_title', 'Mulai Cepat')}")
        st.markdown(f"_{t.get('quickstart_desc', 'Ikuti langkah berikut untuk memulai analisis sentimen:')}_")

        cols = st.columns(3)
        steps = [
            ("📂", t.get("step1_title", "Muat Data"),
             t.get("step1_desc", "Buka menu Upload Dataset untuk memuat data sample, scrape dari App Store, atau upload CSV.")),
            ("🚀", t.get("step2_title", "Latih Model"),
             t.get("step2_desc", "Lakukan preprocessing data ulasan terlebih dahulu di menu Preprocessing, lalu latih model Naïve Bayes.")),
            ("📋", t.get("step3_title", "Analisis Hasil"),
             t.get("step3_desc", "Jelajahi evaluasi model, visualisasi, word cloud, dan prediksi sentimen.")),
        ]
        
        # Render Step Cards
        for i, (icon, title, desc) in enumerate(steps):
            with cols[i]:
                st.markdown(textwrap.dedent(f"""
                    <div class="glass-card" style="text-align:center; padding:28px 20px; min-height:190px; margin-bottom:12px;">
                        <div style="font-size:2.8rem; margin-bottom:10px;">{icon}</div>
                        <h4 style="margin:0 0 10px; font-weight:700;">{title}</h4>
                        <p style="opacity:.7; font-size:.85rem; margin:0; line-height:1.5;">{desc}</p>
                    </div>
                """), unsafe_allow_html=True)

        # Render Interactive Redirect Buttons
        btn_cols = st.columns(3)
        with btn_cols[0]:
            if st.button(
                f"📂 {t.get('go_to_upload', 'Pergi ke Upload Dataset')}",
                key="btn_go_upload",
                type="primary",
                use_container_width=True,
            ):
                st.session_state.current_page = f"📂 {t.get('nav_upload', 'Upload Dataset')}"
                st.rerun()
        with btn_cols[1]:
            if st.button(
                f"🚀 {t.get('go_to_train', 'Pergi ke Latih Model')}",
                key="btn_go_train",
                type="primary",
                use_container_width=True,
            ):
                st.session_state.current_page = f"🚀 {t.get('nav_train', 'Latih Model')}"
                st.rerun()
        with btn_cols[2]:
            if st.button(
                f"📋 {t.get('go_to_eval', 'Pergi ke Evaluasi Model')}",
                key="btn_go_eval",
                type="primary",
                use_container_width=True,
            ):
                st.session_state.current_page = f"📋 {t.get('nav_evaluation', 'Evaluasi Model')}"
                st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)
        render_workflow_section()
        return

    # ── 2. Data Loaded — Dashboard Metrics ──
    sentiment_counts = df["sentiment"].value_counts()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(t["total_reviews"], f"{len(df):,}")
    col2.metric(t["positive"], sentiment_counts.get("Positif", 0))
    col3.metric(t["neutral"], sentiment_counts.get("Netral", 0))
    col4.metric(t["negative"], sentiment_counts.get("Negatif", 0))

    st.markdown("---")

    # ── Charts Row ──
    chart1, chart2 = st.columns(2)

    with chart1:
        st.markdown(f"##### {t.get('sentiment_dist', 'Distribusi Sentimen')}")
        fig = px.pie(
            names=sentiment_counts.index,
            values=sentiment_counts.values,
            color=sentiment_counts.index,
            color_discrete_map=SENTIMENT_COLORS,
            hole=0.45,
        )
        fig.update_layout(
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        fig.update_traces(textinfo="percent+label", textfont_size=13)
        st.plotly_chart(fig, use_container_width=True)

    with chart2:
        st.markdown(f"##### {t.get('rating_dist', 'Distribusi Rating')}")
        rating_counts = df["rating"].value_counts().sort_index()
        fig = px.bar(
            x=rating_counts.index.astype(str), y=rating_counts.values,
            labels={"x": "Rating ⭐", "y": t.get("count_label", "Jumlah")},
            color=rating_counts.index.astype(str),
            color_discrete_sequence=["#ef4444", "#f97316", "#f59e0b", "#84cc16", "#10b981"],
        )
        fig.update_layout(
            showlegend=False, margin=dict(l=20, r=20, t=30, b=20),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Model Status ──
    st.markdown("---")
    if model:
        mcol1, mcol2, mcol3 = st.columns(3)
        mcol1.metric("Accuracy", f"{model['accuracy']*100:.1f}%")
        mcol2.metric("F1-Score", f"{model['f1_score']*100:.1f}%")
        mcol3.metric(t.get("total_features", "Total Fitur"), f"{len(model['feature_names']):,}")
    else:
        st.warning(t.get("model_not_trained", "⚠️ Model belum dilatih. Buka menu **🚀 Latih Model** untuk melatih model."))

    # ── Recent Reviews ──
    st.markdown("---")
    st.markdown(f"##### {t.get('recent_reviews', 'Review Terbaru')}")
    display_cols = [c for c in ["review_text", "rating", "sentiment", "date"] if c in df.columns]
    st.dataframe(df[display_cols].head(8), use_container_width=True)

    # Show workflow diagram at the bottom
    st.markdown("<br>", unsafe_allow_html=True)
    render_workflow_section()


def render_workflow_section():
    """Render a premium and clean HTML/CSS pipeline flow showing the system's NLP workflow."""
    st.markdown("### ⚙️ Alur Sistem Analisis Sentimen (NLP)")
    st.markdown(textwrap.dedent("""
        <div style="display:flex; flex-direction:column; gap:16px; margin-top:14px;">
            <!-- Step 1: Input -->
            <div class="glass-card" style="padding:20px; display:flex; gap:20px; align-items:center; border-left:5px solid #667eea;">
                <div style="font-size:2.2rem; background:rgba(102,126,234,.12); width:64px; height:64px; display:flex; align-items:center; justify-content:center; border-radius:50%;">📥</div>
                <div>
                    <h4 style="margin:0 0 4px; font-weight:700;">Langkah 1: Input & Pengumpulan Data</h4>
                    <p style="margin:0; opacity:.7; font-size:.88rem; line-height:1.4;">
                        Mengumpulkan ulasan PUBG Mobile dari berbagai negara menggunakan RSS Feed Apple App Store, mengimpor berkas kustom <b>CSV</b>, atau memuat <b>Data Sample Default</b> (100 ulasan Indonesia).
                    </p>
                </div>
            </div>
            <!-- Arrow -->
            <div style="text-align:center; font-size:1.4rem; color:#764ba2; opacity:.6; line-height:1; height:18px;">⬇️</div>
            <!-- Step 2: Preprocessing -->
            <div class="glass-card" style="padding:20px; display:flex; gap:20px; align-items:center; border-left:5px solid #764ba2;">
                <div style="font-size:2.2rem; background:rgba(118,75,162,.12); width:64px; height:64px; display:flex; align-items:center; justify-content:center; border-radius:50%;">🔧</div>
                <div>
                    <h4 style="margin:0 0 4px; font-weight:700;">Langkah 2: Preprocessing Teks (NLP Pipeline)</h4>
                    <p style="margin:0; opacity:.7; font-size:.88rem; line-height:1.4;">
                        Pembersihan teks terperinci melalui 8 tahapan: <b>Case Folding</b> ➡️ <b>Cleaning</b> ➡️ <b>Normalisasi Slang</b> ➡️ <b>Tokenisasi</b> ➡️ <b>Stopword Removal</b> (dengan tetap menjaga kata sentimen) ➡️ <b>Stemming</b> (menggunakan PySastrawi).
                    </p>
                </div>
            </div>
            <!-- Arrow -->
            <div style="text-align:center; font-size:1.4rem; color:#f093fb; opacity:.6; line-height:1; height:18px;">⬇️</div>
            <!-- Step 3: Feature Extraction -->
            <div class="glass-card" style="padding:20px; display:flex; gap:20px; align-items:center; border-left:5px solid #f093fb;">
                <div style="font-size:2.2rem; background:rgba(240,147,251,.12); width:64px; height:64px; display:flex; align-items:center; justify-content:center; border-radius:50%;">📐</div>
                <div>
                    <h4 style="margin:0 0 4px; font-weight:700;">Langkah 3: Ekstraksi Fitur N-Gram & TF-IDF</h4>
                    <p style="margin:0; opacity:.7; font-size:.88rem; line-height:1.4;">
                        Memecah teks bersih menjadi konfigurasi kata <b>Unigram, Bigram, atau Trigram</b>, lalu mengukur bobot kepentingannya secara matematis menggunakan <b>TF-IDF Vectorizer</b>.
                    </p>
                </div>
            </div>
            <!-- Arrow -->
            <div style="text-align:center; font-size:1.4rem; color:#10b981; opacity:.6; line-height:1; height:18px;">⬇️</div>
            <!-- Step 4: Naïve Bayes -->
            <div class="glass-card" style="padding:20px; display:flex; gap:20px; align-items:center; border-left:5px solid #10b981;">
                <div style="font-size:2.2rem; background:rgba(16,185,129,.12); width:64px; height:64px; display:flex; align-items:center; justify-content:center; border-radius:50%;">🧠</div>
                <div>
                    <h4 style="margin:0 0 4px; font-weight:700;">Langkah 4: Pelatihan Model Naïve Bayes</h4>
                    <p style="margin:0; opacity:.7; font-size:.88rem; line-height:1.4;">
                        Melatih model <b>Complement Naïve Bayes (CNB)</b> yang tangguh untuk mengatasi masalah ketidakseimbangan kelas (*class imbalance*). Disertai <b>GridSearchCV</b> untuk optimasi hyperparameter (Alpha).
                    </p>
                </div>
            </div>
            <!-- Arrow -->
            <div style="text-align:center; font-size:1.4rem; color:#3b82f6; opacity:.6; line-height:1; height:18px;">⬇️</div>
            <!-- Step 5: Evaluation & Insights -->
            <div class="glass-card" style="padding:20px; display:flex; gap:20px; align-items:center; border-left:5px solid #3b82f6;">
                <div style="font-size:2.2rem; background:rgba(59,130,246,.12); width:64px; height:64px; display:flex; align-items:center; justify-content:center; border-radius:50%;">📊</div>
                <div>
                    <h4 style="margin:0 0 4px; font-weight:700;">Langkah 5: Evaluasi Model & Visualisasi Insight</h4>
                    <p style="margin:0; opacity:.7; font-size:.88rem; line-height:1.4;">
                        Menganalisis hasil akurasi, Confusion Matrix, grafik distribusi sentimen, Word Cloud per kelas sentimen, prediksi teks manual, serta melihat <b>rekomendasi aksi nyata</b> yang dianalisis untuk para pengembang game.
                    </p>
                </div>
            </div>
        </div>
    """), unsafe_allow_html=True)
