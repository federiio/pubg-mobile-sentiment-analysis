"""N-Gram Extraction Page — configuration, vocabulary extraction, and comparison."""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import textwrap
from model import NGRAM_OPTIONS
from sklearn.feature_extraction.text import TfidfVectorizer


def render(t):
    """Render the N-Gram Extraction page."""
    st.markdown(f"### 📐 {t.get('nav_ngram', 'Ekstraksi N-Gram')}")
    st.markdown(f"_{t.get('ngram_page_desc', 'Analisis fitur N-Gram yang diekstrak dari teks review.')}_")

    # 1. Check if raw data is loaded
    df = st.session_state.get("df_raw")
    if df is None or len(df) == 0:
        from views import redirect_to_upload
        redirect_to_upload(t)
        return

    # 2. Check if preprocessing is completed
    df_proc = st.session_state.get("df_processed")
    if df_proc is None or len(df_proc) == 0:
        from views import redirect_to_preprocess
        redirect_to_preprocess(t)
        return

    # ── N-Gram Explanation ──
    st.markdown(f"##### 📚 {t.get('ngram_what', 'Apa itu N-Gram?')}")

    cols = st.columns(3)
    ngram_info = [
        ("Unigram (1,1)", t.get("unigram_desc", "Satu kata tunggal sebagai fitur."), "game, bagus, seru"),
        ("Bigram (2,2)", t.get("bigram_desc", "Pasangan dua kata berurutan."), "game bagus, sangat seru"),
        ("Trigram (3,3)", t.get("trigram_desc", "Kombinasi tiga kata berurutan."), "game sangat bagus"),
    ]
    for i, (title, desc, example) in enumerate(ngram_info):
        with cols[i]:
            st.markdown(textwrap.dedent(f"""
                <div class="glass-card" style="padding:20px; text-align:center;">
                    <h4 style="margin:0 0 8px; color:#667eea;">{title}</h4>
                    <p style="opacity:.7; font-size:.85rem; margin:0 0 10px;">{desc}</p>
                    <code style="font-size:.8rem;">{example}</code>
                </div>
            """), unsafe_allow_html=True)

    st.markdown("")
    st.info(t.get("ngram_tfidf_note", "💡 Fitur N-Gram diekstrak menggunakan **TF-IDF Vectorizer** yang mengukur kepentingan setiap N-Gram dalam dokumen relatif terhadap seluruh korpus."))

    # ── Configuration & Page Navigation ──
    st.markdown("---")
    st.markdown(f"##### ⚙️ {t.get('model_config', 'Konfigurasi Model')}")

    cfg_col, btn_col = st.columns([2, 1])
    with cfg_col:
        ngram_choice = st.selectbox(
            t.get("ngram_type", "Tipe N-Gram"),
            list(NGRAM_OPTIONS.keys()),
            index=list(NGRAM_OPTIONS.keys()).index(st.session_state.get("ngram_choice", "Unigram+Bigram (1,2)")),
            key="ngram_choice_select",
        )
        st.session_state.ngram_choice = ngram_choice

    # Check if we have extracted features in session state matching current choice
    extracted = st.session_state.get("ngram_extracted_features")
    has_extracted = (extracted is not None and extracted.get("ngram_choice") == ngram_choice)

    with btn_col:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        btn_extract = st.button(
            t.get("ngram_extract_btn", "⚡ Ekstrak Fitur N-Gram"),
            type="primary",
            use_container_width=True,
            key="btn_run_ngram_extraction"
        )

    if btn_extract:
        with st.spinner(t.get("ngram_extract_spinner", "⏳ Mengekstrak fitur N-Gram...")):
            ngram_range = NGRAM_OPTIONS[ngram_choice]
            vectorizer = TfidfVectorizer(
                ngram_range=ngram_range,
                max_features=50000,
                min_df=1,
                max_df=0.95,
                sublinear_tf=True
            )
            tfidf_matrix = vectorizer.fit_transform(df_proc["cleaned_text"])
            st.session_state.ngram_extracted_features = {
                "vectorizer": vectorizer,
                "tfidf_matrix": tfidf_matrix,
                "ngram_choice": ngram_choice,
                "ngram_range": ngram_range,
                "feature_names": vectorizer.get_feature_names_out(),
            }
        st.toast(t.get("ngram_extract_success", "✅ Ekstraksi N-Gram selesai!"), icon="🎉")
        st.rerun()

    # ── Pre-training Feature Analysis & Stats ──
    st.markdown("---")
    
    if not has_extracted:
        if extracted is None:
            st.warning(t.get("ngram_not_extracted", "⚠️ Fitur N-Gram belum diekstrak. Silakan lakukan ekstraksi terlebih dahulu."))
        else:
            st.warning(t.get("ngram_choice_changed", "⚠️ Konfigurasi N-Gram berubah. Silakan lakukan ekstraksi kembali."))
        st.info("💡 Klik tombol **" + t.get("ngram_extract_btn", "⚡ Ekstrak Fitur N-Gram") + "** di atas untuk memulai proses ekstraksi fitur TF-IDF berdasarkan konfigurasi N-Gram yang dipilih.")
    else:
        try:
            vectorizer = extracted["vectorizer"]
            tfidf_matrix = extracted["tfidf_matrix"]
            feature_names = extracted["feature_names"]
            ngram_range = extracted["ngram_range"]
            
            st.success(t.get("ngram_extract_success", "✅ Ekstraksi N-Gram selesai! Hasil siap digunakan untuk melatih model."))

            st.markdown(f"##### 📊 {t.get('ngram_feature_info', 'Informasi Fitur')} ({ngram_choice})")

            fi1, fi2 = st.columns(2)
            fi1.metric(t.get("ngram_range_label", "N-Gram Range"), str(ngram_range))
            fi2.metric(t.get("total_features", "Total Fitur"), f"{len(feature_names):,}")

            # Overall top terms (corpus-wide average TF-IDF score)
            st.markdown("")
            st.markdown("##### 🏆 Fitur N-Gram Teratas di Dataset (Rata-rata TF-IDF)")
            
            mean_tfidf = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
            top_n_exp = st.slider(t.get("top_n_slider", "Jumlah fitur teratas"), 10, 30, 15, key="top_n_explore")

            top_indices_exp = np.argsort(mean_tfidf)[-top_n_exp:][::-1]
            top_features_exp = [feature_names[i] for i in top_indices_exp]
            top_scores_exp = [float(mean_tfidf[i]) for i in top_indices_exp]

            df_top_exp = pd.DataFrame({"Feature": top_features_exp, "Score": top_scores_exp})
            fig_exp = px.bar(
                df_top_exp, x="Score", y="Feature", orientation="h",
                color="Score", color_continuous_scale="Purples",
            )
            fig_exp.update_layout(
                yaxis=dict(autorange="reversed"),
                margin=dict(l=20, r=20, t=10, b=20),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False, height=max(350, top_n_exp * 25),
            )
            fig_exp.update_coloraxes(showscale=False)
            st.plotly_chart(fig_exp, use_container_width=True)

            # N-Gram distribution (Unigram, Bigram, Trigram lengths)
            st.markdown("---")
            st.markdown(f"##### 📈 {t.get('ngram_distribution', 'Distribusi Panjang N-Gram')}")
            word_counts = [len(f.split()) for f in feature_names]
            ngram_dist = pd.Series(word_counts).value_counts().sort_index()
            ngram_labels = {1: "Unigram", 2: "Bigram", 3: "Trigram"}

            dist_df = pd.DataFrame({
                "Tipe": [ngram_labels.get(k, f"{k}-gram") for k in ngram_dist.index],
                "Jumlah": ngram_dist.values,
            })
            fig_dist = px.bar(
                dist_df, x="Tipe", y="Jumlah",
                color="Tipe", color_discrete_sequence=["#667eea", "#764ba2", "#f093fb"],
            )
            fig_dist.update_layout(
                showlegend=False, margin=dict(l=20, r=20, t=30, b=20),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_dist, use_container_width=True)

            # Proceed to Latih Model CTA
            st.markdown("---")
            c_space, c_btn = st.columns([2, 1])
            with c_btn:
                if st.button("Lanjut ke Latih Model 🚀", type="primary", use_container_width=True, key="btn_goto_train_from_ngram"):
                    st.session_state.current_page = f"🚀 {t.get('nav_train', 'Latih Model')}"
                    st.rerun()

        except Exception as e:
            st.error(f"Gagal melakukan visualisasi N-Gram: {e}")

    # ── N-Gram Performance Comparison ──
    st.markdown("---")
    st.markdown(f"##### 📊 {t.get('compare_title', 'Bandingkan N-Gram')}")
    st.markdown(f"_{t.get('compare_desc', 'Membandingkan performa semua konfigurasi N-Gram untuk menemukan yang terbaik.')}_")

    if st.button(t["compare_btn"], use_container_width=True, type="secondary", key="btn_compare_ngram_page"):
        with st.spinner(t["compare_spinner"]):
            from model import compare_ngrams
            test_size = st.session_state.get("test_size", 0.2)
            comparison = compare_ngrams(
                df_proc["cleaned_text"], df_proc["sentiment"], test_size=test_size,
            )
            st.session_state.ngram_comparison = comparison
        st.toast(t["compare_success"], icon="📊")
        st.rerun()

    comp = st.session_state.get("ngram_comparison")
    if comp is not None:
        st.markdown("")
        st.dataframe(comp, use_container_width=True)

        fig_comp = px.bar(
            comp.melt(id_vars=["N-Gram"], value_vars=["Accuracy", "Precision", "Recall", "F1-Score"]),
            x="N-Gram", y="value", color="variable", barmode="group",
            labels={"value": t["score_label"], "variable": t["metric_label"]},
            color_discrete_sequence=["#667eea", "#764ba2", "#f093fb", "#10b981"],
        )
        fig_comp.update_layout(
            margin=dict(l=20, r=20, t=30, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        best_idx = comp["F1-Score"].idxmax()
        best_ngram_name = comp.loc[best_idx, "N-Gram"]
        best_f1 = comp.loc[best_idx, "F1-Score"]
        st.success(f"🏆 **{t.get('best_ngram', 'N-Gram Terbaik')}:** {best_ngram_name} — F1-Score: {best_f1:.2f}%")

        if st.button(f"Gunakan {best_ngram_name} sebagai Konfigurasi Terpilih", use_container_width=True):
            st.session_state.ngram_choice = best_ngram_name
            st.rerun()

    # ── Post-Training Feature Importance (Requires Trained Model) ──
    st.markdown("---")
    st.markdown(f"##### 🎯 {t.get('top_features', 'Top N-Gram Features per Class')}")
    
    result = st.session_state.get("model_result")
    if result is not None:
        current_range = NGRAM_OPTIONS[ngram_choice]
        model_range = result.get("ngram_range")
        if model_range == current_range:
            model = result["model"]
            feature_names = result["feature_names"]
            labels = result["labels"]

            top_n = st.slider(t.get("top_n_slider", "Jumlah fitur teratas per kelas"), 10, 30, 15, key="top_n_class")

            tabs = st.tabs(labels)
            for tab, label in zip(tabs, labels):
                with tab:
                    label_idx = list(model.classes_).index(label)
                    if hasattr(model, "feature_log_prob_"):
                        scores = model.feature_log_prob_[label_idx]
                    else:
                        scores = np.zeros(len(feature_names))

                    top_indices = np.argsort(scores)[-top_n:][::-1]
                    top_features = [feature_names[i] for i in top_indices]
                    top_scores = [float(scores[i]) for i in top_indices]

                    df_top = pd.DataFrame({"Feature": top_features, "Score": top_scores})
                    fig = px.bar(
                        df_top, x="Score", y="Feature", orientation="h",
                        color="Score", color_continuous_scale="Purples",
                    )
                    fig.update_layout(
                        yaxis=dict(autorange="reversed"),
                        margin=dict(l=20, r=20, t=10, b=20),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        showlegend=False, height=max(350, top_n * 25),
                    )
                    fig.update_coloraxes(showscale=False)
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(f"💡 Model saat ini dilatih menggunakan konfigurasi N-Gram {model_range}. Silakan latih ulang model dengan konfigurasi {ngram_choice} untuk memperbarui visualisasi pentingnya fitur.")
    else:
        st.info("💡 Model belum dilatih. Silakan latih model terlebih dahulu untuk melihat visualisasi kontribusi fitur N-Gram (Feature Importance) terhadap setiap kelas sentimen.")
