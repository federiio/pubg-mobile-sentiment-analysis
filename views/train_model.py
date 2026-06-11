"""Train Model Page — dedicated page for model training with config."""
import streamlit as st
from model import build_model, save_model, NGRAM_OPTIONS
import textwrap


def render(t):
    """Render the Train Model page."""
    st.markdown(f"### 🚀 {t.get('nav_train', 'Latih Model')}")
    st.markdown(f"_{t.get('train_page_desc', 'Konfigurasi parameter dan latih model Naïve Bayes untuk klasifikasi sentimen.')}_")

    # 3. Check if N-Gram features are extracted and match current choice
    ngram_choice = st.session_state.get("ngram_choice", "Unigram+Bigram (1,2)")
    extracted = st.session_state.get("ngram_extracted_features")
    if extracted is None or extracted.get("ngram_choice") != ngram_choice:
        from views import redirect_to_ngram
        message_key = "ngram_choice_changed" if extracted is not None else "ngram_not_extracted"
        redirect_to_ngram(t, message_key=message_key)
        return

    df_proc = st.session_state.get("df_processed")

    # ── Model Configuration Status ──
    st.markdown(f"##### ⚙️ {t.get('current_config', 'Konfigurasi Model')}")

    use_stemming = st.session_state.get("use_stemming", True)
    use_stopwords = st.session_state.get("use_stopwords", True)

    cfg1, cfg2, cfg3, cfg4 = st.columns(4)
    with cfg1:
        st.text_input(
            t.get("ngram_type", "Tipe N-Gram"),
            value=ngram_choice,
            disabled=True,
            key="train_ngram_display",
            help="Status N-Gram dikonfigurasi di menu Ekstraksi N-Gram.",
        )
    with cfg2:
        stemming_label = "✅ Aktif (Dari Preprocessing)" if use_stemming else "❌ Off (Dari Preprocessing)"
        st.text_input(
            "Stemming",
            value=stemming_label,
            disabled=True,
            key="train_stemming_display",
            help="Status stemming ditentukan saat proses preprocessing dilakukan.",
        )
    with cfg3:
        stopwords_label = "✅ Aktif (Dari Preprocessing)" if use_stopwords else "❌ Off (Dari Preprocessing)"
        st.text_input(
            t.get("stopwords_label", "Stopword Removal"),
            value=stopwords_label,
            disabled=True,
            key="train_stopwords_display",
            help="Status stopword removal ditentukan saat proses preprocessing dilakukan.",
        )
    with cfg4:
        test_pct = st.slider(
            t.get("test_size", "Test Size (%)"),
            10, 40,
            int(st.session_state.get("test_size", 0.2) * 100),
            5,
            key="train_test_slider",
        )
        st.session_state.test_size = test_pct / 100

    col_space, col_link = st.columns([2, 1])
    with col_link:
        if st.button("Ubah Konfigurasi N-Gram 📐", type="secondary", use_container_width=True, key="btn_goto_ngram"):
            st.session_state.current_page = f"📐 {t.get('nav_ngram', 'Ekstraksi N-Gram')}"
            st.rerun()

    # ── Config Summary ──
    st.markdown("---")
    sum1, sum2, sum3, sum4, sum5 = st.columns(5)
    sum1.metric(t.get("total_reviews", "Total Review"), f"{len(df_proc):,}")
    sum2.metric(t.get("ngram_label", "N-Gram"), ngram_choice.split(" ")[0])
    sum3.metric("Stemming", "✅ Aktif" if use_stemming else "❌ Off")
    sum4.metric(t.get("stopwords_label", "Stopwords"), "✅ Aktif" if use_stopwords else "❌ Off")
    sum5.metric(t.get("test_size", "Test Size"), f"{test_pct}%")

    st.markdown("---")

    # ── Training Action ──
    st.markdown(textwrap.dedent(f"""
        <div class="glass-card" style="padding:22px; margin-bottom: 20px;">
            <h4>🧠 {t.get('train_model_title', 'Latih Model Naïve Bayes')}</h4>
            <p style="opacity:.7; font-size:.85rem;">{t.get('train_model_desc', 'Melatih model Complement Naïve Bayes dengan GridSearchCV untuk menemukan hyperparameter optimal.')}</p>
        </div>
    """), unsafe_allow_html=True)

    if st.button(t["train_btn"], use_container_width=True, type="primary", key="train_main"):
        with st.spinner(t["train_spinner"]):
            ngram_range = extracted["ngram_range"]
            tfidf_matrix = extracted["tfidf_matrix"]
            vectorizer = extracted["vectorizer"]
            result = build_model(
                None, df_proc["sentiment"],
                ngram_range=ngram_range, test_size=st.session_state.test_size,
                tfidf_matrix=tfidf_matrix, vectorizer=vectorizer,
            )
            st.session_state.model_result = result
            save_model(result["model"], result["vectorizer"])
        st.toast(t["train_success"], icon="🎉")
        st.rerun()

    # ── Quick Results ──
    result = st.session_state.get("model_result")
    if result is not None:
        st.markdown("---")
        st.success(f"✅ {t.get('model_trained', 'Model berhasil dilatih!')}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{result['accuracy']*100:.2f}%")
        m2.metric("Precision", f"{result['precision']*100:.2f}%")
        m3.metric("Recall", f"{result['recall']*100:.2f}%")
        m4.metric("F1-Score", f"{result['f1_score']*100:.2f}%")

        st.info(t.get("train_done_hint", "💡 Lihat hasil detail di menu **📋 Evaluasi Model** atau coba prediksi di **🔮 Prediksi**."))
        
        col_space2, col_eval_btn = st.columns([2, 1])
        with col_eval_btn:
            if st.button("Jelajahi Evaluasi Model Selengkapnya 📋", type="primary", use_container_width=True, key="btn_goto_eval"):
                st.session_state.current_page = f"📋 {t.get('nav_evaluation', 'Evaluasi Model')}"
                st.rerun()
