import streamlit as st
from preprocessing import preprocess_dataframe
import textwrap


def render(t):
    """Render the Preprocessing page."""
    st.markdown(f"### 🔧 {t.get('nav_preprocessing', 'Preprocessing')}")
    st.markdown(f"_{t.get('preprocess_page_desc', 'Pipeline pembersihan teks untuk mempersiapkan data sebelum klasifikasi.')}_")

    # Check raw data existence
    df_raw = st.session_state.get("df_raw")
    if df_raw is None or len(df_raw) == 0:
        from views import redirect_to_upload
        redirect_to_upload(t)
        return

    # ── Pipeline Steps ──
    st.markdown(f"##### 🔄 {t.get('pipeline_title', 'Pipeline Preprocessing')}")

    steps = [
        ("1", "Case Folding", t.get("step_casefolding", "Mengubah semua teks menjadi huruf kecil (lowercase).")),
        ("2", "Normalisasi Karakter", t.get("step_normalize", "Menormalkan karakter berulang: 'baguuuus' → 'bagus'.")),
        ("3", "Pembersihan Teks", t.get("step_cleaning", "Menghapus URL, mention, hashtag, emoji, angka, dan karakter spesial.")),
        ("4", "Normalisasi Slang", t.get("step_slang", "Mengubah kata slang/singkatan ke bentuk baku menggunakan kamus.")),
        ("5", "Penanganan Negasi", t.get("step_negation", "Menggabungkan kata negasi dengan kata berikutnya: 'tidak bagus' → 'tidak_bagus'.")),
        ("6", "Stopword Removal", t.get("step_stopword", "Menghapus kata-kata umum yang tidak bermakna, dengan tetap menyimpan kata sentimen.")),
        ("7", "Stemming", t.get("step_stemming", "Mengubah kata ke bentuk dasar menggunakan PySastrawi (opsional).")),
    ]

    cols = st.columns(4)
    for i, (num, title, desc) in enumerate(steps):
        with cols[i % 4]:
            st.markdown(textwrap.dedent(f"""
                <div class="glass-card" style="padding:18px; margin-bottom:12px; min-height:130px;">
                    <div style="display:flex; align-items:center; gap:10px; margin-bottom:8px;">
                        <span class="step-badge">{num}</span>
                        <strong style="font-size:.88rem;">{title}</strong>
                    </div>
                    <p style="opacity:.7; font-size:.82rem; margin:0; line-height:1.4;">{desc}</p>
                </div>
            """), unsafe_allow_html=True)

    st.markdown("---")

    # ── Configuration & Execution ──
    st.markdown(f"##### ⚙️ {t.get('preprocess_settings', 'Pengaturan Preprocessing')}")
    
    c1, c2, c3 = st.columns([1.3, 1.3, 1.1])
    with c1:
        use_stemming = st.checkbox(
            t.get("use_stemming", "Gunakan Stemming (PySastrawi)"),
            value=st.session_state.get("use_stemming", True),
            key="prep_use_stemming",
            help="Mengubah kata ke bentuk dasarnya. Proses ini membutuhkan waktu tambahan.",
        )
        st.session_state.use_stemming = use_stemming
    with c2:
        use_stopwords = st.checkbox(
            t.get("use_stopwords", "Gunakan Stopword Removal"),
            value=st.session_state.get("use_stopwords", True),
            key="prep_use_stopwords",
            help="Menghapus kata-kata umum yang kurang bermakna untuk analisis sentimen.",
        )
        st.session_state.use_stopwords = use_stopwords
    with c3:
        st.markdown("<div style='height: 4px;'></div>", unsafe_allow_html=True)
        btn_preprocess = st.button(
            t.get("start_preprocess_btn", "⚡ Mulai Preprocessing Teks"),
            type="primary",
            use_container_width=True,
            key="start_preprocess",
        )

    if btn_preprocess:
        with st.spinner(t.get("preprocess_spinner", "⏳ Preprocessing teks...")):
            df_proc = preprocess_dataframe(
                df_raw, 
                use_stemming=use_stemming, 
                use_stopwords=use_stopwords
            )
            st.session_state.df_processed = df_proc
            # Clear previous trained model and extracted features because the preprocessing has changed
            st.session_state.model_result = None
            st.session_state.ngram_comparison = None
            st.session_state.ngram_extracted_features = None
        st.toast(t.get("preprocess_success", "✅ Preprocessing selesai!"), icon="🎉")
        st.rerun()

    # ── Before/After Comparison ──
    df_proc = st.session_state.get("df_processed")
    if df_proc is None:
        st.info("💡 " + t.get("preprocess_hint", "Klik tombol **Mulai Preprocessing Teks** di atas untuk memproses data ulasan."))
        return

    st.markdown("---")
    st.markdown(f"##### 📝 {t['before_after']}")

    # Stats row
    total_words_before = df_proc["review_text"].apply(lambda x: len(str(x).split())).sum()
    total_words_after = df_proc["cleaned_text"].apply(lambda x: len(str(x).split())).sum()
    vocab_before = len(set(" ".join(df_proc["review_text"].astype(str)).split()))
    vocab_after = len(set(" ".join(df_proc["cleaned_text"]).split()))

    s1, s2, s3, s4 = st.columns(4)
    s1.metric(t.get("words_before", "Total Kata (Sebelum)"), f"{total_words_before:,}")
    s2.metric(t.get("words_after", "Total Kata (Sesudah)"), f"{total_words_after:,}")
    s3.metric(t.get("vocab_before", "Vocabulary (Sebelum)"), f"{vocab_before:,}")
    s4.metric(t.get("vocab_after", "Vocabulary (Sesudah)"), f"{vocab_after:,}")

    st.markdown("---")

    # Comparison table showing intermediate steps
    cols_to_use = [
        "ulasan_asli", "case_folding", "cleaning", "normalisasi", 
        "tokenisasi", "stopword_removal", "stemming", "cleaned_text"
    ]
    
    # Fallback/robust logic to prevent crashes if session state contains old dataframe format
    if not all(col in df_proc.columns for col in cols_to_use):
        fallback_df = df_proc.copy()
        if "review_text" in fallback_df.columns:
            fallback_df["ulasan_asli"] = fallback_df["review_text"]
        for col in cols_to_use:
            if col not in fallback_df.columns:
                fallback_df[col] = fallback_df["cleaned_text"] if "cleaned_text" in fallback_df.columns else ""
        compare_df = fallback_df[cols_to_use].copy()
    else:
        compare_df = df_proc[cols_to_use].copy()
        
    compare_df.columns = [
        t.get("original_review", "Ulasan Asli"),
        "Case Folding",
        "Cleaning",
        "Normalisasi",
        "Tokenisasi",
        "Stopword Removal",
        "Stemming",
        "Hasil"
    ]
    st.dataframe(compare_df, use_container_width=True, height=450)

    # Proceed to next page CTA
    st.markdown("")
    c_left, c_right = st.columns([2, 1])
    with c_right:
        if st.button(
            "Lanjut ke Ekstraksi N-Gram 📐",
            type="primary",
            use_container_width=True,
            key="go_to_ngram_from_prep",
        ):
            st.session_state.current_page = f"📐 {t.get('nav_ngram', 'Ekstraksi N-Gram')}"
            st.rerun()
