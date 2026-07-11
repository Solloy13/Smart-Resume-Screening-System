# Run with: streamlit run app.py
import streamlit as st
import pickle
import sys
import re
import pandas as pd
import matplotlib.pyplot as plt
import pdfplumber
from PIL import Image
import pytesseract
from docx import Document as DocxDocument
from sentence_transformers import util

sys.path.insert(0, '.')
from src.preprocessing import clean_text
from src.matcher import match_resume

# ─────────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title='Smart Resume Screener',
    layout='wide'
)

# ─────────────────────────────────────────────
# Load models (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_sentence_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('all-MiniLM-L6-v2')

sentence_model = load_sentence_model()

@st.cache_resource
def load_models():
    with open('models/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('models/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    with open('models/svm.pkl', 'rb') as f:
        clf = pickle.load(f)
    return tfidf, le, clf

tfidf, le, clf = load_models()

# ─────────────────────────────────────────────
# Text extraction helpers
# ─────────────────────────────────────────────
def extract_text_from_file(uploaded_file):
    """Extract plain text from PDF, DOCX, or image file."""
    name = uploaded_file.name.lower()

    if name.endswith('.pdf'):
        with pdfplumber.open(uploaded_file) as pdf:
            text = ' '.join(page.extract_text() or '' for page in pdf.pages)
        return text.strip()

    elif name.endswith('.docx'):
        doc = DocxDocument(uploaded_file)
        text = ' '.join(para.text for para in doc.paragraphs if para.text.strip())
        return text.strip()

    elif name.endswith('.doc'):
        st.warning(f'"{uploaded_file.name}" is a legacy .doc file. Please save it as .docx and re-upload.')
        return ''

    elif uploaded_file.type and uploaded_file.type.startswith('image/'):
        image = Image.open(uploaded_file)
        text = pytesseract.image_to_string(image)
        return text.strip()

    return ''

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.title('Smart Resume Screening System')
st.markdown('Powered by NLP and Machine Learning')
st.divider()

# ─────────────────────────────────────────────
# TAB LAYOUT
# ─────────────────────────────────────────────
tab1, tab2 = st.tabs([' Single Resume Analysis', ' Multi-Resume Ranking'])


# ══════════════════════════════════════════════
# TAB 1 — Single Resume Analysis
# ══════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader('Candidate Resume')
        upload_option = st.radio(
            'Input method:',
            ['Paste text', 'Upload file'],
            horizontal=True,
            key='single_input_method'
        )

        if upload_option == 'Paste text':
            resume_input = st.text_area(
                'Paste the resume text here:',
                height=300,
                placeholder='e.g. Experienced Python developer with 3 years ...',
                key='single_paste'
            )
        else:
            uploaded_file = st.file_uploader(
                'Upload resume (PDF or DOCX):',
                type=['pdf', 'docx'],
                key='single_upload'
            )
            if uploaded_file:
                resume_input = extract_text_from_file(uploaded_file)
                if resume_input:
                    st.success('Text extracted successfully')
                else:
                    st.error('Could not extract text. Check the file and try again.')
            else:
                resume_input = ''

    with col2:
        st.subheader('Job Description')
        jd_input = st.text_area(
            'Paste the job description here:',
            height=300,
            placeholder='e.g. We are looking for a Data Scientist ...',
            key='single_jd'
        )

    st.divider()

    if st.button('Analyse Resume', type='primary', use_container_width=True, key='btn_single'):
        if not resume_input.strip():
            st.warning('Please paste or upload a resume.')
        elif not jd_input.strip():
            st.warning('Please paste a job description.')
        else:
            with st.spinner('Analysing...'):
                # Classification — TF-IDF + SVM
                cleaned = clean_text(resume_input)
                vector = tfidf.transform([cleaned])
                pred_idx = clf.predict(vector)[0]
                pred_label = le.inverse_transform([pred_idx])[0]

                # Similarity — sentence-transformers semantic cosine similarity
                sim_score = match_resume(resume_input, jd_input, model=sentence_model)
                jd_word_count = len(jd_input.strip().split())

            st.subheader('Results')
            m1, m2 = st.columns(2)
            m1.metric('Predicted Job Category', pred_label)
            m2.metric('Resume–Job Description Match Score', f'{sim_score}%')

            if jd_word_count < 30:
                st.info('Tip: Your job description is very short. Add more details for a more accurate match score.')

            if sim_score >= 60:
                st.success(f'Strong match! ({sim_score}%)')
            elif sim_score >= 35:
                st.warning(f'Moderate match ({sim_score}%)')
            else:
                st.error(f'Weak match ({sim_score}%)')


# ══════════════════════════════════════════════
# TAB 2 — Multi-Resume Ranking
# ══════════════════════════════════════════════
with tab2:
    st.subheader('Job Description')
    jd_multi = st.text_area(
        'Paste the job description here:',
        height=180,
        placeholder='e.g. We are looking for a Data Scientist with experience in Python ...',
        key='multi_jd'
    )

    st.divider()

    # ── Input method for resumes ──────────────────
    multi_input_method = st.radio(
        'How would you like to provide the resumes?',
        ['Upload files (PDF / DOCX)', 'Paste multiple resumes as text'],
        horizontal=True,
        key='multi_input_method'
    )

    resume_entries = []   # list of dicts: {'name': str, 'text': str}

    # ── Option A: File upload ─────────────────────
    if multi_input_method == 'Upload files (PDF / DOCX)':
        uploaded_files = st.file_uploader(
            'Upload resumes — you can select multiple files at once:',
            type=['pdf', 'docx'],
            accept_multiple_files=True,
            key='multi_upload'
        )

        if uploaded_files:
            st.info(f'{len(uploaded_files)} file(s) uploaded.')
            for uf in uploaded_files:
                text = extract_text_from_file(uf)
                if text.strip():
                    resume_entries.append({'name': uf.name, 'text': text})
                else:
                    st.warning(f'Could not extract text from "{uf.name}" — skipped.')

    # ── Option B: Paste multiple resumes ─────────────
    else:
        st.markdown(
            'Paste each resume below, separated by a line containing only `---` (three dashes). '
            'Add a label on the first line of each block, e.g. `Candidate: Alice`.'
        )
        pasted_block = st.text_area(
            'Paste resumes here:',
            height=350,
            placeholder=(
                'Candidate: Alice\n'
                'Experienced software engineer with 5 years ...\n'
                '---\n'
                'Candidate: Bob\n'
                'Data analyst with expertise in Python and SQL ...'
            ),
            key='multi_paste'
        )

        if pasted_block.strip():
            blocks = re.split(r'\n\s*---\s*\n', pasted_block.strip())
            for i, block in enumerate(blocks):
                lines = block.strip().splitlines()
                if lines and lines[0].lower().startswith('candidate:'):
                    label = lines[0].split(':', 1)[1].strip() or f'Candidate {i + 1}'
                    body = '\n'.join(lines[1:]).strip()
                else:
                    label = f'Candidate {i + 1}'
                    body = block.strip()

                if body:
                    resume_entries.append({'name': label, 'text': body})

        if resume_entries:
            st.info(f'{len(resume_entries)} resume(s) detected from pasted text.')

    # ── Threshold slider ──────────────────────────
    st.divider()
    threshold = st.slider(
        'Minimum similarity threshold (filter out weak matches)',
        min_value=0.0, max_value=1.0, value=0.20, step=0.01,
        help='Candidates with a similarity score below this value will be excluded from the shortlist.',
        key='threshold_slider'
    )

    # ── Run ranking ───────────────────────────────
    if st.button('Run Matching & Ranking', type='primary', use_container_width=True, key='btn_multi'):
        if not jd_multi.strip():
            st.warning('Please paste a job description first.')
        elif not resume_entries:
            st.warning('Please upload or paste at least one resume.')
        else:
            with st.spinner(f'Analysing {len(resume_entries)} resume(s)...'):

                # Encode job description once using sentence-transformers
                cleaned_jd = clean_text(jd_multi)
                jd_emb = sentence_model.encode(cleaned_jd, convert_to_tensor=True)

                results = []
                for entry in resume_entries:
                    cleaned_resume = clean_text(entry['text'])

                    # Classification — TF-IDF + SVM
                    resume_vector = tfidf.transform([cleaned_resume])
                    pred_idx = clf.predict(resume_vector)[0]
                    pred_label = le.inverse_transform([pred_idx])[0]

                    # Similarity — sentence-transformers semantic cosine similarity
                    resume_emb = sentence_model.encode(cleaned_resume, convert_to_tensor=True)
                    score = float(util.cos_sim(jd_emb, resume_emb)[0][0])

                    results.append({
                        'Candidate': entry['name'],
                        'Predicted Category': pred_label,
                        'Similarity Score': round(score, 4)
                    })

            # ── Ranking module ────────────────────────
            df = pd.DataFrame(results)
            df_sorted = df.sort_values('Similarity Score', ascending=False).reset_index(drop=True)
            df_filtered = df_sorted[df_sorted['Similarity Score'] >= threshold].copy()
            df_filtered.index = range(1, len(df_filtered) + 1)
            df_filtered.index.name = 'Rank'

            # ── Output: ranked shortlist ──────────────
            st.subheader('Ranked Shortlist')
            st.caption(
                f'{len(df_filtered)} of {len(df_sorted)} candidate(s) met the '
                f'threshold of {threshold:.2f}'
            )

            if df_filtered.empty:
                st.info('No candidates met the minimum threshold. Try lowering the slider.')
            else:
                def colour_score(val):
                    if val >= 0.60:
                        color = '#08ce37'   # green
                    elif val >= 0.35:
                        color = '#ffc400'   # amber
                    else:
                        color = '#ff0015'   # red
                    return f'background-color: {color}'

                styled_df = df_filtered.style.map(colour_score, subset=['Similarity Score'])
                st.dataframe(styled_df, use_container_width=True)

            # ── Show excluded candidates ──────────────
            df_excluded = df_sorted[df_sorted['Similarity Score'] < threshold]
            if not df_excluded.empty:
                with st.expander(f'View {len(df_excluded)} excluded candidate(s) below threshold'):
                    st.dataframe(df_excluded.reset_index(drop=True), use_container_width=True)