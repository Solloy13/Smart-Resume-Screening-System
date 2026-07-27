# Run with: streamlit run app.py
import streamlit as st
import pickle
import sys
import re
import pandas as pd
import matplotlib.pyplot as plt
import pdfplumber
from PIL import Image
from docx import Document as DocxDocument
from sentence_transformers import util

sys.path.insert(0, '.')
from preprocessing import clean_text
from matcher import match_resume

# ─────────────────────────────────────────────
# Config / thresholds
# ─────────────────────────────────────────────
CONFIDENCE_WARNING_THRESHOLD = 70   # below this, flag "low confidence, review manually"
MATCH_ALTERNATIVE_THRESHOLD = 70    # below this match score, show alternative role suggestions
TOP_K_PREDICTIONS = 3

# Very small stopword list — good enough for lightweight keyword extraction.
# Not meant to replace a real NLP pipeline, just to filter obvious noise words.
STOPWORDS = {
    'the', 'and', 'for', 'with', 'that', 'this', 'from', 'have', 'has',
    'are', 'was', 'were', 'will', 'you', 'your', 'our', 'their', 'able',
    'into', 'about', 'over', 'such', 'also', 'more', 'most', 'other',
    'than', 'then', 'them', 'they', 'been', 'being', 'per', 'via', 'etc',
    'including', 'related', 'using', 'used', 'use', 'work', 'working',
    'years', 'year', 'experience', 'experienced', 'strong', 'excellent',
    'ability', 'skills', 'skill', 'responsibilities', 'requirements',
    'required', 'preferred', 'candidate', 'candidates', 'role', 'roles',
    'job', 'company', 'team', 'looking', 'seeking', 'must', 'should',
}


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
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    with open('svm.pkl', 'rb') as f:
        clf = pickle.load(f)
    return tfidf, le, clf

tfidf, le, clf = load_models()

# Detect once whether this SVM was trained with probability=True.
# If not, the app still works — it just quietly falls back to predict()-only mode
# instead of crashing, and skips confidence/top-3/alternatives.
SVM_HAS_PROBA = hasattr(clf, 'predict_proba')


# ─────────────────────────────────────────────
# Text extraction helpers
# ─────────────────────────────────────────────
def extract_text_from_file(uploaded_file):
    """Extract plain text from PDF, DOCX, or image file.

    Wrapped in try/except per format so a single corrupted or invalid file
    (bad PDF structure, malformed DOCX, unreadable image) is skipped with a
    warning instead of crashing the whole app — important for the multi-file
    upload path where one bad file among many shouldn't take everything down.
    """
    name = uploaded_file.name.lower()

    if name.endswith('.pdf'):
        try:
            with pdfplumber.open(uploaded_file) as pdf:
                text = ' '.join(page.extract_text() or '' for page in pdf.pages)
            return text.strip()
        except Exception:
            st.warning(
                f'"{uploaded_file.name}" could not be read — it may be corrupted '
                'or not a valid PDF. Skipped.'
            )
            return ''

    elif name.endswith('.docx'):
        try:
            doc = DocxDocument(uploaded_file)
            text = ' '.join(para.text for para in doc.paragraphs if para.text.strip())
            return text.strip()
        except Exception:
            st.warning(
                f'"{uploaded_file.name}" could not be read — it may be corrupted '
                'or not a valid DOCX. Skipped.'
            )
            return ''

    elif name.endswith('.doc'):
        st.warning(f'"{uploaded_file.name}" is a legacy .doc file. Please save it as .docx and re-upload.')
        return ''

    elif uploaded_file.type and uploaded_file.type.startswith('image/'):
        try:
            image = Image.open(uploaded_file)
            text = pytesseract.image_to_string(image)
            return text.strip()
        except Exception:
            st.warning(f'"{uploaded_file.name}" could not be read as an image. Skipped.')
            return ''

    return ''


# ─────────────────────────────────────────────
# Classification helpers — confidence + top-K
# ─────────────────────────────────────────────
def classify_with_confidence(cleaned_text, top_k=TOP_K_PREDICTIONS):
    """
    Returns a list of (label, confidence_pct) tuples, sorted highest first.
    If the loaded SVM wasn't trained with probability=True, falls back to a
    single hard prediction with confidence=None.
    """
    vector = tfidf.transform([cleaned_text])

    if not SVM_HAS_PROBA:
        pred_idx = clf.predict(vector)[0]
        pred_label = le.inverse_transform([pred_idx])[0]
        return [(pred_label, None)], vector

    probs = clf.predict_proba(vector)[0]
    top_idx = probs.argsort()[::-1][:top_k]
    top_labels = le.inverse_transform(top_idx)
    top_probs = probs[top_idx] * 100
    return list(zip(top_labels, top_probs)), vector


def match_quality_label(score):
    """Feature 8 — turn a raw percentage into a human-readable interpretation."""
    if score >= 90:
        return 'Excellent Match', 'success'
    elif score >= 70:
        return 'Good Match', 'success'
    elif score >= 50:
        return 'Moderate Match', 'warning'
    else:
        return 'Poor Match', 'error'


def extract_keywords(text, top_n=20):
    """
    Lightweight keyword extraction for the skill-gap comparison.
    This is intentionally simple (word frequency, not a trained skill-extraction
    model) — flagged as a limitation/future-work item in the thesis.
    """
    words = re.findall(r'\b[a-zA-Z][a-zA-Z0-9+.#-]{2,}\b', text.lower())
    words = [w for w in words if w not in STOPWORDS]
    freq = pd.Series(words).value_counts()
    return set(freq.head(top_n).index)


def skill_gap(resume_text, jd_text, top_n=20):
    """Returns (matched_skills, missing_skills) as sorted lists."""
    resume_kw = extract_keywords(resume_text, top_n=top_n)
    jd_kw = extract_keywords(jd_text, top_n=top_n)
    matched = sorted(resume_kw & jd_kw)
    missing = sorted(jd_kw - resume_kw)
    return matched, missing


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
                # Classification — TF-IDF + SVM, with confidence + top-K
                cleaned = clean_text(resume_input)
                predictions, _ = classify_with_confidence(cleaned)
                pred_label, confidence = predictions[0]

                # Similarity — sentence-transformers semantic cosine similarity
                sim_score = match_resume(resume_input, jd_input, model=sentence_model)
                jd_word_count = len(jd_input.strip().split())

                # Skill gap
                matched_skills, missing_skills = skill_gap(resume_input, jd_input)

            st.subheader('Results')

            # ── Category + confidence ─────────────────
            m1, m2 = st.columns(2)
            m1.metric('Predicted Job Category', pred_label)
            if confidence is not None:
                m2.metric('Prediction Confidence', f'{confidence:.1f}%')
            else:
                m2.info('Confidence unavailable — model was not trained with probability=True.')

            # Low-confidence warning (Feature 9)
            if confidence is not None and confidence < CONFIDENCE_WARNING_THRESHOLD:
                st.warning(
                    f'Low confidence prediction ({confidence:.1f}%). '
                    'Please review this classification manually — the resume may not '
                    'closely match any single trained category.'
                )

            # Top-3 predictions (Feature 3)
            if confidence is not None and len(predictions) > 1:
                with st.expander('View top predicted categories'):
                    for i, (label, prob) in enumerate(predictions, start=1):
                        st.write(f'{i}. **{label}** — {prob:.1f}%')

            st.divider()

            # ── Match score + quality label ───────────
            quality_label, quality_style = match_quality_label(sim_score)
            m3, m4 = st.columns(2)
            m3.metric('Resume–Job Description Match Score', f'{sim_score}%')
            m4.metric('Match Quality', quality_label)

            if jd_word_count < 30:
                st.info('Tip: Your job description is very short. Add more details for a more accurate match score.')

            getattr(st, quality_style)(f'{quality_label} ({sim_score}%)')

            # Alternative role suggestions (Feature 5) when match is weak
            if sim_score < MATCH_ALTERNATIVE_THRESHOLD and confidence is not None:
                alt_labels = [label for label, _ in predictions[1:] if label != pred_label]
                if alt_labels:
                    st.info(
                        'Match score is below the recommended threshold ({}%). '
                        'Alternative roles this resume may suit better:\n\n'.format(MATCH_ALTERNATIVE_THRESHOLD)
                        + '\n'.join(f'- {label}' for label in alt_labels)
                    )

            # ── Skill gap analysis (Feature 7) ────────
            st.divider()
            st.subheader('Skill Gap Analysis')
            sg1, sg2 = st.columns(2)
            with sg1:
                st.markdown('**Matched Skills**')
                if matched_skills:
                    st.write(', '.join(matched_skills))
                else:
                    st.write('No overlapping keywords found.')
            with sg2:
                st.markdown('**Missing Skills** (present in JD, not found in resume)')
                if missing_skills:
                    st.write(', '.join(missing_skills))
                else:
                    st.write('No gaps detected.')
            st.caption(
                'Note: skill matching is based on the occurrence of matching keywords in both the resume and the job description '
                'so, the results should be used as a guide to assist recruiters not as a definitive assessment of '
                'a candidate's skill gaps.'
            )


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
                details_by_candidate = {}   # candidate name -> extra info for the expander

                for entry in resume_entries:
                    cleaned_resume = clean_text(entry['text'])

                    # Classification — TF-IDF + SVM, with confidence + top-K
                    predictions, _ = classify_with_confidence(cleaned_resume)
                    pred_label, confidence = predictions[0]

                    # Similarity — sentence-transformers semantic cosine similarity
                    resume_emb = sentence_model.encode(cleaned_resume, convert_to_tensor=True)
                    score = float(util.cos_sim(jd_emb, resume_emb)[0][0])
                    score_pct = score * 100

                    quality_label, _ = match_quality_label(score_pct)
                    low_conf_flag = (
                        confidence is not None and confidence < CONFIDENCE_WARNING_THRESHOLD
                    )

                    # Skill gap, per candidate
                    matched_skills, missing_skills = skill_gap(entry['text'], jd_multi)

                    # Alternative roles, per candidate, if match is weak
                    alt_labels = []
                    if score_pct < MATCH_ALTERNATIVE_THRESHOLD and confidence is not None:
                        alt_labels = [label for label, _ in predictions[1:] if label != pred_label]

                    results.append({
                        'Candidate': entry['name'],
                        'Predicted Category': pred_label,
                        'Confidence': f'{confidence:.1f}%' if confidence is not None else 'N/A',
                        'Prediction Confidence': 'Low Confidence ⚠️' if low_conf_flag else '',
                        'Match Quality': quality_label,
                        'Similarity Score': round(score, 4)
                    })

                    details_by_candidate[entry['name']] = {
                        'predictions': predictions,
                        'matched_skills': matched_skills,
                        'missing_skills': missing_skills,
                        'alt_labels': alt_labels,
                    }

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
                f'threshold of {threshold:.2f}. ⚠️ marks a low-confidence classification — '
                'worth a manual look.'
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

                # ── Per-candidate detail (Feature 3, 5, 7 for ranked candidates) ──
                st.markdown('#### Candidate Details')
                st.caption('Top predicted categories, alternative roles, and skill gap for each shortlisted candidate.')
                for _, row in df_filtered.iterrows():
                    name = row['Candidate']
                    detail = details_by_candidate.get(name, {})
                    with st.expander(f"{name} — {row['Predicted Category']} ({row['Confidence']})"):
                        preds = detail.get('predictions', [])
                        if preds and preds[0][1] is not None:
                            st.markdown('**Top predicted categories:**')
                            for i, (label, prob) in enumerate(preds, start=1):
                                st.write(f'{i}. {label} — {prob:.1f}%')

                        alt_labels = detail.get('alt_labels', [])
                        if alt_labels:
                            st.markdown('**Alternative roles this resume may suit better:**')
                            st.write(', '.join(alt_labels))

                        d1, d2 = st.columns(2)
                        with d1:
                            st.markdown('**Matched Skills**')
                            matched = detail.get('matched_skills', [])
                            st.write(', '.join(matched) if matched else 'None found.')
                        with d2:
                            st.markdown('**Missing Skills**')
                            missing = detail.get('missing_skills', [])
                            st.write(', '.join(missing) if missing else 'None detected.')

            # ── Show excluded candidates ──────────────
            df_excluded = df_sorted[df_sorted['Similarity Score'] < threshold]
            if not df_excluded.empty:
                with st.expander(f'View {len(df_excluded)} excluded candidate(s) below threshold'):
                    st.dataframe(df_excluded.reset_index(drop=True), use_container_width=True)
