# src/matcher.py
from sentence_transformers import util
from src.preprocessing import clean_text

def match_resume(resume_text: str, jd_text: str, model=None) -> float:
    from sentence_transformers import SentenceTransformer
    if model is None:
        model = SentenceTransformer('all-MiniLM-L6-v2')

    cleaned_resume = clean_text(resume_text)
    cleaned_jd = clean_text(jd_text)

    resume_emb = model.encode(cleaned_resume, convert_to_tensor=True)
    jd_emb = model.encode(cleaned_jd, convert_to_tensor=True)

    score = util.cos_sim(resume_emb, jd_emb)
    return round(float(score[0][0]) * 100, 2)