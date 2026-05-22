import streamlit as st
import numpy as np
import pandas as pd
from PyPDF2 import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util
import re
import base64
import math

#  PAGE CONFIG 
st.set_page_config(
    page_title="Smart Resume Ranking System",
    layout="centered"
)

# SESSION 
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False

#  BACKGROUND 
def get_base64_bg(image_path):
    try:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except:
        return None

bg_image = get_base64_bg("images.jpeg")

if bg_image:
    st.markdown(f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpeg;base64,{bg_image}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    </style>
    """, unsafe_allow_html=True)

#  STYLING 
st.markdown("""
<style>
h1, h2, h3 {
    color: cyan;
    text-shadow: 2px 2px 8px black;
}
.stButton>button {
    background: linear-gradient(90deg, cyan, magenta);
    color: black;
    font-weight: bold;
    border-radius: 12px;
}
.stTextArea textarea,
.stNumberInput input {
    background-color: rgba(0,0,0,0.65);
    color: white;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>Smart Resume Ranking System</h1>", unsafe_allow_html=True)

#  MODEL LOADING 
@st.cache_resource
def load_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

try:
    model = load_model()
except Exception as e:
    st.error(" Model loading failed. Delete HuggingFace cache and retry.")
    st.stop()

# ------------------ FUNCTIONS ------------------
def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    return " ".join(page.extract_text() or "" for page in reader.pages).lower()

def extract_skills(text):
    return set(re.findall(r"[a-zA-Z]+", text.lower()))

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

#  INPUT 
job_desc = st.text_area("📄 Enter Job Description")

vacancies = st.number_input(
    "Number of Vacancies",
    min_value=1,
    value=1
)

resumes = st.file_uploader(
    "Upload Resumes (PDF)",
    type=["pdf"],
    accept_multiple_files=True
)

#  ANALYZE 
if st.button(" Analyze Resumes"):

    if not resumes:
        st.warning(" Please upload at least one resume")
        st.stop()

    if not job_desc.strip():
        st.warning(" Please enter job description")
        st.stop()

    st.session_state.analyzed = True

    progress = st.progress(0)
    status = st.empty()

    resume_texts = []
    resume_names = []
    resume_bytes = {}

    #  READ 
    status.text("Reading resumes...")
    for i, r in enumerate(resumes):
        resume_texts.append(extract_text(r))
        resume_names.append(r.name)
        resume_bytes[r.name] = r.getvalue()
        progress.progress(int((i + 1) / len(resumes) * 20))

    #  BM25 
    status.text("Calculating BM25...")
    tokenized_resumes = [text.split() for text in resume_texts]
    bm25 = BM25Okapi(tokenized_resumes)
    bm25_raw = bm25.get_scores(job_desc.split())
    bm25_percent = np.array([sigmoid(x) * 100 for x in bm25_raw])
    progress.progress(45)

    # SBERT 
    status.text("Semantic matching...")
    jd_embedding = model.encode(job_desc, convert_to_tensor=True)
    resume_embeddings = model.encode(resume_texts, convert_to_tensor=True)
    sbert_percent = util.cos_sim(jd_embedding, resume_embeddings)[0].cpu().numpy() * 100
    progress.progress(70)

    # SKILLS 
    status.text("Skill matching...")
    jd_skills = extract_skills(job_desc)
    skill_percent = []

    for text in resume_texts:
        matched = len(jd_skills & extract_skills(text))
        skill_percent.append((matched / len(jd_skills)) * 100 if jd_skills else 0)

    progress.progress(85)

    #  FINAL 
    status.text("Finalizing...")
    final_score = (
        0.4 * bm25_percent +
        0.4 * sbert_percent +
        0.2 * np.array(skill_percent)
    )

    progress.progress(100)
    status.text(" Done")

    df = pd.DataFrame({
        "Resume": resume_names,
        "BM25 %": bm25_percent.round(2),
        "SBERT %": sbert_percent.round(2),
        "Skill Match %": np.round(skill_percent, 2),
        "Final Score %": final_score.round(2)
    }).sort_values("Final Score %", ascending=False).reset_index(drop=True)

    df.insert(0, "Rank", range(1, len(df) + 1))

    st.session_state.df = df
    st.session_state.resume_bytes = resume_bytes

#  RESULTS 
if st.session_state.analyzed:

    st.success(" Resume Ranking Completed")
    st.dataframe(st.session_state.df, use_container_width=True)

    st.markdown("##  Selected Resumes")
    top_df = st.session_state.df.head(vacancies)
    st.dataframe(top_df, use_container_width=True)

    st.markdown("## 📥 Download Resume")

    selected_resume = st.selectbox(
        "Choose resume",
        top_df["Resume"].tolist()
    )

    st.download_button(
        label="Download Resume",
        data=st.session_state.resume_bytes[selected_resume],
        file_name=selected_resume,
        mime="application/pdf"
    )

    if st.button(" Re-Analyze"):
        st.session_state.analyzed = False
        st.rerun()