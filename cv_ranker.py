import streamlit as st
import fitz  # PyMuPDF
import pandas as pd
import re
import string
import spacy
from sentence_transformers import SentenceTransformer, util


# 1. Load AI Models

@st.cache_resource
def load_nlp_models():
    # SBERT for understanding meaning (Semantic)
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
    try:
        # Spacy for language structure (NLP)
        nlp_model = spacy.load("en_core_web_md")
    except:
        st.error("Please install spacy model: en_core_web_md")
        return None, None
    return sbert_model, nlp_model

sbert_model, nlp = load_nlp_models()


# 2. Data cleaning and skill extraction 


def extract_text_from_pdf(file):
    # Read and extract text from uploaded PDF
    doc = fitz.open(stream=file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def clean_text(text):
    # Convert to lowercase and remove emails, links, and punctuation
    text = text.lower()
    text = re.sub(r'\S*@\S*\s?', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_dynamic_skills(text):
    # Use NLP to find nouns/technical terms in Job Description
    doc = nlp(text)
    # Filter out common words that are not skills
    stop_technical = ['team', 'candidate', 'experience', 'insights', 'skills', 'business']
    
    # Extract only important keywords (Nouns and Proper Nouns)
    keywords = [token.text.lower() for token in doc 
                if token.pos_ in ['PROPN', 'NOUN'] and not token.is_stop 
                and len(token.text) > 2 and token.text.lower() not in stop_technical]
    return list(set(keywords))


# 3. UI

st.set_page_config(page_title="Technical AI Ranker", layout="wide")
st.title("🚀 Precision Technical Resume Ranking")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Job Description")
    jd_input = st.text_area("Paste JD here...", height=200)

with col2:
    st.subheader("Upload Resumes")
    uploaded_files = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)


# 4. RANKING LOGIC (80/20 Rule)

if st.button("Rank Resumes") and jd_input and uploaded_files:
    with st.spinner("Analyzing Technical Depth..."):
        # Step 1: Get Target Skills from JD
        detected_skills = extract_dynamic_skills(jd_input)
        st.write(f"**Target Technical Skills:** {', '.join(detected_skills)}")
        
        # Step 2: Prepare JD for AI processing
        cleaned_jd = clean_text(jd_input)
        jd_embedding = sbert_model.encode(cleaned_jd)
        
        results = []
        for file in uploaded_files:
            # Step 3: Extract and Clean Resume text
            content = extract_text_from_pdf(file)
            cleaned_resume = clean_text(content)
            
            # SCORE A: Semantic Similarity (20% Weight)
            resume_embedding = sbert_model.encode(cleaned_resume)
            sem_score = util.cos_sim(jd_embedding, resume_embedding).item()
            
            # SCORE B: Technical Skill Matching (80% Weight)
            found_skills = [skill for skill in detected_skills if re.search(r'\b' + re.escape(skill) + r'\b', cleaned_resume)]
            skill_score = len(found_skills) / len(detected_skills) if detected_skills else 0
            
            # Step 4: Final Hybrid Calculation
            final_score = (sem_score * 0.2) + (skill_score * 0.8)
            
            results.append({
                "Candidate": file.name,
                "Final Score": round(final_score, 4),
                "Skills Found": len(found_skills)
            })
            
        # Step 5: Sort and display results
        df_res = pd.DataFrame(results).sort_values(by="Final Score", ascending=False)
        st.success("Ranking Complete!")
        st.table(df_res)