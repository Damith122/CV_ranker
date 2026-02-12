import fitz  # PyMuPDF
import os
import pandas as pd
import re
import string
from sentence_transformers import SentenceTransformer, util

# --- 1. FUNCTIONS ---

def extract_text_from_pdf(pdf_path):
    """PDF එකකින් text වෙන් කරගැනීම"""
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        return text
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return ""

def clean_resume_text(text):
    """දත්ත පිරිසිදු කිරීම (Lowercasing, Removing Punctuation etc.)"""
    text = text.lower()
    text = re.sub(r'\S*@\S*\s?', '', text)  # Emails අයින් කිරීම
    text = re.sub(r'http\S+', '', text)      # URLs අයින් කිරීම
    text = re.sub(r'[%s]' % re.escape(string.punctuation), ' ', text) # ලකුණු අයින් කිරීම
    text = re.sub(r'\s+', ' ', text).strip() # හිස්තැන් අයින් කිරීම
    return text

def calculate_skill_match(text, skills):
    """CV එක තුළ අදාළ Keywords කොපමණ තිබේදැයි බැලීම"""
    score = 0
    found_skills = []
    for skill in skills:
        if re.search(r'\b' + re.escape(skill) + r'\b', text.lower()): # වචනයක් ලෙසම සෙවීම
            score += 1
            found_skills.append(skill)
    return score

# --- 2. CONFIGURATION & LOADING ---

# ඔයාගේ CV Folder Path එක නිවැරදිව මෙතන දෙන්න
folder_path = r'C:\Users\iresh\Downloads\Project_CV\cv' 

# AI Model එක load කිරීම
print("Loading AI Model (SBERT)...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# Resumes Load කිරීම
if os.path.exists(folder_path):
    resume_data = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            path = os.path.join(folder_path, filename)
            print(f"Processing: {filename}")
            content = extract_text_from_pdf(path)
            resume_data.append({"filename": filename, "content": content})
    
    df = pd.DataFrame(resume_data)
    df['cleaned_content'] = df['content'].apply(clean_resume_text)
else:
    print("Error: Folder path එක නිවැරදි නැත!")
    exit()

# --- 3. HYBRID SCORING (SBERT + SKILLS) ---

# රස්සාවට අදාළ විස්තරය (Job Description)
job_description = """
We are looking for a Data Analyst with experience in Python, 
SQL and data visualization. Should be able to handle datasets 
and create reports.
"""
cleaned_jd = clean_resume_text(job_description)

# A. SBERT Semantic Matching (40% Weight)
print("Calculating Semantic Similarity...")
resume_embeddings = model.encode(list(df['cleaned_content']))
jd_embedding = model.encode(cleaned_jd)
df['match_score'] = util.cos_sim(jd_embedding, resume_embeddings)[0].tolist()

# B. Keyword/Skill Matching (60% Weight)
essential_skills = ['python', 'sql', 'visualization', 'power bi', 'tableau', 'excel', 'reports', 'mysql', 'analytics']
df['skill_count'] = df['cleaned_content'].apply(lambda x: calculate_skill_match(x, essential_skills))

# Normalization: Skill score එක 0-1 පරාසයට ගැනීම
max_skills = len(essential_skills)
df['normalized_skill_score'] = df['skill_count'] / max_skills

# C. Final Hybrid Score calculation
df['final_score'] = (df['match_score'] * 0.4) + (df['normalized_skill_score'] * 0.6)

# --- 4. RESULTS ---

# Rank කිරීම (වැඩිම ලකුණු ගත් අය මුලට)
df = df.sort_values(by='final_score', ascending=False)

print("\n" + "="*50)
print("FINAL HYBRID RANKING RESULTS")
print("="*50)
# ලකුණු දශමස්ථාන 4කට පෙන්වමු
result_display = df[['filename', 'final_score', 'match_score', 'skill_count']].copy()
print(result_display.to_string(index=False))