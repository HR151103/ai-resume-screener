import fitz
import re
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# 📄 PDF TEXT EXTRACTION
# -----------------------------
def extract_text_from_pdf(file):
    doc = fitz.open(stream=file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text


# -----------------------------
# 🧹 TEXT CLEANING
# -----------------------------
def clean_text(text):
    return text.lower()


# -----------------------------
# 🧠 EMBEDDINGS
# -----------------------------
def get_embedding(text):
    return model.encode(text)


# -----------------------------
# 🗄️ FAISS INDEX
# -----------------------------
def create_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


def search(index, query_embedding, top_k=3):
    query_embedding = np.array([query_embedding])
    distances, indices = index.search(query_embedding, top_k)
    return distances, indices


# -----------------------------
# 👤 NAME EXTRACTION
# -----------------------------
def extract_name(text):
    lines = text.split("\n")
    for line in lines:
        line = line.strip()
        if line.isupper() and len(line.split()) <= 4:
            return line
    return "Not found"


# -----------------------------
# 📧 EMAIL
# -----------------------------
def extract_email(text):
    match = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    return match[0] if match else "Not found"


# -----------------------------
# 📱 PHONE
# -----------------------------
def extract_phone(text):
    match = re.findall(r"\+?\d[\d\s-]{8,}\d", text)
    return match[0] if match else "Not found"


# -----------------------------
# 🛠 SKILLS
# -----------------------------
skills_list = [
    "python", "sql", "power bi", "excel", "tableau",
    "pandas", "numpy", "matplotlib", "seaborn",
    "machine learning", "deep learning",
    "data modeling", "data cleaning", "data visualization",
    "mysql", "matlab"
]

def extract_skills(text):
    text = text.lower()
    return list(set([skill for skill in skills_list if skill in text]))


# -----------------------------
# 🎓 EDUCATION
# -----------------------------
def extract_education(text):
    text = text.lower()

    if "bachelor" in text or "b.e" in text or "b.tech" in text:
        return "Bachelor Degree"
    elif "master" in text:
        return "Master Degree"
    else:
        return "Not found"


# -----------------------------
# 💼 EXPERIENCE (IMPROVED)
# -----------------------------
def extract_experience(text):
    text = text.lower()

    # Match date ranges (Nov 2025 – Present)
    date_ranges = re.findall(
        r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)?\s*20\d{2}\s*[–-]\s*(present|20\d{2})",
        text
    )

    years = re.findall(r"\d+\.?\d*\s*(years|yrs)", text)

    if date_ranges:
        return f"{len(date_ranges)} roles found"
    elif years:
        return years[0]
    else:
        return "Experience present but format complex"


# -----------------------------
# 📊 FINAL PARSER
# -----------------------------
def parse_resume(text):
    return {
        "Name": extract_name(text),
        "Email": extract_email(text),
        "Phone": extract_phone(text),
        "Skills": extract_skills(text),
        "Education": extract_education(text),
        "Experience": extract_experience(text)
    }