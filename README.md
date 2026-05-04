# 🤖 AI Resume Screener + Parser (RAG-Based)

## 🚀 Overview

This project is an AI-powered resume screening system that automatically parses resumes and ranks candidates based on job descriptions using semantic similarity.

It combines **NLP, embeddings, and vector search (FAISS)** to simulate a real-world recruitment pipeline.

---

## 🔥 Key Features

* 📄 Resume Parsing (Name, Email, Skills, Education, Experience)
* 🧠 Semantic Matching using Sentence Transformers
* ⚡ FAISS-based Vector Search (RAG approach)
* 📊 Candidate Ranking with Match Score (%)
* 🎯 Match Classification (Strong / Moderate / Low)
* 🌐 Interactive UI using Streamlit

---

## 🛠 Tech Stack

* Python
* Streamlit
* Sentence Transformers (BERT-based embeddings)
* FAISS (Vector Database)
* PyMuPDF (PDF parsing)
* Regex + NLP (Information Extraction)

---

## ⚙️ How It Works

1. Upload resumes (PDF)
2. Extract text using PyMuPDF
3. Parse structured data (skills, experience, etc.)
4. Convert resumes into embeddings
5. Store embeddings in FAISS
6. Compare with Job Description embedding
7. Rank candidates based on similarity

---

## ▶️ Run Locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

---

## 📌 Use Case

This system helps recruiters:

* Automatically shortlist candidates
* Reduce manual resume screening time
* Improve hiring efficiency using AI

---

## 🧠 Learning Outcome

* NLP-based text parsing
* Semantic similarity using embeddings
* Vector search with FAISS
* End-to-end AI application development

---

## 👨‍💻 Author

**Hrithik A.R**
GitHub: https://github.com/HR151103
