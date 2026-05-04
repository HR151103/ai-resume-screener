import streamlit as st
import numpy as np

from utils import (
    extract_text_from_pdf,
    clean_text,
    get_embedding,
    create_faiss_index,
    search,
    parse_resume
)

st.set_page_config(page_title="AI Resume Screener", layout="wide")

st.title("🤖 AI Resume Screener + Parser (RAG)")

uploaded_files = st.file_uploader(
    "📂 Upload Resumes (PDF)", accept_multiple_files=True
)

jd = st.text_area("📝 Paste Job Description")

if st.button("🚀 Analyze"):

    if not uploaded_files or not jd.strip():
        st.warning("⚠️ Please upload resumes and enter a job description")
    else:
        with st.spinner("🔄 Analyzing resumes..."):

            resume_texts = []
            embeddings = []
            parsed_data = []

            # Process resumes
            for file in uploaded_files:
                text = extract_text_from_pdf(file)
                text = clean_text(text)

                parsed = parse_resume(text)

                resume_texts.append((file.name, text))
                parsed_data.append(parsed)

                embeddings.append(get_embedding(text))

            embeddings = np.array(embeddings)

            # FAISS index
            index = create_faiss_index(embeddings)

            jd_embedding = get_embedding(jd)

            distances, indices = search(index, jd_embedding, top_k=3)

            st.subheader("🏆 Top Matching Candidates")

            for rank, idx in enumerate(indices[0]):
                name = resume_texts[idx][0]
                text = resume_texts[idx][1]
                parsed = parsed_data[idx]

                score = distances[0][rank]

                similarity = 1 / (1 + score)
                percentage = similarity * 100

                st.markdown("---")
                st.markdown(f"### 🥇 Rank {rank+1}: {name}")
                st.markdown(f"**📊 Match Score:** {percentage:.2f}%")

                if percentage > 70:
                    st.success("✅ Strong Match")
                elif percentage > 50:
                    st.info("⚡ Moderate Match")
                else:
                    st.warning("⚠️ Low Match")

                st.markdown("#### 📄 Parsed Information")
                st.write(f"👤 Name: {parsed['Name']}")
                st.write(f"📧 Email: {parsed['Email']}")
                st.write(f"📱 Phone: {parsed['Phone']}")
                st.write(f"🛠 Skills: {', '.join(parsed['Skills'])}")
                st.write(f"🎓 Education: {parsed['Education']}")
                st.write(f"💼 Experience: {parsed['Experience']}")

                with st.expander("📄 Resume Preview"):
                    st.write(text[:500])