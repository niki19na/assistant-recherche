import streamlit as st
from groq import Groq
from dotenv import load_dotenv
import os
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

st.title("🔍 Assistant de recherche")
st.info("Upload plusieurs sources, je synthétise les infos sur ton sujet de recherche.")

def decouper_en_chunks(texte, taille=500):
    mots = texte.split()
    return [" ".join(mots[i:i+taille]) for i in range(0, len(mots), taille)]

fichiers = st.file_uploader("Tes sources (PDF) :", type="pdf", accept_multiple_files=True)

if fichiers:
    if "chunks" not in st.session_state:
        with st.spinner("Indexation des sources..."):
            tous_les_chunks = []
            for fichier in fichiers:
                reader = PdfReader(fichier)
                texte = "".join(page.extract_text() for page in reader.pages)
                for chunk in decouper_en_chunks(texte):
                    tous_les_chunks.append({"texte": chunk, "source": fichier.name})
            st.session_state.chunks = tous_les_chunks
            textes = [c["texte"] for c in tous_les_chunks]
            st.session_state.vectorizer = TfidfVectorizer().fit(textes)
            st.session_state.chunk_vectors = st.session_state.vectorizer.transform(textes)
        st.success(f"{len(fichiers)} source(s) indexée(s).")

    sujet = st.text_input("Ton sujet de recherche :")

    if st.button("Synthétiser") and sujet.strip():
        sujet_vector = st.session_state.vectorizer.transform([sujet])
        similarites = cosine_similarity(sujet_vector, st.session_state.chunk_vectors)[0]
        top_5_index = np.argsort(similarites)[-5:][::-1]

        contexte = "\n\n".join(
            f"[Source: {st.session_state.chunks[i]['source']}]\n{st.session_state.chunks[i]['texte']}"
            for i in top_5_index
        )

        prompt = f"""En te basant uniquement sur ces extraits de sources, fais une synthèse 
structurée sur le sujet : {sujet}

Organise ta réponse ainsi :
1. Vue d'ensemble
2. Points clés trouvés dans les sources (cite la source pour chaque point)
3. Éventuelles contradictions ou nuances entre les sources

Extraits :
{contexte}"""

        try:
            reponse = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}]
            )
            st.markdown(reponse.choices[0].message.content)
        except Exception as e:
            st.error(f"Une erreur est survenue : {e}")