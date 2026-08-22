# 🔍 Research Assistant

An AI-powered app that synthesizes information across multiple PDF sources 
on a given research topic — built from scratch with a custom RAG (Retrieval-
Augmented Generation) pipeline.

## What It Does

Upload multiple PDF documents, enter a research topic, and the assistant 
retrieves the most relevant passages across all sources, then generates a 
structured synthesis: overview, key points (with source attribution), and 
any contradictions or nuances found between sources.

## How It Works

- Documents are split into chunks and converted into TF-IDF vectors
- Cosine similarity retrieves the top 3 most relevant chunks per query
- Retrieved context is injected into the LLM prompt to ground the response 
  in the actual source material

## Tech Stack

- Python + Streamlit (interface)
- Groq API (openai/gpt-oss-120b) for response generation
- scikit-learn (TF-IDF vectorization, cosine similarity) — built without a 
  RAG framework, to understand the retrieval pipeline from first principles
- pypdf for PDF text extraction
- Deployed on Streamlit Community Cloud

## Try the App

👉 [assistant-recherche.streamlit.app](https://assistant-recherche-rwckvjvtvhchxgrvjwon5w.streamlit.app/)

## About

Built by Keys ([@niki19na](https://github.com/niki19na)), a Computer Science 
student (BACHELOR, Institut des Technologies Numériques, Université du Burundi).
