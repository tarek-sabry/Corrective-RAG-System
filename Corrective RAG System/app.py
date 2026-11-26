
# Step: Corrective RAG Streamlit Application

import os
import json
import re
import numpy as np
import pandas as pd
import streamlit as st

from pathlib import Path
from collections import Counter
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from groq import Groq

# App Configuration

st.set_page_config(
    page_title="Corrective RAG System",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Corrective RAG System")
st.caption("Ask questions about your educational course materials.")

# Configuration

BASE_PATH = Path(__file__).parent
DATA_PATH = BASE_PATH 

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EVALUATION_MODEL = "openai/gpt-oss-120b"
TOP_K = 8

# Load API Key

GROQ_API_KEY = st.secrets.get(
    "GROQ_API_KEY",
    os.getenv("GROQ_API_KEY", "")
)

if not GROQ_API_KEY:
    st.error("Please configure your GROQ_API_KEY in Streamlit secrets.")
    st.stop()

groq_client = Groq(api_key=GROQ_API_KEY)

# Load Project Data

@st.cache_resource
def load_resources():

    chunks = pd.read_csv(DATA_PATH / "chunks.csv")

    embeddings = np.load(
        DATA_PATH / "document_embeddings.npy"
    )

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    documents = chunks["text"].fillna("").astype(str).tolist()

    def tokenize(text):
        return re.findall(r"\b\w+\b", text.lower())

    tokenized_documents = [
        tokenize(text) for text in documents
    ]

    bm25_index = BM25Okapi(tokenized_documents)

    return chunks, embeddings, embedding_model, bm25_index, tokenize


with st.spinner("Loading course materials and retrieval models..."):
    chunks_df, document_embeddings, embedding_model, bm25, tokenize = load_resources()

st.success(f"Knowledge Base Loaded: {len(chunks_df)} chunks")

# Hybrid Retrieval

def hybrid_retrieval(query, top_k=TOP_K, rrf_k=60):

    tokenized_query = tokenize(query)

    bm25_scores = bm25.get_scores(tokenized_query)

    bm25_indices = np.argsort(bm25_scores)[::-1][:top_k]

    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    )

    dense_scores = np.dot(
        document_embeddings,
        query_embedding
    )

    dense_indices = np.argsort(dense_scores)[::-1][:top_k]

    rrf_scores = {}

    for rank, idx in enumerate(bm25_indices, 1):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 2 / (rrf_k + rank)

    for rank, idx in enumerate(dense_indices, 1):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (rrf_k + rank)

    ranked_indices = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )[:top_k]

    results = []

    for idx in ranked_indices:

        row = chunks_df.iloc[idx]

        results.append({
            "id": str(row["id"]),
            "course": str(row["course"]),
            "section": str(row["section"]),
            "pages": str(row.get("pages", "")),
            "text": str(row["text"]),
            "rrf_score": float(rrf_scores[idx])
        })

    return results

# Retrieval Evaluation

def evaluate_chunk(query, chunk_text):

    prompt = f"""
Evaluate how relevant this document is to the question.

Question:
{query}

Document:
{chunk_text}

Choose exactly one label:
- relevant
- partially_relevant
- irrelevant

Return valid JSON only:
{{"label": "relevant", "reason": "Short explanation"}}
"""

    response = groq_client.chat.completions.create(
        model=EVALUATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a precise retrieval evaluator. Return valid JSON only."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    content = response.choices[0].message.content.strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)

    result = json.loads(content)

    label = result.get("label", "irrelevant").lower()

    if label not in ["relevant", "partially_relevant", "irrelevant"]:
        label = "irrelevant"

    return {
        "label": label,
        "reason": result.get("reason", "")
    }

def evaluate_results(query, results):

    evaluated = []

    for result in results:

        evaluation = evaluate_chunk(
            query,
            result["text"]
        )

        evaluated.append({
            **result,
            "evaluation": evaluation["label"],
            "reason": evaluation["reason"]
        })

    return evaluated

# Query Rewriting

def rewrite_query(query):

    response = groq_client.chat.completions.create(
        model=EVALUATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You optimize search queries for educational RAG systems. Return only the rewritten query."
            },
            {
                "role": "user",
                "content": f"Rewrite this question using clear technical keywords while preserving its meaning:\n{query}"
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content.strip()

# Corrective Retrieval

def corrective_retrieval(query):

    initial_results = hybrid_retrieval(query)

    evaluated = evaluate_results(
        query,
        initial_results
    )

    relevant = [
        r for r in evaluated
        if r["evaluation"] == "relevant"
    ]

    if len(relevant) >= 2:

        return {
            "results": relevant,
            "status": "sufficient",
            "attempts": 1,
            "rewritten_query": None
        }

    rewritten_query = rewrite_query(query)

    corrected_results = hybrid_retrieval(
        rewritten_query
    )

    corrected_evaluated = evaluate_results(
        query,
        corrected_results
    )

    final_relevant = [
        r for r in corrected_evaluated
        if r["evaluation"] == "relevant"
    ]

    status = (
        "sufficient"
        if len(final_relevant) >= 2
        else "insufficient"
    )

    return {
        "results": final_relevant,
        "status": status,
        "attempts": 2,
        "rewritten_query": rewritten_query
    }

# Answer Generation

def generate_answer(query, retrieved_chunks):

    if not retrieved_chunks:
        return "I could not find sufficient relevant information in the course materials."

    context = "\n\n".join([
        f"Source: {chunk['course']} - {chunk['section']}\n"
        f"Content: {chunk['text']}"
        for chunk in retrieved_chunks
    ])

    prompt = f"""
Answer the question using ONLY the verified context below.

If the context is insufficient, clearly say that the answer
is not available in the course materials.

Question:
{query}

Verified Context:
{context}

Provide a clear and accurate answer.
"""

    response = groq_client.chat.completions.create(
        model=EVALUATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are an educational assistant. Never use information outside the provided context."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content.strip()

# User Interface

question = st.text_input(
    "Enter your question:",
    placeholder="What is image segmentation in computer vision?"
)

if st.button("Search and Generate Answer", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner("Retrieving and evaluating documents..."):

                result = corrective_retrieval(question)

            st.subheader("Retrieval Evaluation")

            col1, col2 = st.columns(2)

            col1.metric(
                "Retrieval Status",
                result["status"].upper()
            )

            col2.metric(
                "Attempts",
                result["attempts"]
            )

            if result["rewritten_query"]:
                st.info(
                    f"Rewritten Query: {result['rewritten_query']}"
                )

            if result["status"] == "insufficient":

                st.warning(
                    "Insufficient relevant information was found in the course materials."
                )

            else:

                with st.spinner("Generating answer..."):

                    answer = generate_answer(
                        question,
                        result["results"]
                    )

                st.subheader("Generated Answer")
                st.markdown(answer)

                st.subheader("Verified Sources")

                for source in result["results"]:

                    with st.expander(
                        f"{source['course']} | {source['section']}"
                    ):

                        st.write("Chunk ID:", source["id"])
                        st.write("Relevance:", source["evaluation"])

                        if source["pages"] not in ["", "nan", "None"]:
                            st.write("Pages:", source["pages"])

                        st.write(source["text"])

        except Exception as error:
            st.error(f"An error occurred: {error}")
