# 📚 Corrective RAG System

An intelligent **Corrective Retrieval-Augmented Generation (CRAG)** system designed to answer questions from educational course materials through hybrid retrieval, relevance evaluation, query rewriting, and context-grounded answer generation.

## 🎯 Project Overview

This project implements a Corrective RAG pipeline that improves the reliability of traditional Retrieval-Augmented Generation systems.

Instead of directly generating answers from retrieved documents, the system evaluates the relevance of retrieved chunks and automatically corrects the retrieval process when the retrieved context is insufficient.

The system uses an LLM to evaluate document relevance, rewrite queries, and generate answers based exclusively on verified course materials.

## ✨ Key Features

- **Document Processing:** Loads and processes educational course materials from multiple file formats.
- **Dense Retrieval:** Uses Sentence Transformers to retrieve semantically similar documents.
- **BM25 Retrieval:** Performs keyword-based document retrieval.
- **Hybrid Retrieval:** Combines BM25 and dense retrieval using Reciprocal Rank Fusion (RRF).
- **Relevance Evaluation:** Uses an LLM to classify retrieved documents as Relevant, Partially Relevant, or Irrelevant.
- **Query Rewriting:** Automatically rewrites questions when retrieval quality is insufficient.
- **Corrective Retrieval:** Performs a second retrieval attempt using the rewritten query.
- **Answer Generation:** Generates answers using verified relevant context only.
- **Source Attribution:** Displays the course and section associated with retrieved information.
- **Abstention:** Avoids generating answers when sufficient relevant information is unavailable.
- **Streamlit Interface:** Provides an interactive interface for asking questions and viewing answers.

## 🏗️ System Architecture

```text
User Question
      |
      v
Hybrid Retrieval
  /          \
BM25      Dense Retrieval
  \          /
   Reciprocal Rank Fusion
           |
           v
   Relevance Evaluation
           |
           v
    Retrieval Sufficient?
       /          \
     Yes           No
      |             |
      |        Query Rewriting
      |             |
      |        Corrected Retrieval
      |             |
      |        Relevance Evaluation
      |             |
      +-------> Verified Context
                    |
                    v
             Answer Generation
                    |
                    v
             Final Answer
                    |
                    v
             Source Attribution
```

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core development |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Sentence Transformers | Text embeddings |
| BAAI/bge-small-en-v1.5 | Embedding model |
| BM25 (rank-bm25) | Keyword retrieval |
| Reciprocal Rank Fusion | Hybrid ranking |
| Groq API | LLM inference |
| openai/gpt-oss-120b | Relevance evaluation and answer generation |
| Streamlit | Application deployment |

## 📚 Knowledge Base

The system uses three educational course materials:

| Course Material | Chunks |
|---|---:|
| Computer Vision | 796 |
| Multimodal Deep Learning | 510 |
| Python Tutorial | 307 |
| **Total** | **1,613** |

## 🔄 Corrective RAG Workflow

1. Receive a question from the user.
2. Retrieve the top 8 candidate chunks using hybrid retrieval.
3. Evaluate each retrieved chunk using the LLM.
4. If at least two relevant chunks are found, proceed to answer generation.
5. Otherwise, rewrite the original question.
6. Perform corrected hybrid retrieval.
7. Evaluate the new retrieved chunks.
8. Generate an answer using relevant chunks only.
9. Abstain when sufficient relevant context is unavailable.

The system performs a maximum of one corrective retrieval attempt.

## 📊 Testing and Results

The system was tested using questions from the educational knowledge base and questions outside its scope.

| Test Scenario | Result |
|---|---|
| Image Segmentation Question | Successful |
| Query Rewriting | Successful |
| Corrected Retrieval | Successful |
| Verified Source Attribution | Successful |
| Unsupported Quantum Computing Question | Correctly Rejected |
| Arabic Question | Successful |

### Example: Supported Question

**Question:**

What is image segmentation in computer vision?

**Result:**

The system generated an answer explaining pixel-level image segmentation, spatial relationships, and its main variants:

- Semantic Segmentation
- Instance Segmentation
- Panoptic Segmentation

It also displayed the verified course sources.

### Example: Unsupported Question

**Question:**

What is quantum computing and how do quantum computers work?

**Result:**

- Retrieval Status: INSUFFICIENT
- Attempts: 2
- Query Rewriting: Performed
- Answer Generation: Abstained

The system correctly identified that the knowledge base did not contain sufficient relevant information.

## 🚀 Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/tarek-sabry/Corrective-RAG-System.git
cd Corrective-RAG-System
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Groq API Key

Create a `.streamlit/secrets.toml` file:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

### 4. Add Knowledge Base Files

Place the following files in the project root directory:

```text
chunks.csv
document_embeddings.npy
config.json
```

These files contain the processed knowledge base and document embeddings.

### 5. Run the Application

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
Corrective-RAG-System/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── chunks.csv
├── document_embeddings.npy
├── config.json
│
└── .streamlit/
    └── secrets.toml
```

**Note:** Knowledge base files and API credentials should not be committed to a public repository. Provide the required data files separately or through an appropriate private storage location.

## 🔮 Future Improvements

- Improve multilingual retrieval and evaluation.
- Add more advanced retrieval evaluation metrics.
- Support additional document formats.
- Add conversation history and multi-turn question answering.
- Deploy the application to Streamlit Community Cloud.
- Improve retrieval quality through reranking models.

## 👨‍💻 Author

**Tarek Sabry**

Data Science & AI Enthusiast

[GitHub](https://github.com/tarek-sabry/Corrective-RAG-System)

---

*Developed as a practical project exploring Corrective Retrieval-Augmented Generation and LLM-powered educational question answering.*
