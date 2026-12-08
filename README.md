# 📚 RAG Demo — A Library to Your LLM
 
A walkthrough of **Retrieval-Augmented Generation (RAG)**. It builds a complete pipeline that reads PDF documents, stores them in a vector database, and answers questions about them with **Google Gemini**, grounding each answer in the retrieved text.
 
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-orange)
![Gemini](https://img.shields.io/badge/Google%20Gemini-LLM-4285F4?logo=google&logoColor=white)
 
---
 
## 🤔 What is RAG?
 
Large Language Models (LLMs) are powerful, but they only know what was in their training data. They can't see your private documents, and they may **hallucinate**: give confident answers that are wrong.
 
**Retrieval-Augmented Generation** fixes this by giving the model an open-book exam:
 
1. **Retrieve.** Search your own documents for the passages most relevant to the question.
2. **Augment.** Put those passages into the prompt as context.
3. **Generate.** The LLM answers from that context instead of from memory alone.
 
| Without RAG | With RAG |
|---|---|
| Answers only from training data | Answers from **your** documents |
| Can't see private or recent info | Reads any PDF you add |
| Prone to hallucination | Grounded in retrieved text |
| Updating knowledge means retraining | Updating knowledge means adding a file |
 
### The key idea: embeddings
 
Text is converted into **embeddings**: lists of numbers that capture *meaning*. Sentences with similar meaning land close together in vector space. A question like *"How do I stop water flowing backwards?"* can therefore find a passage about *"backflow prevention"* even though the two share few words.
 
---
 
## 🔄 The RAG workflow in this demo
 
```mermaid
flowchart LR
    subgraph I["① Ingestion: build the knowledge base"]
        A[📄 PDFs] --> B[Load pages]
        B --> C[Split into chunks]
        C --> D[Embed chunks]
        D --> E[(🗄️ ChromaDB)]
    end
 
    subgraph R["② Retrieval: find relevant context"]
        Q[❓ Question] --> QE[Embed question]
        QE --> S[Similarity search]
        E --> S
    end
 
    subgraph G["③ Generation: answer with context"]
        S --> P[Prompt = context + question]
        P --> L[🤖 Gemini]
        L --> ANS[✅ Grounded answer]
    end
```
 
| Stage | What happens | Tools |
|---|---|---|
| **Load** | Read every PDF in `data/`, one document per page, with the source file name kept as metadata | `PyPDFLoader` |
| **Chunk** | Split pages into ~1000-character pieces with 200 characters of overlap, so no idea gets cut in half | `RecursiveCharacterTextSplitter` |
| **Embed** | Turn each chunk into a 384-dimension vector | `sentence-transformers/all-MiniLM-L6-v2` |
| **Store** | Save vectors, text and metadata in a persistent local database | `ChromaDB` |
| **Retrieve** | Embed the question, find the top-k most similar chunks, and score them by cosine similarity | `RagRetriever` |
| **Generate** | Send the retrieved context and the question to the LLM | Google Gemini (`google-genai`) |
 
### Example
 
The demo ships with two sample PDFs taken from a Kaggle dataset: a water-utility guidance document on **cross-connection control** and a **data impact assessment**. You can swap in any PDFs of your own.
 
```python
answer = rag_simple("What's backflow and how to prevent it?", rag_retriever, llm)
```
 
> **Retrieved context:** *"2.2 Causes of Backflow: Backsiphonage. Backsiphonage is backflow caused by a negative pressure (vacuum or partial vacuum) in the supply piping…"*
>
> **Answer:** Gemini explains backflow (backsiphonage and backpressure) and the prevention methods described in the document, using the guidance text rather than general knowledge.
 
In the demo run, **2 PDFs → 266 pages → 763 searchable chunks**.
 
---
 
## 🗂️ What's inside
 
| File | Purpose |
|---|---|
| [`Ingestion_Pipeline.ipynb`](src/rag_tutorial/Ingestion_Pipeline.ipynb) | Step 1: load → chunk → embed → store PDFs in ChromaDB |
| [`Query_ContextRetrieval.ipynb`](src/rag_tutorial/Query_ContextRetrieval.ipynb) | Step 2: the `RagRetriever` class for semantic search |
| [`RAG_Pipeline.ipynb`](src/rag_tutorial/RAG_Pipeline.ipynb) | Step 3: the complete pipeline, retrieval + Gemini answer generation |
 
The notebooks run as a chain: each imports the objects built by the previous one through `importnb`.
 
---
 
## 🚀 Quick start
 
```bash
# 1. Clone and install
git clone https://github.com/SSneha17/RAG_Tutorial.git
cd RAG_Tutorial
uv sync                     # or: pip install -r requirements.txt
uv add importnb pypdf scikit-learn ipykernel
```
 
```env
# 2. Create src/rag_tutorial/.env
GEMINI_API_KEY=your-gemini-api-key
```
 
3. Drop your own PDFs into `src/rag_tutorial/data/`.
4. Open **`RAG_Pipeline.ipynb`** and run all cells. It pulls in the ingestion and retrieval notebooks automatically through `importnb`.
 
---
 
## 🧠 Concepts you'll learn
 
- **Chunking strategy:** why chunk size and overlap matter for retrieval quality
- **Embeddings:** representing meaning as vectors with Sentence-Transformers
- **Vector databases:** storing and querying embeddings with ChromaDB
- **Similarity search:** cosine distance, top-k results and score thresholds
- **Prompt augmentation:** injecting retrieved context into the LLM prompt
 
---
 
 
## 🙏 Acknowledgements
 
This demo is built with reference to Krish Naik's **[Complete RAG Crash Course With Langchain In 2 Hours](https://www.youtube.com/watch?v=o126p1QN_RI)** on YouTube, a great informative video on RAG.
The course uses Grok as the LLM. This version uses **Google Gemini** for answer generation instead.
 
The sample PDFs in `src/rag_tutorial/data/` come from a public dataset on **Kaggle**.
 
---
 
## 🛠️ Tech stack
 
**Python 3.11+** · **LangChain** · **Sentence-Transformers** · **ChromaDB** · **Google Gemini** · **uv**
 
