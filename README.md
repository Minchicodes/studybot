# StudyBot

StudyBot is a local retrieval-augmented generation (RAG) application for asking questions about textbooks and course materials. It retrieves relevant passages from an indexed document corpus, reranks the passages, and uses Google's Gemini API to generate answers grounded in the retrieved content.

The application provides:

- A Streamlit chat interface with follow-up question support
- Source documents and page references for generated answers
- Hybrid retrieval using semantic search and BM25
- Cross-encoder reranking for more relevant context
- Incremental corpus indexing for PDF, PPTX, and text documents
- Command-line and retrieval-evaluation workflows


## How It Works

1. Documents from `data/raw/pdfs/` are discovered and checked for changes.
2. PDF, PPTX, and text files are parsed and split into overlapping or semantic chunks.
3. Chunk text is stored locally in JSON files and embedded in ChromaDB.
4. A user query is sent to both semantic vector retrieval and BM25 lexical retrieval.
5. Reciprocal Rank Fusion combines the two rankings.
6. A cross-encoder reranks the best candidates.
7. The top passages are added to a Gemini prompt.
8. Gemini generates a grounded answer with document and page references.

The system also resolves short or contextual follow-up questions using the recent conversation history, so requests such as "Explain it with an example" can retain the subject of the previous question.

## Tech Stack

- Python
- Streamlit
- ChromaDB
- Sentence Transformers
- Rank-BM25
- CrossEncoder (`ms-marco-MiniLM-L-6-v2`)
- Google Gemini API
- PyMuPDF and python-pptx
- Pytest

## Current Knowledge Base

The processed manifest currently identifies these active documents:

- `ElementsofInformation_Theory.pdf`
- `Fundamentals of Database Systems.pdf`
- `Probability_and_statistics.pdf`

The indexed manifest and vectors are stored under `data/processed/` and `data/vector_store/`. Run the indexing command after changing or adding documents.

## Setup

### 1. Clone the project

```powershell
git clone <repository-url>
cd studybot
```

### 2. Create and activate a virtual environment

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, use:

```powershell
.venv\Scripts\activate.bat
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root:

```dotenv
GEMINI_API_KEY=your_api_key_here
```

Do not commit `.env` or add your API key to source code.

## Add or Update Documents

Place supported documents in:

```text
data/raw/pdfs/
```

Supported file types are:

- PDF (`.pdf`)
- PowerPoint (`.pptx`)
- Text (`.txt`)

Build or synchronize the corpus:

```powershell
python -m scripts.index_corpus
```

The indexer:

- Detects new, modified, unchanged, and deleted documents
- Processes only new or changed documents
- Removes deleted documents from the manifest, disk chunk store, and ChromaDB
- Saves the current corpus manifest to `data/processed/manifest.json`

To verify storage consistency and a basic retrieval query:

```powershell
python -m scripts.verify_index
```

## Run StudyBot

### Streamlit web interface

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit, typically `http://localhost:8501`.

The interface includes:

- Suggested questions
- Chat history
- Conversation reset
- Indexed chunk and document counts
- A list of active documents
- Expandable source passages with document names, pages, and retrieval scores

### Command-line interface

```powershell
python -m scripts.ask_studybot
```

Enter questions in the terminal. Type `exit` or `quit` to leave.

## Example Questions

- Explain entropy with an example.
- What is database normalization?
- How does linear regression differ from logistic regression?
- Explain the difference between Type I and Type II errors.
- Simplify the previous explanation.
- What about normalization in distributed databases?

## Evaluation

Evaluation datasets are stored in `data/evaluation/`.

### Generate evaluation questions

```powershell
python -m scripts.generate_evaluation_dataset
```

### Evaluate retrieval strategies

```powershell
python -m scripts.evaluate_retrieval
```

This compares:

- Vector search
- BM25 search
- Hybrid reciprocal-rank fusion
- Hybrid retrieval with cross-encoder reranking

Results are written to `data/evaluation/retrieval_results.json`.

### Evaluate answer generation

```powershell
python -m scripts.run_generation_evaluation
```

Generated responses are appended to `data/evaluation/generation_responses.jsonl`. The script resumes where it stopped, based on completed question IDs.

## Testing

Run the test suite:

```powershell
python -m pytest
```

Run a focused test file:

```powershell
python -m pytest tests/test_rag_pipeline.py
```

The `smoke_tests/` directory also contains targeted diagnostics for parsing, chunking, embeddings, metadata filtering, vector storage, and retrieval.

## Project Structure

```text
app.py                      Streamlit user interface
src/
  ingestion/                Document discovery, parsing, cleaning, chunking
  indexing/                 Change detection, manifests, document processing
  embeddings/               Sentence Transformer embedding generation
  vector_store/             Persistent ChromaDB storage and search
  retrieval/                BM25, hybrid RRF, MMR, and cross-encoder reranking
  generation/               Prompt/context building, follow-up resolution, Gemini client
  rag_pipeline.py           End-to-end RAG orchestration
  ui/                       Streamlit styles
scripts/
  index_corpus.py           Incremental indexing entry point
  ask_studybot.py           Terminal chat interface
  verify_index.py           Storage and retrieval consistency check
  evaluate_retrieval.py     Retrieval strategy evaluation
  run_generation_evaluation.py
  generate_evaluation_dataset.py
tests/                      Unit and integration tests
smoke_tests/                Manual/component diagnostic scripts
data/
  raw/pdfs/                 Source documents
  processed/                Manifest and persisted chunk files
  vector_store/             ChromaDB index
  evaluation/               Evaluation datasets and results
```

## Configuration Notes

- The default embedding model is `all-MiniLM-L6-v2`.
- The reranker is `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- The answer model is configured in `src/generation/llm_client.py`.
- The ChromaDB collection is `studybot_semantic_v2`.
- Documents are stored as 384-dimensional cosine-normalized embeddings.
- A missing Gemini API key prevents answer generation, but does not prevent corpus indexing.
