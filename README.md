# AI Document Assistant

Local multi-PDF question answering and analysis using retrieval-augmented generation (RAG). Built with Python, Streamlit, LangChain, Ollama, ChromaDB and Plotly.

## Features

- Upload multiple text-based PDFs, extract text and preserve filename and page metadata.
- Index overlapping text chunks with Nomic embeddings and ChromaDB.
- Ask questions, summarize and compare documents using local Llama 3.2 (3B).
- Stream answers and expand recognized source IDs into document and page references.
- Inspect retrieved excerpts, preview extracted text and export conversations.
- Explore document statistics and query response times in interactive charts.
- Clear conversation or reset the workspace.

## Architecture

```mermaid
flowchart TD
 A[PDF upload] --> B[PyPDF extraction]
 B --> C[Text splitting: 800 characters, overlap 150]
 C --> D[Nomic embeddings]
 D --> E[ChromaDB]
 Q[User question] --> R[Semantic or balanced retrieval]
 E --> R
 B --> R
 R --> L[Local Llama 3.2 via Ollama]
 L --> V[Source ID validation]
 V --> U[Streamlit answer and references]
 U --> T[Plotly response analytics]
 B --> P[Document preview and statistics]
```

## Technology stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| PDF parsing | pypdf |
| RAG orchestration | LangChain |
| Local inference | Ollama, llama3.2:3b |
| Embeddings | nomic-embed-text |
| Vector search | ChromaDB |
| Visualization | Plotly |

## Getting started

Install Python 3.12 and [Ollama](https://ollama.com/). Ensure Ollama is running locally.

```bash
git clone https://github.com/SaiPriiyaPasam02/AI-Document-Assistant.git
cd AI-Document-Assistant
python -m venv .venv
```

Activate the environment (Windows PowerShell: `.\.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`). If venv creation fails, install virtualenv and use `python -m virtualenv .venv`.

```bash
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull nomic-embed-text
python -m streamlit run app.py
```

Open http://localhost:8501, upload text-based PDFs and ask a question. No paid model API key is required. Dependencies are pinned to direct package versions from the development environment; a clean install has not been independently verified.

## Example questions

- Summarize the main findings of this document.
- Compare the two documents and identify common themes.
- What evidence supports the conclusion?

## Testing and limitations

The application was exercised locally with single and multiple PDF uploads, questions, comparisons, analytics, conversation export and workspace reset. In one two-document trial, two different queries took 81.75 and 70.12 seconds; these are observations, not a controlled benchmark.

- Source ID validation checks identifiers and attaches metadata; it does not establish factual entailment. Model answers can contain inaccuracies.
- Scanned PDFs require OCR, which is not implemented.
- Large comparisons use a limited number of retrieved chunks; context and follow-up handling are limited.
- Local inference latency depends on hardware, model and input length.
- Conversation state is session-based, not a persistent chat archive.

## Privacy

The default model and embedding configuration uses local Ollama. Private PDFs, exported conversations, backup files and virtual environments are excluded from version control. Do not upload confidential documents or screenshots to the public repository.

## Project structure

```text
AI-Document-Assistant/
  app.py
  requirements.txt
  .gitignore
  README.md
```

## Author

[Sai Priiya Pasam](https://github.com/SaiPriiyaPasam02)
