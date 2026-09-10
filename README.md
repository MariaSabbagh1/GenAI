# Appliance Manual RAG Assistant

A local Retrieval-Augmented Generation (RAG) application for asking questions about appliance PDF manuals. The system extracts text from uploaded manuals, splits it into page-aware chunks, creates embeddings with Ollama, stores them in ChromaDB, and generates grounded answers with a local language model.

The application is designed to run locally, so uploaded manuals and questions remain on the user's machine.

## Features

- Upload PDF appliance manuals through a browser interface
- Extract text while preserving page numbers
- Split manual pages into overlapping chunks for better retrieval
- Generate embeddings locally with Ollama
- Persist vectors in ChromaDB
- Ask questions about an indexed manual
- Return answer sources with manual ID, page number, and chunk preview
- FastAPI backend with automatic OpenAPI documentation
- Plain HTML and JavaScript frontend with no frontend build step

## Architecture

```text
Browser frontend
      |
      | HTTP: upload_manual, ask
      v
FastAPI backend
      |
      +--> pypdf: extract text from PDF
      +--> chunker: create overlapping page-aware chunks
      +--> Ollama: create embeddings and generate answers
      +--> ChromaDB: persist and retrieve manual chunks
```

## Requirements

- Windows 10 or later
- Python 3.10 or newer
- Ollama
- At least one compatible Ollama chat model
- An Ollama embedding model

The current configuration uses:

| Purpose | Model |
| --- | --- |
| Text embeddings | `nomic-embed-text` |
| Answer generation | `llama3.2` |

The models can be changed in `backend/services/ollama_client.py`.

## Project Structure

```text
GenAI-main/
├── backend/
│   ├── app.py                  # FastAPI application and API routes
│   ├── rag_pipeline.py         # Indexing and question-answering workflow
│   ├── models/schemas.py        # Request and response models
│   └── services/
│       ├── chunker.py           # Page-aware overlapping chunking
│       ├── ollama_client.py     # Ollama embedding and chat requests
│       ├── pdf_loader.py         # PDF text extraction
│       └── vector_store.py       # ChromaDB persistence and queries
├── frontend/
│   ├── index.html               # Browser interface
│   └── main.js                  # Upload and question form logic
├── requirements.txt
└── README.md
```

Runtime data is created automatically under `backend/data/`:

- `backend/data/manuals/`: uploaded PDF files
- `backend/data/chroma/`: persistent ChromaDB data

These directories should not be committed to source control.

## Installation on Windows

Open PowerShell in the outer project directory:

```powershell
cd C:\Users\user\Downloads\GenAI-main
```

The repository currently contains a virtual environment named `venv`. If it does not exist, create it with:

```powershell
py -m venv venv
```

Install the dependencies into that environment:

```powershell
.\venv\Scripts\python.exe -m pip install -r .\GenAI-main\requirements.txt
```

If PowerShell allows script activation, you can activate the environment instead:

```powershell
.\venv\Scripts\Activate.ps1
```

## Ollama Setup

Install Ollama from [ollama.com](https://ollama.com), start the Ollama application, and download the configured models:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
```

Verify that Ollama is responding:

```powershell
(Invoke-WebRequest -UseBasicParsing http://127.0.0.1:11434/api/tags).Content
```

The backend expects Ollama at `http://localhost:11434`.

## Running the Application

The backend and frontend run in separate terminals.

### 1. Start the backend

From `C:\Users\user\Downloads\GenAI-main`:

```powershell
cd .\GenAI-main\backend
..\..\venv\Scripts\python.exe -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

The API is available at:

- Health check: http://127.0.0.1:8000/health
- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

A successful health check returns:

```json
{"status":"ok"}
```

### 2. Start the frontend

Open a second PowerShell terminal and run:

```powershell
cd C:\Users\user\Downloads\GenAI-main\GenAI-main\frontend
..\..\venv\Scripts\python.exe -m http.server 5500
```

Open the application in a browser:

http://127.0.0.1:5500

### 3. Use the assistant

1. Select a PDF manual.
2. Optionally enter a manual ID. If empty, the PDF filename is used.
3. Select **Upload & Index** and wait for indexing to finish.
4. Enter a question about the manual.
5. Select **Ask** to receive an answer and its source chunks.

The first upload can take time because every chunk is sent to Ollama for embedding. The first question can also take longer while the language model loads.

## API Reference

### Health check

```http
GET /health
```

### List indexed manuals

```http
GET /manuals
```

Example response:

```json
{
  "manual_ids": ["washing_machine_manual"]
}
```

### Upload and index a manual

```http
POST /upload_manual
Content-Type: multipart/form-data
```

Form fields:

- `file`: PDF file, required
- `manual_id`: optional identifier

PowerShell example:

```powershell
curl.exe -X POST http://127.0.0.1:8000/upload_manual `
  -F "file=@manual.pdf" `
  -F "manual_id=washing_machine_manual"
```

### Ask a question

```http
POST /ask
Content-Type: application/json
```

Request body:

```json
{
  "manual_id": "washing_machine_manual",
  "question": "How do I start a wash cycle?",
  "top_k": 5
}
```

Example response:

```json
{
  "answer": "...",
  "sources": [
    {
      "manual_id": "washing_machine_manual",
      "chunk_id": 3,
      "page": 4,
      "preview": "..."
    }
  ]
}
```

## Configuration

Ollama settings are currently defined in `backend/services/ollama_client.py`:

```python
OLLAMA_BASE_URL = "http://localhost:11434"
EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
```

Chunk size and overlap are defined in `backend/services/chunker.py`:

```python
max_chars = 1200
overlap_chars = 200
```

## Troubleshooting

### `Form data requires "python-multipart"`

Install the upload dependency in the project virtual environment:

```powershell
.\venv\Scripts\python.exe -m pip install python-multipart
```

It is included in the repository requirements file.

### Ollama connection errors

Make sure the Ollama application is running and verify the API:

```powershell
(Invoke-WebRequest -UseBasicParsing http://127.0.0.1:11434/api/tags).Content
```

Then verify the models:

```powershell
ollama list
```

Pull any missing model with `ollama pull nomic-embed-text` or `ollama pull llama3.2`.

### `ModuleNotFoundError`

Use the virtual-environment interpreter explicitly instead of the global Python installation:

```powershell
.\venv\Scripts\python.exe -m pip install -r .\GenAI-main\requirements.txt
```

### Port already in use

Start the backend on another port:

```powershell
..\..\venv\Scripts\python.exe -m uvicorn app:app --reload --host 127.0.0.1 --port 8001
```

If you change the backend port, update `API_BASE` in `frontend/main.js` accordingly.

### Scanned or image-only PDFs

`pypdf` extracts selectable text only. Image-only PDFs require an OCR step before indexing.

### Re-indexing the same manual

ChromaDB uses deterministic chunk IDs based on the manual ID. Uploading an already indexed manual with the same ID may produce duplicate-ID errors. Use a new manual ID or remove the existing `backend/data/chroma/` directory when a full reset is intended.

## Development Notes

- The backend uses FastAPI and Uvicorn.
- The frontend is static HTML and JavaScript; no Node.js installation is required.
- CORS is currently open for local development and should be restricted before production deployment.
- The application is intended for local use and does not include authentication or user management.

## License

No license has been defined for this project yet.
