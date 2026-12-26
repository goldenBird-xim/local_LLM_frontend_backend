# Document Chat (free local models)

Upload text based PDFs, ask questions, inspect page excerpts, and revisit conversations. React calls FastAPI; LangChain splits PDF text; Chroma stores vectors; SQLite stores conversations. [Ollama](https://ollama.com/download/windows) runs both the chat and embedding models locally. No paid API key or Azure AD sign-in is required.

## First setup on Windows

1. Install Ollama from [its Windows download page](https://ollama.com/download/windows) and open it. In PowerShell, check `ollama --version`.
2. Download both small local models (about 338 MB combined, plus Ollama itself):

   ```powershell
   ollama pull gemma3:270m
   ollama pull all-minilm
   ollama list
   ```

3. In a PowerShell window, start the backend:

   ```powershell
   cd C:\Users\s303\Downloads\My\Self--free-local\backend
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   python -m uvicorn app:app --reload
   ```

   This separate copy starts without a `.venv` or `.env`. No API key is needed. Optional local model settings are shown in `.env.example`.

4. In a second PowerShell window, start the frontend:

   ```powershell
   cd C:\Users\s303\Downloads\My\Self--free-local\frontend
   npm install
   npm run dev
   ```

Open [http://localhost:5173](http://localhost:5173). Backend health is at [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health); API docs are at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Health reports which local model is missing when setup is incomplete.

On later runs, Ollama must be running. Then start the backend and frontend again; package installation and model downloads do not need repeating.

## How it works

1. PDF text is split into chunks and embedded by `all-minilm` through Ollama. Chroma stores the vectors locally.
2. The question is embedded with the same model. Similar PDF sections are retrieved.
3. `gemma3:270m` receives those sections and writes an answer with source numbers. The app saves answers and page excerpts in SQLite.

The 270M chat model is meant for testing the app flow; its answers may be noticeably weaker than larger models. Check citations. Scanned PDFs need OCR before upload. This is a single user local learning app, not a public deployment.

Data stays in `backend/data/` and is ignored by Git. The local vectors use a separate Chroma collection from any earlier OpenAI embeddings. If you change the embedding model later, existing PDFs need reindexing.

