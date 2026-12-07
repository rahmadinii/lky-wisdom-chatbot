# Ask Lee Kuan Yew — Archival Persona RAG Chatbot

An archival persona chatbot grounded strictly in declassified speeches from the **National Archives of Singapore (NAS)** and Lee Kuan Yew's memoirs. Built with a Flask SSE streaming backend, custom *Editorial Statesman Archive* UI, dense vector retrieval (`gemini-embedding-001`), and an automated LLM-as-a-Judge evaluation suite.

<img width="1867" height="937" alt="image" src="https://github.com/user-attachments/assets/ffa9edee-232f-4310-9700-4f85de87bf39" />

## Key Features
- **Grounded Archival Retrieval (RAG):** 98 indexed primary-source segments (1965–2013) retrieved via cosine similarity (`embeddings_cache.json`) with configurable `Top-K`, `Temperature`, and out-of-scope similarity filtering.
- **Dual Rhetorical Registers:** Switch dynamically between *Statesman / Speeches* and *Memoir / Reflective* modes powered by `gemini-3.5-flash` and `gemini-3.5-flash-lite`.
- **Verifiable Citations & Speech Explorer:** Collapsible primary-source citations with similarity scores, plus an interactive *NAS Speech Archives* browser and *RAG Evaluation Logs* dashboard.
- **Full Dialogue Management:** Persistent `localStorage` session history, real-time session filtering, inline prompt editing, response copying, regeneration, and stream interruption (`Stop Generating`).

## Project Structure
- `server.py` — Flask backend & Server-Sent Events (SSE) streaming API (`/api/chat`, `/api/meta`)
- `rag_engine.py` — Vector embedding retrieval, persona guardrails, and Gemini synthesis engine
- `templates/index.html` — Editorial Statesman Archive frontend UI
- `ingest_pdfs.py` — PDF ingestion and archival artifact cleaning pipeline
- `eval.py` — Automated LLM-as-a-Judge evaluation script
- `data/` — Indexed corpus (`lky_corpus.json`), precomputed embeddings (`embeddings_cache.json`), evaluation logs (`eval_results.json`), and primary NAS PDFs

## Local Setup
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set your Gemini API key:**
   - **macOS / Linux:**
     ```bash
     export GEMINI_API_KEY="your_api_key_here"
     ```
   - **Windows (PowerShell):**
     ```powershell
     $env:GEMINI_API_KEY="your_api_key_here"
     ```

3. **Run the server:**
   ```bash
   python server.py
   ```
   Open `http://localhost:5000` in your browser.

## Running RAG Evaluation & Corpus Ingestion (Optional)
Precomputed embeddings (`data/embeddings_cache.json`) and benchmark results (`data/eval_results.json`) are already included so the app runs out of the box. To re-run the evaluation suite or re-index the PDFs:
```bash
python eval.py         # Run automated LLM-as-a-Judge RAG evaluation
python ingest_pdfs.py  # Re-extract and clean primary NAS PDF segments
```
