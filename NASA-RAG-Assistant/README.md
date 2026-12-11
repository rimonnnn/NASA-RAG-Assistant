# NASA Space Assistant (RAG)

A local, source-grounded question-answering assistant about the Solar System. It loads the Markdown files bundled in `data/`, cleans and splits them, creates local Hugging Face embeddings, indexes them in ChromaDB, and answers questions through LangChain.

The app uses **Groq as the primary chat model** and **Google Gemini as the fallback model**. Both receive the same retrieved context and the same strict grounding prompt. The assistant should refuse when the local knowledge base does not contain enough evidence. Sources are returned as structured metadata and displayed below each answer.

## Features

- Local NASA-focused corpus bundled in `data/` (no runtime data scraping).
- Text cleaning and recursive chunking.
- Local sentence-transformer embeddings.
- Persistent Chroma vector database, built automatically on first run.
- LangChain retrieval-augmented generation (RAG).
- Groq primary model and Gemini fallback model.
- Structured response fields: `answer`, `sources`, `model`, `used_fallback`, and `grounded`.
- Session-based conversation memory, resettable from the sidebar.
- Streamlit chat interface.
- Windows setup and run scripts.

## Requirements

- Python 3.12 (64-bit recommended).
- A Groq API key for the primary model.
- A Google Gemini API key for the fallback model.
- Internet access on first setup to install packages and download the embedding model. After the index is built, source documents are read locally. Chat requests still require internet access to the model provider APIs.

## Run on Windows

1. Install Python 3.12 (64-bit) and make sure the Python Launcher (`py`) is installed.
2. Extract the ZIP or clone the repository.
3. Double-click `setup_windows.bat` (or run it from a terminal).
4. Open `.env` and add your API keys:

   ```env
   GROQ_API_KEY=your_groq_key
   GOOGLE_API_KEY=your_google_api_key
   ```

5. Double-click `run_windows.bat`.
6. Streamlit opens the app in your browser. On the first launch it downloads the embedding model and builds `chroma_db/` from `data/`.

Alternatively, from PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

Then edit `.env` with your real keys before asking questions.

## API keys

- Groq: create a key at https://console.groq.com/keys
- Google Gemini: create a key at https://aistudio.google.com/app/apikey

Never commit `.env` or publish API keys. The repository `.gitignore` excludes local secrets and the generated Chroma database.

## Project layout

```text
NASA-RAG-Assistant/
├── app.py
├── requirements.txt
├── setup_windows.bat
├── run_windows.bat
├── .env.example
├── .gitignore
├── data/
│   ├── 01_solar_system_overview.md
│   ├── 02_planet_profiles.md
│   ├── 03_sun_and_solar_activity.md
│   ├── 04_dwarf_planets.md
│   ├── 05_moons_and_rings.md
│   ├── 06_asteroids_comets_and_meteoroids.md
│   ├── 07_kuiper_belt_and_oort_cloud.md
│   ├── 08_space_exploration.md
│   └── sources.json
└── src/
    ├── __init__.py
    ├── data_pipeline.py
    └── rag_engine.py
```

## Data and citations

The Markdown knowledge files are concise educational summaries prepared for this demo from official NASA Science pages. Each file is mapped to its NASA source URL in `data/sources.json`. The app returns the source metadata for the chunks retrieved from those files. The bundled corpus is intentionally limited; questions outside its coverage should receive an abstention rather than an answer from general model knowledge.

Main NASA source pages:

- https://science.nasa.gov/solar-system/solar-system-facts/
- https://science.nasa.gov/solar-system/planets/
- https://science.nasa.gov/mercury/facts/
- https://science.nasa.gov/sun/facts/
- https://science.nasa.gov/dwarf-planets/
- https://science.nasa.gov/solar-system/moons/facts/
- https://science.nasa.gov/solar-system/kuiper-belt/facts/
- https://science.nasa.gov/solar-system/oort-cloud/facts/

## Hugging Face Spaces or Streamlit Community Cloud

The project is configured for Streamlit. To deploy it:

1. Push the project (including the complete `data/` directory) to a GitHub repository.
2. Create a Streamlit Community Cloud app and select `app.py` as the entry point.
3. Select Python 3.12 in the deployment settings.
4. Add these values in the app's Secrets settings (TOML format):

   ```toml
   GROQ_API_KEY = "your_groq_key"
   GOOGLE_API_KEY = "your_google_api_key"
   GROQ_MODEL = "openai/gpt-oss-120b"
   GEMINI_MODEL = "gemini-3.8-flash"
   ```

5. Deploy. ChromaDB is generated from the bundled `data/` files when the app starts. The generated database is ignored by Git because it can be rebuilt from the included source documents.

Do not put API keys in source code, README files, or committed `.env` files.

## Important limitations

- Conversation memory is temporary and isolated to the current Streamlit session. It is not a permanent user database.
- The LLM providers are external services; the local-only restriction applies to the knowledge corpus and retrieval, not to inference. The retrieved source excerpts are sent to the configured model provider to generate an answer.
- A similarity threshold is used before calling the model. Adjust `MIN_RELEVANCE_SCORE` in `.env` carefully if valid questions are being rejected or unrelated questions are retrieved.
- No RAG prompt can mathematically guarantee zero hallucinations. The app applies strict context-only instructions and returns the retrieved source list so answers can be checked.
