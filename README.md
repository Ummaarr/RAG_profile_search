# RAG Profile Search

An AI-powered profile search bar that uses Retrieval-Augmented Generation (RAG) to retrieve and summarize applicant profiles. The project runs fully locally using free, open-source tooling while remaining ready for Supabase or Odoo integration later.

## Features

- 🔍 **Semantic Search**: Find relevant profiles using natural language queries
- 📊 **FAISS Vector Store**: Fast similarity search using local embeddings
- 🤖 **AI Summarization**: Optional LLM-powered summaries (can run without it)
- 💻 **Streamlit UI**: Interactive web interface for searching profiles
- 📁 **CSV Support**: Works with local CSV files (ready for Supabase/Odoo integration)

## Project Structure

```
rag-profile-search/
├── data/
│   └── profiles.csv          # Your applicant profiles dataset
├── app/
│   ├── build_index.py        # Script to build FAISS vector index
│   ├── rag_search.py         # Core RAG search logic
│   └── ui_app.py             # Streamlit web interface
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Prerequisites

- **Python 3.8+** (Python 3.14 may have some compatibility issues with pyarrow)
- **pip** package manager
- **8GB+ RAM** recommended (can work with less if LLM is disabled)

## Installation & Setup

### Step 1: Install Python Dependencies

Open a terminal (PowerShell on Windows) and navigate to the project directory:

```powershell
cd D:\projects\rag-profile-search
```

Install the required packages:

```powershell
# If you encounter pyarrow issues on Python 3.14, install streamlit separately:
pip install streamlit --no-deps
pip install langchain sentence-transformers faiss-cpu pandas
```

Or if the above works:

```powershell
pip install -r requirements.txt
```

### Step 2: Build the Vector Index

This step creates embeddings for all profiles and builds the search index:

```powershell
python app/build_index.py
```

You should see output like:
```
Loading profiles from CSV...
Building FAISS index...
Index built successfully! Saved to: data/faiss_index
```

**Note**: Re-run this command whenever you update `data/profiles.csv`.

### Step 3: Run the Application

You have two options depending on your system's memory:

#### Option A: Run WITH LLM Summarization (Requires Ollama)

If you have enough GPU/RAM memory (8GB+ recommended):

1. **Install Ollama** (if not already installed):
   - Download from: https://ollama.com/download/windows
   - Add Ollama to your PATH

2. **Download a model**:
   ```powershell
   ollama pull tinyllama
   # Or for better quality (requires more memory):
   # ollama pull llama3.2:1b
   ```

3. **Start Ollama service** (in a separate terminal):
   ```powershell
   ollama serve
   ```
   Keep this terminal open.

4. **Run the Streamlit app** (in another terminal):
   ```powershell
   streamlit run app/ui_app.py
   ```

5. **Open your browser** to the URL shown (usually `http://localhost:8501`)

#### Option B: Run WITHOUT LLM (Recommended for Low Memory Systems)

If you have limited GPU/RAM memory or encounter memory errors:

1. **Disable LLM summarization** by setting an environment variable:
   ```powershell
   $env:DISABLE_LLM = "1"
   streamlit run app/ui_app.py
   ```

2. **Or the app will automatically fall back** if it detects memory errors - no configuration needed!

3. **Open your browser** to the URL shown (usually `http://localhost:8501`)

**What works without LLM:**
- ✅ Semantic search (finding relevant profiles)
- ✅ Profile ranking by similarity  
- ✅ Full profile display with all details
- ✅ Template-based summary (shows key info)

**What's disabled:**
- ❌ AI-generated natural language summaries

### Step 4: Search for Profiles

Once the app is running in your browser:

1. Enter a natural language query in the search box, for example:
   - `Python developer in Delhi with API experience`
   - `Data scientist with machine learning skills`
   - `Frontend engineer in Mumbai`

2. Click **Search** or press Enter

3. View the results:
   - **Summary section**: AI-generated summary (if LLM enabled) or template-based summary
   - **Profile cards**: Detailed information for each matching candidate

## Quick Start (All-in-One Commands)

### For systems WITH enough memory:

```powershell
# Terminal 1: Start Ollama
ollama serve

# Terminal 2: Run the app
python app/build_index.py
streamlit run app/ui_app.py
```

### For systems WITHOUT enough memory:

```powershell
# Build index and run without LLM
python app/build_index.py
$env:DISABLE_LLM = "1"
streamlit run app/ui_app.py
```

## Environment Variables

### Optional Variables

- `DISABLE_LLM`: Set to `"1"`, `"true"`, or `"yes"` to disable LLM summarization (useful for low-memory systems)
  ```powershell
  $env:DISABLE_LLM = "1"
  ```

- `OLLAMA_MODEL`: Specify which Ollama model to use (default: `tinyllama`)
  ```powershell
  $env:OLLAMA_MODEL = "llama3.2:1b"
  ```

- `TOP_K_RESULTS`: Number of top results to return (default: `3`)
  ```powershell
  $env:TOP_K_RESULTS = "5"
  ```

### For Future Supabase/Odoo Integration

If you later switch to Supabase or Odoo as the data source, create a `.env` file with:

- `SUPABASE_URL`
- `SUPABASE_KEY`

`rag_search.py` and `build_index.py` are already structured to read these values when provided.

## Troubleshooting

### Issue: "ModuleNotFoundError" or "No module named 'langchain'"

**Solution**: Install dependencies:
```powershell
pip install langchain sentence-transformers faiss-cpu pandas streamlit
```

### Issue: "pyarrow" installation fails (Python 3.14)

**Solution**: Install streamlit without dependencies first:
```powershell
pip install streamlit --no-deps
pip install langchain sentence-transformers faiss-cpu pandas
```

### Issue: "Ollama call failed with status code 500" or "model requires more system memory"

**Solution**: Disable LLM summarization:
```powershell
$env:DISABLE_LLM = "1"
streamlit run app/ui_app.py
```

The app will automatically use a template-based summary instead.

### Issue: "ollama is not recognized as an internal or external command"

**Solution**: 
1. Install Ollama from https://ollama.com/download/windows
2. Add Ollama to your PATH, or use the full path:
   ```powershell
   C:\Users\<YourUsername>\AppData\Local\Programs\Ollama\ollama.exe serve
   ```

### Issue: "IndexNotBuiltError" or "FAISS index not found"

**Solution**: Build the index first:
```powershell
python app/build_index.py
```

### Issue: Streamlit app shows errors or doesn't load

**Solution**: 
1. Make sure you've built the index: `python app/build_index.py`
2. Check that `data/profiles.csv` exists and has the correct format
3. Restart the Streamlit app: Press `Ctrl+C` to stop, then run `streamlit run app/ui_app.py` again

## Data Source Options

- **CSV (default):** `data/profiles.csv` is loaded via pandas.
- **Supabase (optional):** Uncomment the Supabase sections in `build_index.py` and `rag_search.py`, install the `supabase` Python client, and load records from the `applicants` table.
- **Odoo (future):** Replace the data-loading stub with an XML-RPC or JSON-RPC client that fetches applicants from Odoo.

## Notes on Supabase Vector Integration

- Replace the FAISS vector store with `SupabaseVectorStore` from LangChain for cloud-hosted embeddings.
- Run the optional Supabase migrations to add a `match_documents` function and configure pgvector indexes.
- Ensure embeddings are stored and updated in Supabase whenever new applicant profiles are ingested.

## CSV File Format

Your `data/profiles.csv` should have the following columns:

```csv
name,role,skills,experience,location,summary
Alice Sharma,Data Scientist,"Python, Machine Learning, SQL",3 yrs,Bangalore,Worked on building predictive models...
Bob Mehta,Backend Developer,"Django, APIs, PostgreSQL",5 yrs,Delhi,Developed RESTful APIs for fintech...
```

**Required columns:**
- `name`: Candidate's name
- `role`: Job title/role
- `skills`: Comma-separated list of skills
- `experience`: Years of experience (e.g., "3 yrs", "5 years")
- `location`: City/location
- `summary`: Brief professional summary

## Updating Profiles

Whenever you update `data/profiles.csv`:

1. Rebuild the index:
   ```powershell
   python app/build_index.py
   ```

2. Refresh your browser (or restart Streamlit if needed)

## Development Tips

- **Rebuild the index** whenever `profiles.csv` changes
- **Test different models** by setting `OLLAMA_MODEL` environment variable
- **Customize UI** by editing `app/ui_app.py`
- **Adjust search results** by changing `TOP_K_RESULTS` environment variable
- **Debug issues** by checking the "Debug details" section in the Streamlit UI

## How It Works

1. **Index Building** (`build_index.py`):
   - Loads profiles from CSV
   - Creates embeddings using sentence-transformers
   - Stores embeddings in FAISS vector database

2. **Search** (`rag_search.py`):
   - Converts user query to embedding
   - Finds similar profiles using FAISS
   - Optionally generates AI summary using Ollama
   - Returns ranked results

3. **UI** (`ui_app.py`):
   - Streamlit interface for entering queries
   - Displays summaries and profile cards
   - Handles errors gracefully

## Deployment & Hosting

Want to deploy this app to the cloud? Check out **[DEPLOYMENT.md](DEPLOYMENT.md)** for detailed guides on:

- 🚀 **Streamlit Cloud** (easiest, free forever)
- ☁️ **Render** (good free tier, persistent storage)
- 🚂 **Railway** (great for Python apps)
- 🐳 **Fly.io** (container-based deployment)
- ☁️ **AWS/GCP/Azure** (production, enterprise)

**Quick Start**: For the easiest deployment, use **Streamlit Cloud** - it's free and takes 5 minutes to set up!

See [DEPLOYMENT.md](DEPLOYMENT.md) for step-by-step instructions.

## Future Enhancements

- [ ] Supabase integration for cloud-hosted vector store
- [ ] Odoo integration for enterprise HR systems
- [ ] Advanced filtering options
- [ ] Export search results
- [ ] Multi-language support

## License

MIT © 2025

