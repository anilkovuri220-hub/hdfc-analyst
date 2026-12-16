# hdfc-analyst
RAG agent for HDFC bank 

# 1. Activate the virtual environment and install dependencies
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install sentence-transformers

# 2. Build the index (skip any step you've already done)
python src/parse.py parse data/raw
python src/chunker.py chunk
python src/indexer.py build

# 3. Add your key. Use .env locally; secrets.toml also works.
#    .env contents:
#      ANTHROPIC_API_KEY=sk-ant-...
#      LLM_BUDGET_USD=0.50

# 4. Quick check from the command line, before the UI
python src/ask.py "What was the net interest margin in FY2026?"

# 5. Launch the app
streamlit run app.py