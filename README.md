# 🐇 Talking Rabbitt — MVP

Conversational AI analytics. Upload a CSV, ask questions in plain English, get instant answers + auto-charts.

## Stack
- **Streamlit** — UI framework
- **Pandas** — data processing
- **OpenAI API** — natural language understanding (gpt-3.5-turbo)
- **Matplotlib** — auto-visualizations

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

### 3. Open in browser
```
http://localhost:8501
```

### 4. Use the app
1. Paste your **OpenAI API key** in the sidebar
2. Upload a **CSV file** (use `sample_data.csv` to test)
3. Ask any question like:
   - *"Which region had the highest revenue?"*
   - *"What is the total sales by category?"*
   - *"Show me the trend over months"*
4. A chart auto-generates based on your question

## Deploy to Streamlit Cloud (Free)
1. Push this folder to a GitHub repo
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo → Deploy
4. Add `OPENAI_API_KEY` in Streamlit secrets

## Files
```
talking-rabbitt/
├── app.py              # Main Streamlit app
├── requirements.txt    # Python dependencies
├── sample_data.csv     # Test dataset (sales data)
└── README.md
```
