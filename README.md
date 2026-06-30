# Sig Prediction System

Predicts standardized prescription sigs from raw input using RAG + GPT-4o-mini.

---

## First Time Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your OpenAI API key
Open `.env` and paste your key:
```
OPENAI_API_KEY=your-key-here
```

### 3. Create embeddings (ONE TIME ONLY)
```bash
python embed.py
```
This creates 3 files: `embeddings.npy`, `faiss.index`, `records.pkl`
Takes a few minutes. Never need to run again unless data changes.

---

## Running the API (Every Time)

```bash
python -m uvicorn api:app --reload
```

Server runs at: http://127.0.0.1:8000

---

## Testing

- **Browser docs:** http://127.0.0.1:8000/docs
- **Health check:** http://127.0.0.1:8000/health

---

## API Usage

**Endpoint:** `POST /predict`

**Request:**
```json
{
  "drug": "Metformin 500mg",
  "sig": "Take 1 tablet by mouth twice daily with meals"
}
```

**Response:**
```json
{
  "predicted_sig": "[Take 1 tablet by mouth twice daily with food]",
  "confidence": 0.9647,
  "top_matches": [...]
}
```

---

## Project Files

| File | Purpose |
|---|---|
| `embed.py` | One-time embedding script |
| `search.py` | Test vector search only |
| `predict.py` | Test full prediction pipeline |
| `api.py` | FastAPI server (main entry point) |
| `requirements.txt` | All dependencies |
| `.env` | API keys (never share this) |
| `embeddings.npy` | Saved vectors (52MB) |
| `faiss.index` | FAISS search index (52MB) |
| `records.pkl` | Original records for lookup (2.5MB) |
