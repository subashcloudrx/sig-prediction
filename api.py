import os
import logging
import faiss
import pickle
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel, Field

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
INDEX_PATH   = "faiss.index"
RECORDS_PATH = "records.pkl"
MODEL_NAME   = "all-MiniLM-L6-v2"
TOP_K        = 5
GPT_MODEL    = "gpt-4o-mini"
# ─────────────────────────────────────────────────────────────────────────────

load_dotenv()
client  = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
API_KEY = os.getenv("API_KEY")

api_key_header = APIKeyHeader(name="X-API-Key")


def verify_api_key(key: str = Security(api_key_header)):
    if not API_KEY:
        raise HTTPException(status_code=500, detail="API_KEY not configured on server")
    if key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

# ── App state ─────────────────────────────────────────────────────────────────
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading embedding model...")
    state["embed_model"] = SentenceTransformer(MODEL_NAME)

    logger.info("Loading FAISS index and records...")
    state["index"] = faiss.read_index(INDEX_PATH)
    with open(RECORDS_PATH, "rb") as f:
        state["records"] = pickle.load(f)

    logger.info(f"Ready — {state['index'].ntotal:,} vectors loaded.")
    yield
    state.clear()


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Sig Prediction API",
    description="Predicts standardized sig from raw prescription sig using RAG + GPT",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Request & Response models ─────────────────────────────────────────────────
class PredictRequest(BaseModel):
    drug: str = Field(..., min_length=1, max_length=300)
    sig:  str = Field(..., min_length=1, max_length=500)


class MatchResult(BaseModel):
    score:           float
    prescribed_drug: str
    prescribed_sig:  str
    transferred_sig: str


class PredictResponse(BaseModel):
    predicted_sig: str
    confidence:    float
    top_matches:   list[MatchResult]


# ── Helper functions ──────────────────────────────────────────────────────────
def search_similar(drug: str, sig: str, top_k: int = TOP_K) -> list[dict]:
    query_text   = f"Drug: {drug.strip()} | Sig: {sig.strip()}"
    query_vector = state["embed_model"].encode([query_text], convert_to_numpy=True)
    faiss.normalize_L2(query_vector)

    scores, indices = state["index"].search(query_vector, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        record = state["records"][idx]
        results.append({
            "score":           round(float(score), 4),
            "prescribed_drug": record["prescribed_drug"],
            "prescribed_sig":  record["prescribed_sig"],
            "transferred_sig": record["transferred_sig"],
        })
    return results


def build_prompt(drug: str, sig: str, similar_sigs: list) -> str:
    examples = ""
    for i, match in enumerate(similar_sigs, 1):
        examples += f"""
Example {i} (similarity: {match['score']}):
  Drug   : {match['prescribed_drug']}
  Sig    : {match['prescribed_sig']}
  Output : {match['transferred_sig']}
"""
    return f"""You are a pharmacy sig expert. Your job is to convert a raw prescription sig into a clean, standardized human-readable format.

Here are {len(similar_sigs)} similar historical examples to guide you:
{examples}
Now convert this new sig following the same pattern as the examples above:
  Drug   : {drug}
  Sig    : {sig}
  Output : """


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":         "ok",
        "vectors_loaded": state["index"].ntotal,
    }


@app.post("/predict", response_model=PredictResponse, dependencies=[Security(verify_api_key)])
def predict(request: PredictRequest):
    """Predict the standardized sig for a given drug and raw sig."""
    logger.info(f"Predict request — drug: {request.drug[:60]!r}")

    similar_sigs = search_similar(request.drug, request.sig)

    prompt = build_prompt(request.drug, request.sig, similar_sigs)

    try:
        response = client.chat.completions.create(
            model=GPT_MODEL,
            messages=[
                {"role": "system", "content": "You are a pharmacy sig standardization expert. Return only the standardized sig output, nothing else."},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.1,
            max_tokens=150,
        )
    except OpenAIError as e:
        logger.error(f"OpenAI error: {e}")
        raise HTTPException(status_code=502, detail="Upstream AI service error. Please try again.")

    predicted_sig = response.choices[0].message.content.strip()
    logger.info(f"Predicted: {predicted_sig[:80]!r}")

    return PredictResponse(
        predicted_sig=predicted_sig,
        confidence=similar_sigs[0]["score"],
        top_matches=[MatchResult(**m) for m in similar_sigs],
    )
