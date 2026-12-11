# Lancement serveur par:
#  uv run uvicorn app.main:app --reload
#
# Serveur sur:
#  http://127.0.0.1:8000/docs

from fastapi import FastAPI, HTTPException, UploadFile, File
from contextlib import asynccontextmanager

from app.schemas import TextRequest, TextResponse
from app.models.text_model import load_text_model, predict_text

models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    models["text"] = load_text_model()
    yield
    models.clear()

app = FastAPI(
    title="Stay Prediction API",
    description="Analyse d'avis clients avec DistilBERT fine tuné",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict/text", response_model=TextResponse)
def predict_text_route(request: TextRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Le champ 'text' ne peut pas être vide")
    result = predict_text(models["text"], request.text)
    return TextResponse(text=request.text, **result)

