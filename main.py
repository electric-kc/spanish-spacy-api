from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import spacy
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

nlp = spacy.load("es_core_news_sm")

class TextInput(BaseModel):
    text: str

@app.get("/")
def root():
    return {"message": "Spanish spaCy NLP API", "endpoints": ["/analyze", "/health"]}

@app.post("/analyze")
def analyze_text(input: TextInput):
    doc = nlp(input.text)
    words = []
    for token in doc:
        if token.is_alpha and len(token.text) > 2 and not token.is_stop:
            words.append({
                "word": token.text.lower(),
                "lemma": token.lemma_,
                "pos": token.pos_,
                "tag": token.tag_,
                "is_spanish": True
            })
    return {"words": words}

@app.get("/health")
def health():
    return {"status": "ok", "model": "es_core_news_sm"}
