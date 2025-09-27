from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os, requests


load_dotenv()

# Initialize FastAPI app FIRST
app = FastAPI(title="FAQ-Chatbot Backend")


INDEX_DIR = "faiss_index"
embed_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

class HFEmbeddings:
    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.encode(texts)]

    def embed_query(self, text):
        return self.model.encode([text])[0].tolist()

    def __call__(self, text):
        return self.embed_query(text)

hf = HFEmbeddings(embed_model)

# Load FAISS index
db = FAISS.load_local(INDEX_DIR, hf, allow_dangerous_deserialization=True)
retriever = db.as_retriever(search_type="similarity", search_kwargs={"k":3})

# Gemini API setup
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
MODEL = "gemini-2.5-flash"

class Question(BaseModel):
    question: str


def ask_gemini(prompt: str, max_tokens: int = 400):
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={GEMINI_KEY}"
    headers = {"Content-Type": "application/json"}
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": max_tokens}
    }
    r = requests.post(endpoint, headers=headers, json=body)
    if r.status_code != 200:
        raise HTTPException(status_code=r.status_code, detail=r.text)
    data = r.json()
    candidates = data.get("candidates", [])
    if not candidates:
        return "[ENGLISH] Sorry, I don’t have enough information.\n[MALAY] Maaf, tiada maklumat yang sesuai ditemui."
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join([p.get("text", "") for p in parts])


@app.post("/query")
async def query(q: Question):
    docs = retriever.get_relevant_documents(q.question)
    context = "\n---\n".join([d.page_content for d in docs])
    prompt = f"""
You are FAQ-Chatbot.
Answer the question below using the provided context. 

Always respond in two parts with these tags:
[ENGLISH]
<your english answer>
[MALAY]
<your malay answer>

Context:
{context}

Question:
{q.question}

Answer:
"""
    raw_answer = ask_gemini(prompt)

    # Split English + Malay
    english, malay = "", ""
    if "[ENGLISH]" in raw_answer and "[MALAY]" in raw_answer:
        parts = raw_answer.split("[MALAY]")
        english = parts[0].replace("[ENGLISH]", "").strip()
        malay = parts[1].strip()
    else:
        english = raw_answer
        malay = raw_answer

    return {"english_answer": english, "malay_answer": malay}
