from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from typing import List
from random import choice

from .search import search

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "data", "employees.json"))

app = FastAPI(title="HR Resource Query Chatbot API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatIn(BaseModel):
    message: str
    top_k: int = 5

@app.get("/employees/search")
def employees_search(q: str, top_k: int = 5):
    res, parsed = search(q, DATA_PATH, top_k=top_k)
    return {"query": q, "parsed": parsed, "results": res}

def make_friendly_response(q, results):
    if not results:
        return "Sorry, I couldn’t find anyone matching your request. 😔"
    q_lower = q.lower()
    highlight_one = any(word in q_lower for word in ["best", "perfect", "recommend", "suggest", "who"])
    lines = []

    if highlight_one:
        top = results[0]["employee"]
        proj = top['projects'][0] if top['projects'] else "various projects"
        intro_phrases = [
            f"🌟 I’d recommend **{top['name']}**!",
            f"🚀 **{top['name']}** would be perfect for this role.",
            f"👉 You should definitely check out **{top['name']}**."
        ]
        intro = choice(intro_phrases)
        lines.append(
            f"{intro} With {top['experience_years']} years of experience, "
            f"they recently contributed to *{proj}*. Their skills include {', '.join(top['skills'])}, "
            f"and they are currently **{top['availability']}**. "
            f"This makes them a great fit for {', '.join(top.get('domains', [])) or 'relevant domains'}."
        )
        if len(results) > 1:
            others = [r["employee"]["name"] for r in results[1:3]]
            if others:
                lines.append(f"Other strong options are: {', '.join(others)}.")
    else:
        lines.append(f"I found {len(results)} people who match \"{q}\":")
        for r in results:
            e = r["employee"]
            lines.append(
                f"- **{e['name']}** ({e['experience_years']} yrs) — Skills: {', '.join(e['skills'])}, "
                f"Availability: {e['availability']}."
            )

    return "\n\n".join(lines)

@app.post("/chat")
def chat_endpoint(chat: ChatIn):
    try:
        res, parsed = search(chat.message, DATA_PATH, top_k=chat.top_k)
        reply = make_friendly_response(chat.message, res)
        return {"reply": reply}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
