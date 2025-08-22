
# HR Resource Query Chatbot

## Overview

The **HR Resource Query Chatbot** is an AI-powered assistant that allows HR managers to quickly search and retrieve employee information using natural language queries.
It combines a **FastAPI backend**, **Streamlit frontend**, and **embedding-based retrieval** for semantic search on employee datasets.

---

## Features

* Sample dataset of **20 employees** with realistic roles, skills, and experience
* **Semantic search** using `sentence-transformers` (`all-MiniLM-L6-v2`)
* **Endpoints** for both structured search (`/employees/search`) and natural language queries (`/chat`)
* **Template-based natural responses** for chatbot queries
* **Simple Streamlit chat UI** with API integration

---

## Architecture

* **Data Layer**: Employee dataset stored in `data/employees.json`
* **Retrieval Layer**: Embeddings generated using SentenceTransformers + cosine similarity (scikit-learn)
* **Backend (FastAPI)**:

  * `/employees/search` → search employees by query
  * `/chat` → natural query + retrieval results + text response
* **Frontend (Streamlit)**: Chat-style interface interacting with backend APIs
* **AI Development Support**: Project scaffolding and iterative refinement with AI tools

---

## Setup & Installation

### 1. Clone repository

```bash
git clone https://github.com/sreya-k-u-003/hr-resource-query-chatbot.git
cd hr-resource-chatbot
```

### 2. Create environment & install dependencies

```bash
python -m venv .venv  
# Activate
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate  

pip install -r requirements.txt
```

### 3. Run backend (FastAPI)

```bash
uvicorn backend.app.main:app --reload --port 8000
```

### 4. Run frontend (Streamlit) in another terminal

```bash
streamlit run frontend/streamlit_app.py
```

(Optional) Set API host for Streamlit:

```bash
export API_BASE="https://your-api-host"
```

---

## API Documentation

### 🔹 Search Employees

`GET /employees/search?q=Find Python developers with 3+ years&top_k=5`

### 🔹 Chat Query

`POST /chat`

```json
{
  "message": "Find developers who know both AWS and Docker",
  "top_k": 5
}
```

Response:

```json
{
  "response": "I found 2 employees who match your query...",
  "results": [...]
}
```

---

## AI Development Process

* **AI Tools Used**: ChatGPT, Claude, GitHub Copilot, Cursor IDE
* **AI Assistance**:

  * ChatGPT → Project skeleton (FastAPI + Streamlit), API logic, README drafting
  * Claude → Frontend (Streamlit) error handling & refinements
  * Copilot → Boilerplate functions and repetitive code
  * Cursor IDE → Inline AI-assisted debugging while coding
* **Code Split**: \~60% AI-assisted, \~40% hand-written/customized
* **AI Wins**: Faster prototyping, better dataset scaffolding, smoother error fixes
* **AI Limits**: Dataset realism, fine-tuning search logic, and architecture trade-offs were solved manually

---
## INNOVATION FROM MY END
Added voice input integration
(speech to  text)

## Technical Decisions

* **Model**: Used open-source `sentence-transformers` for embeddings (cost-free and local inference)
* **Why not OpenAI API?** → Chose local embeddings to avoid API cost, dependency, and privacy concerns
* **Backend**: FastAPI (fast, async, easy to expose REST APIs)
* **Frontend**: Streamlit (lightweight, rapid prototyping for chat UI)
* **Trade-offs**:

  * Local embeddings = slower than cloud APIs, but more private & cost-effective
  * Streamlit = simple UI, but limited customization vs React/Next.js

---

## Future Improvements
* Support **larger datasets** with vector DBs like FAISS or Pinecone
* Add **authentication/role-based access** for HR managers
* Deploy backend on **cloud hosting** (AWS/Render/Heroku)
* Add **analytics dashboard** for employee insights

---

## Demo

🔹 **Local Demo Instructions**:

1. Start FastAPI backend (`uvicorn`)
2. Start Streamlit frontend (`streamlit run`)
3. Visit [http://localhost:8501](http://localhost:8501)

frontend of the bot:
![alt text](image.png)

