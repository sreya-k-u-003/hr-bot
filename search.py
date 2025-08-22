import json
import re
from typing import List, Dict, Any, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

_MODEL = None
_EMP_DATA = None
_EMP_DOCS = None
_EMP_EMB = None

def _load_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer('all-MiniLM-L6-v2')
    return _MODEL

def _load_data(path: str) -> Dict[str, Any]:
    global _EMP_DATA, _EMP_DOCS, _EMP_EMB
    if _EMP_DATA is None:
        with open(path, 'r') as f:
            _EMP_DATA = json.load(f)
        # build documents
        docs = []
        for e in _EMP_DATA["employees"]:
            doc = " | ".join([
                e["name"],
                "skills: " + ", ".join(e["skills"]),
                f"experience: {e['experience_years']} years",
                "projects: " + ", ".join(e["projects"]),
                "domains: " + ", ".join(e.get("domains", [])),
                f"availability: {e['availability']}"
            ])
            docs.append(doc)
        _EMP_DOCS = docs
        model = _load_model()
        _EMP_EMB = model.encode(docs, convert_to_numpy=True, normalize_embeddings=True)
    return _EMP_DATA

SKILL_ALIASES = {
    "ml": "machine learning",
    "machine learning": "machine learning",
    "reactnative": "react native",
    "react-native": "react native",
    "rn": "react native",
    "tf": "tensorflow",
    "cv": "computer vision",
    "nlp": "nlp",
    "docker": "docker",
    "k8s": "kubernetes",
    "gcp": "gcp",
    "aws": "aws",
}

def parse_query(q: str) -> Dict[str, Any]:
    ql = q.lower()
    # years like "3+ years" or "at least 2 yrs"
    yrs = None
    m = re.search(r'(\d+)\s*\+?\s*(?:years|yrs|year)', ql)
    if m:
        yrs = int(m.group(1))
    # extract skills by checking tokens against aliases and known skills
    tokens = re.findall(r"[a-zA-Z\+\#\.]+", ql)
    normalized = []
    for t in tokens:
        t = t.lower()
        if t in SKILL_ALIASES:
            normalized.append(SKILL_ALIASES[t])
        else:
            normalized.append(t)
    # top skills words
    skills = set()
    for w in normalized:
        if w in {"python","aws","docker","kubernetes","react","react native","tensorflow",
                 "pytorch","nlp","computer","vision","scikit","learn","node.js","node",
                 "graphql","xgboost","sql","gcp","fastapi","typescript","javascript","redux",
                 "opencv","serverless"}:
            # join multi-words like computer vision
            pass
    # rule-based multiword detection
    if "computer" in normalized and "vision" in normalized:
        skills.add("computer vision")
    if "react" in normalized and "native" in normalized:
        skills.add("react native")
    # direct skills
    for w in normalized:
        if w in {"python","aws","docker","kubernetes","react","tensorflow","pytorch","nlp",
                 "scikit-learn","sklearn","graphql","xgboost","sql","gcp","fastapi","typescript",
                 "javascript","redux","opencv","serverless"}:
            skills.add(w.replace("sklearn","scikit-learn"))
    # add alias-mapped terms
    for w in normalized:
        if w in {"machine learning"}:
            skills.add("Machine Learning")
    # domain hints
    domains = set()
    for d in ["healthcare","fintech","e-commerce","retail","saas","cloud","data","automotive",
              "manufacturing","fitness","adtech","foodtech","hr","support","telecom"]:
        if d in ql:
            domains.add(d)

    return {"years": yrs, "skills": {s.lower() for s in skills}, "domains": domains}

def search(q: str, data_path: str, top_k: int = 5) -> Tuple[List[Dict[str,Any]], Dict[str,Any]]:
    data = _load_data(data_path)
    model = _load_model()
    query_vec = model.encode([q], convert_to_numpy=True, normalize_embeddings=True)
    sim = cosine_similarity(query_vec, _EMP_EMB)[0]
    order = np.argsort(-sim)
    parsed = parse_query(q)

    results = []
    for idx in order:
        emp = data["employees"][idx]
        score = float(sim[idx])
        # apply soft filters
        ok = True
        reasons = []
        if parsed["years"] is not None and emp["experience_years"] < parsed["years"]:
            # soft filter: reduce score instead of dropping
            score *= 0.85
            reasons.append(f"has {emp['experience_years']} years (asked {parsed['years']}+)")
        if parsed["skills"]:
            missing = [s for s in parsed["skills"] if s not in [x.lower() for x in emp["skills"]]]
            if missing:
                score *= 0.88
                reasons.append("missing skills: " + ", ".join(sorted(set(missing))))
            else:
                reasons.append("skills match")
        if parsed["domains"]:
            has_domain = any(d in [x.lower() for x in emp.get("domains", [])] for d in parsed["domains"])
            if not has_domain:
                score *= 0.9
                reasons.append("domain not explicitly seen")
            else:
                reasons.append("domain experience")
        results.append({"employee": emp, "score": round(score, 4), "notes": "; ".join(reasons)})

    # sort by adjusted score
    results.sort(key=lambda x: -x["score"])
    return results[:top_k], parsed