import chromadb
from sentence_transformers import SentenceTransformer

DOCS = [
    {"source": "leave.pdf", "page": 1, "text": "Annual leave is 20 paid days per year. Apply 7 days early. Up to 5 unused days carry forward."},
    {"source": "leave.pdf", "page": 2, "text": "Sick leave is 10 days per year. Doctor note needed if absent over 2 consecutive days."},
    {"source": "leave.pdf", "page": 3, "text": "Maternity leave is 26 weeks paid, paternity is 15 days, and adoption leave is 12 weeks."},
    {"source": "hr.docx", "page": 1, "text": "Work from home allowed 3 days a week with manager approval. Core hours are 10 AM to 4 PM."},
    {"source": "hr.docx", "page": 2, "text": "Probation period is 6 months for new joiners with reviews at month 3 and month 6."},
    {"source": "hr.docx", "page": 3, "text": "Notice period is 60 days for engineers and 30 days for support staff after confirmation."},
    {"source": "security.pdf", "page": 1, "text": "Passwords need 14 characters with symbols and numbers. MFA is mandatory for VPN and email."},
    {"source": "security.pdf", "page": 2, "text": "Rotate API keys and database passwords every 90 days. Store secrets in Vault, never in Git."},
    {"source": "security.pdf", "page": 3, "text": "Report stolen or lost laptops within 2 hours for remote wipe and access block."},
    {"source": "expense.pdf", "page": 1, "text": "Book economy flights 10 days early. Airport cab limit is 1500 INR per trip."},
    {"source": "expense.pdf", "page": 2, "text": "Hotel limit is 6000 INR per night in metros and 4000 INR in smaller cities."},
    {"source": "expense.pdf", "page": 3, "text": "Daily food allowance is 1200 INR. Alcohol and personal entertainment are not covered."},
    {"source": "benefits.pdf", "page": 1, "text": "Health insurance covers spouse, kids, and parents up to 5 lakh INR cashless."},
    {"source": "benefits.pdf", "page": 2, "text": "Learning budget is 25000 INR per year for cloud or AI certification exams."},
    {"source": "notes.txt", "page": 1, "text": "Version 2.4 adds batch search, score threshold filters, and chunk overlap tuning."},
]

QUERIES = [
    ("how many annual leave days", "leave.pdf", 1),
    ("when is doctor note needed", "leave.pdf", 2),
    ("maternity and paternity leave days", "leave.pdf", 3),
    ("wfh days per week", "hr.docx", 1),
    ("new joiner probation period", "hr.docx", 2),
    ("notice period for engineers", "hr.docx", 3),
    ("password rules and mfa", "security.pdf", 1),
    ("how often to change api keys", "security.pdf", 2),
    ("laptop stolen what to do", "security.pdf", 3),
    ("airport cab reimbursement limit", "expense.pdf", 1),
    ("hotel room rate limit metro", "expense.pdf", 2),
    ("daily meal allowance travel", "expense.pdf", 3),
    ("parents health insurance limit", "benefits.pdf", 1),
    ("ai course certification budget", "benefits.pdf", 2),
    ("whats new in v2.4", "notes.txt", 1),
    ("unused leave carry forward", "leave.pdf", 1),
    ("wfh core working hours", "hr.docx", 1),
    ("where to keep db secrets", "security.pdf", 2),
    ("drinks covered in food bill", "expense.pdf", 3),
    ("child adoption leave days", "leave.pdf", 3),
]

def run_eval(name, model, size, overlap):
    col = chromadb.Client().get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
    docs, metas, ids = [], [], []
    for d in DOCS:
        words = d["text"].split()
        for i in range(0, len(words), max(1, size - overlap)):
            docs.append(" ".join(words[i : i + size]))
            metas.append({"source": d["source"], "page": d["page"]})
            ids.append(f"{name}_{len(ids)}")

    col.add(ids=ids, embeddings=model.encode(docs, normalize_embeddings=True).tolist(), documents=docs, metadatas=metas)
    res = col.query(query_embeddings=model.encode([q[0] for q in QUERIES], normalize_embeddings=True).tolist(), n_results=5)

    h1 = h3 = h5 = mrr = 0.0
    details = []
    for i, (q, src, pg) in enumerate(QUERIES):
        hits = [(m["source"], m["page"]) for m in res["metadatas"][i]]
        rank = hits.index((src, pg)) + 1 if (src, pg) in hits else None
        rr = 1 / rank if rank else 0.0
        h1 += rank == 1
        h3 += bool(rank and rank <= 3)
        h5 += bool(rank and rank <= 5)
        mrr += rr
        details.append((rr, 1 - res["distances"][i][0], q, f"{src} p.{pg}", f"{hits[0][0]} p.{hits[0][1]}", rank))

    n = len(QUERIES)
    return {"name": name, "chunks": len(docs), "h1": h1/n, "h3": h3/n, "h5": h5/n, "mrr": mrr/n, "details": details}

if __name__ == "__main__":
    model = SentenceTransformer("all-MiniLM-L6-v2")
    a = run_eval("config_a_coarse", model, size=30, overlap=0)
    b = run_eval("config_b_fine", model, size=10, overlap=3)

    print(f"\nConfig A: hit@3 {a['h3']:.2f}, MRR {a['mrr']:.2f} | Config B: hit@3 {b['h3']:.2f}, MRR {b['mrr']:.2f}\n")
    print(f"{'Config':<16} | {'Chunks':<6} | {'Hit@1':<5} | {'Hit@3':<5} | {'Hit@5':<5} | {'MRR':<5}")
    print("-" * 55)
    for r in (a, b):
        print(f"{r['name']:<16} | {r['chunks']:<6} | {r['h1']:<5.2f} | {r['h3']:<5.2f} | {r['h5']:<5.2f} | {r['mrr']:<5.2f}")

    print("\n--- 3 Worst Queries (Config A) ---")
    for rr, score, q, exp, got, rank in sorted(a["details"])[:3]:
        fix = "Chunking (split multi-topic sentences)" if any(w in q for w in ["carry", "hours", "adoption"]) else ("Embedding (synonym gap: drinks vs alcohol)" if "drinks" in q else "Metadata filter (doc_type/source)")
        print(f"Query: '{q}' | Expected: {exp} | Top-1: {got} ({score:.2f}) | Rank: {rank or 'Miss'} -> Fix: {fix}")
