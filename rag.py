#!/usr/bin/env python3
"""rag.py - RAG co ban cho tai lieu phap luat ngan hang (tieng Viet).

Lenh:
  python rag.py ingest docs/                 # nap tai lieu, tao index/
  python rag.py ask "cau hoi"                # hoi 1 cau
  python rag.py eval qa.jsonl [--judge]      # do chat luong
  
"""
import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

INDEX_DIR = Path("index")
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
CHUNK_TOKENS = 512
OVERLAP_TOKENS = 64
CAND_K = 20          # so ung vien moi nhanh truoc khi tron
FINAL_K = 5          # so doan dua vao LLM
RRF_K = 60
REFUSE_THRESHOLD = 0.30   # chinh lai bang dev set (xem errors.csv)
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
REFUSAL = "Mình không tìm thấy thông tin đủ liên quan trong tài liệu để trả lời câu hỏi này."

SYSTEM_PROMPT = (
    "Bạn là trợ lý hỏi đáp về quy định ngân hàng tại Việt Nam. "
    "Chỉ trả lời dựa trên NGỮ CẢNH được cung cấp. Sau mỗi ý, ghi nguồn dạng [1], [2] "
    "theo số thứ tự đoạn ngữ cảnh. Nếu ngữ cảnh không đủ để trả lời, hãy nói rõ là không đủ "
    "thông tin, tuyệt đối không tự bịa. Trả lời bằng tiếng Việt, ngắn gọn."
)

_embedder = None
_reranker = None


def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
        _embedder.max_seq_length = 1024
    return _embedder


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL, max_length=1024)
    return _reranker


# ---------------------------------------------------------------- ingest
def read_doc(path):
    ext = path.suffix.lower()
    if ext in (".txt", ".md"):
        return path.read_text(encoding="utf-8", errors="ignore")
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    if ext == ".docx":
        import docx
        return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    return ""


ARTICLE_RE = re.compile(r"^\s*(Điều\s+\d+[a-zA-Z]?)\s*[.:]", re.M)


def split_articles(text):
    """Tach van ban theo 'Dieu N.'; tra ve [(nhan, noi_dung)]."""
    ms = list(ARTICLE_RE.finditer(text))
    if not ms:
        return [("Toàn văn", text)]
    parts = []
    if text[: ms[0].start()].strip():
        parts.append(("Mở đầu", text[: ms[0].start()]))
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        label = re.sub(r"\s+", " ", m.group(1))
        body = text[m.start():end]
        if i + 1 == len(ms):            # Dieu cuoi: tach phan Phu luc ra rieng
            parts.extend(split_appendix(label, body))
        else:
            parts.append((label, body))
    return parts


APPENDIX_RE = re.compile(
    r"Phụ\s+lục\s+(?:số\s+)?(\d+[a-zA-Z]?|[IVX]+)\s*\(\s*(?:Ban\s+hành|Kèm\s+theo)", re.I)


def split_appendix(label, body):
    """Phu luc nam sau Dieu cuoi -> nhan 'Phu luc N' thay vi gan vao Dieu cuoi."""
    ms = list(APPENDIX_RE.finditer(body))
    if not ms:
        return [(label, body)]
    out = [(label, body[: ms[0].start()])]
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(body)
        out.append((f"Phụ lục {m.group(1)}", body[m.start():end]))
    return out


def window(text, tok):
    """Dieu ngan giu nguyen; Dieu dai cat cua so 512 token, gac 64 token."""
    ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
    if len(ids) <= CHUNK_TOKENS:
        return [text.strip()]
    step = CHUNK_TOKENS - OVERLAP_TOKENS
    out = []
    for s in range(0, len(ids), step):
        out.append(tok.decode(ids[s:s + CHUNK_TOKENS]).strip())
        if s + CHUNK_TOKENS >= len(ids):
            break
    return out


def ingest(folder):
    import faiss
    emb = get_embedder()
    tok = emb.tokenizer
    chunks = []
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix.lower() not in (".txt", ".md", ".pdf", ".docx"):
            continue
        text = read_doc(p)
        if not text.strip():
            print("Bo qua (khong doc duoc chu):", p.name)
            continue
        n0 = len(chunks)
        for art, body in split_articles(text):
            for piece in window(body, tok):
                if len(piece) > 20:
                    chunks.append({"doc": p.stem, "article": art, "text": piece})
        print(f"{p.name}: {len(chunks) - n0} chunk")
    if not chunks:
        sys.exit("Khong co chunk nao. Kiem tra thu muc tai lieu.")
    vecs = emb.encode([c["text"] for c in chunks], batch_size=16,
                      normalize_embeddings=True, show_progress_bar=True)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(np.asarray(vecs, dtype="float32"))
    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    print(f"Xong: {len(chunks)} chunk -> {INDEX_DIR}/")


# ---------------------------------------------------------------- retrieve
def tokenize(text):
    return re.findall(r"\w+", text.lower())


class Retriever:
    def __init__(self):
        import faiss
        from rank_bm25 import BM25Okapi
        self.chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def search(self, q, k=CAND_K):
        qv = get_embedder().encode([q], normalize_embeddings=True)
        _, ids = self.index.search(np.asarray(qv, dtype="float32"), k)
        dense = [int(i) for i in ids[0] if i >= 0]
        sc = self.bm25.get_scores(tokenize(q))
        bm = [int(i) for i in np.argsort(-sc)[:k]]
        return dense, bm


def rrf(rank_lists, k=RRF_K):
    score = {}
    for lst in rank_lists:
        for r, i in enumerate(lst, 1):
            score[i] = score.get(i, 0.0) + 1.0 / (k + r)
    return sorted(score, key=score.get, reverse=True)


def retrieve(ret, q, cand=CAND_K):
    """Tra ve (fused_ids, reranked=[(id, diem)]) de do ca truoc va sau rerank."""
    dense, bm = ret.search(q, cand)
    fused = rrf([dense, bm])[:cand]
    scores = np.asarray(
        get_reranker().predict([(q, ret.chunks[i]["text"]) for i in fused]), dtype=float)
    if scores.min() < 0 or scores.max() > 1:      # logit -> xac suat
        scores = 1.0 / (1.0 + np.exp(-scores))
    order = np.argsort(-scores)
    return fused, [(fused[j], float(scores[j])) for j in order]


# ---------------------------------------------------------------- generate
def llm(user, system=None):
    from openai import OpenAI
    client = OpenAI()
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": user}]
    r = client.chat.completions.create(model=LLM_MODEL, messages=msgs, temperature=0)
    return r.choices[0].message.content.strip()


def build_context(ret, top):
    return "\n\n".join(
        f"[{n}] ({ret.chunks[i]['doc']}, {ret.chunks[i]['article']})\n{ret.chunks[i]['text']}"
        for n, (i, _) in enumerate(top, 1))


def ask(ret, q, thr=REFUSE_THRESHOLD, k=FINAL_K, fused=None, reranked=None):
    if reranked is None:
        fused, reranked = retrieve(ret, q)
    top = reranked[:k]
    if not top or top[0][1] < thr:
        return {"answer": REFUSAL, "refused": True, "top": top, "context": ""}
    ctx = build_context(ret, top)
    ans = llm(f"NGỮ CẢNH:\n{ctx}\n\nCÂU HỎI: {q}", SYSTEM_PROMPT)
    return {"answer": ans, "refused": False, "top": top, "context": ctx}


def cmd_ask(args):
    ret = Retriever()
    if args.no_llm:      # khong can API key: in cac doan tim duoc de ban tu dan vao chatbot
        fused, rer = retrieve(ret, args.question)
        top = rer[:args.k]
        print(f"\nCÂU HỎI: {args.question}\n")
        print(build_context(ret, top))
        print("\nDiem rerank:", ", ".join(f"[{n}] {s:.3f}" for n, (_, s) in enumerate(top, 1)))
        return
    res = ask(ret, args.question, args.thr, args.k)
    print("\n" + res["answer"] + "\n")
    print("Nguồn:")
    for n, (i, s) in enumerate(res["top"], 1):
        c = ret.chunks[i]
        print(f"  [{n}] {c['doc']} - {c['article']}  (điểm rerank {s:.3f})")


# ---------------------------------------------------------------- eval
def is_gold(chunk, row):
    if chunk["doc"] != row["gold_doc"]:
        return False
    ga = row.get("gold_article")
    return (not ga) or chunk["article"].lower() == ga.lower()


def first_rank(ids, ret, row):
    for r, i in enumerate(ids, 1):
        if is_gold(ret.chunks[i], row):
            return r
    return None


def judge(question, answer, ctx):
    out = llm(f"NGỮ CẢNH:\n{ctx}\n\nCÂU HỎI: {question}\n\nCÂU TRẢ LỜI: {answer}\n\n"
              "Mọi thông tin trong câu trả lời có được ngữ cảnh hỗ trợ không? "
              "Chỉ trả lời đúng một từ: CÓ hoặc KHÔNG.")
    return out.strip().upper().startswith("CÓ")


def cmd_eval(args):
    rows = [json.loads(l) for l in Path(args.file).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("gold_doc") != "TEN_FILE"]   # bo dong mau chua sua
    ret = Retriever()
    n_ans = n_unans = 0
    hit_b = hit_a = 0
    mrr_b = mrr_a = 0.0
    wrong_refuse = ok_refuse = 0
    judged = faithful = 0
    errors = []
    for row in rows:
        q = row["question"]
        fused, rer = retrieve(ret, q)
        top1 = rer[0][1] if rer else 0.0
        refused = top1 < args.thr
        top1_label = ""
        if rer:
            c = ret.chunks[rer[0][0]]
            top1_label = f"{c['doc']} - {c['article']}"
        if row.get("type") == "unanswerable":
            n_unans += 1
            if refused:
                ok_refuse += 1
            else:
                errors.append([q, "unanswerable", "khong tu choi", "", top1_label, f"{top1:.3f}", "", ""])
            continue
        n_ans += 1
        rb = first_rank(fused, ret, row)
        ra = first_rank([i for i, _ in rer], ret, row)
        hit_b += 1 if rb and rb <= FINAL_K else 0
        hit_a += 1 if ra and ra <= FINAL_K else 0
        mrr_b += 1.0 / rb if rb else 0.0
        mrr_a += 1.0 / ra if ra else 0.0
        gold = f"{row['gold_doc']} - {row.get('gold_article', '')}"
        if not (ra and ra <= FINAL_K):
            errors.append([q, "answerable", "truy hoi sai", gold, top1_label, f"{top1:.3f}", "", ""])
        if refused:
            wrong_refuse += 1
            errors.append([q, "answerable", "tu choi nham", gold, top1_label, f"{top1:.3f}", "", ""])
        elif args.judge:
            res = ask(ret, q, args.thr, FINAL_K, fused, rer)
            judged += 1
            if judge(q, res["answer"], res["context"]):
                faithful += 1
            else:
                errors.append([q, "answerable", "judge: khong duoc ho tro", gold, top1_label,
                               f"{top1:.3f}", res["answer"], ""])
    print(f"\nSo cau: {n_ans} tra loi duoc, {n_unans} khong tra loi duoc (nho: mau nho, chi mang tinh chi dan)")
    if n_ans:
        print(f"Recall@{FINAL_K}  truoc rerank: {hit_b / n_ans:.2f}   sau rerank: {hit_a / n_ans:.2f}")
        print(f"MRR         truoc rerank: {mrr_b / n_ans:.2f}   sau rerank: {mrr_a / n_ans:.2f}")
        print(f"Tu choi nham (cau tra loi duoc): {wrong_refuse}/{n_ans}")
    if n_unans:
        print(f"Tu choi dung (cau khong tra loi duoc): {ok_refuse}/{n_unans}")
    if judged:
        print(f"Faithfulness (LLM judge): {faithful}/{judged}")
    with open("errors.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["question", "type", "problem", "gold", "top1", "top1_score", "answer", "human_label"])
        w.writerows(errors)
    print(f"Ghi {len(errors)} dong vao errors.csv (cot human_label de ban tu danh nhan)")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="RAG co ban cho van ban ngan hang")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ingest"); a.add_argument("folder")
    b = sub.add_parser("ask"); b.add_argument("question")
    b.add_argument("--thr", type=float, default=REFUSE_THRESHOLD)
    b.add_argument("--k", type=int, default=FINAL_K)
    b.add_argument("--no-llm", action="store_true", help="chi in doan tim duoc, khong goi LLM")
    c = sub.add_parser("eval"); c.add_argument("file")
    c.add_argument("--thr", type=float, default=REFUSE_THRESHOLD)
    c.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    if args.cmd == "ingest":
        ingest(args.folder)
    elif args.cmd == "ask":
        cmd_ask(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
