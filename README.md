# ViFinBot – RAG hỏi đáp văn bản pháp luật thanh toán (tiếng Việt)

Đây là ViFinBot (chatbot tài chính tiếng Việt): hỏi đáp trên hai văn bản hợp nhất của Ngân hàng Nhà nước về thanh toán, trả lời có trích dẫn điều luật và **từ chối** khi câu hỏi nằm ngoài tài liệu.



## Dữ liệu

| Mã | Văn bản |
|---|---|
| `vbhn75-tt15` | Văn bản hợp nhất Thông tư 15/2024/TT-NHNN – cung ứng dịch vụ thanh toán không dùng tiền mặt (đã gộp các thông tư sửa đổi, ví dụ Thông tư 30/2025/TT-NHNN) |
| `vbhn76-tt40` | Văn bản hợp nhất Thông tư 40/2024/TT-NHNN – hoạt động cung ứng dịch vụ trung gian thanh toán (đã gộp các thông tư sửa đổi, ví dụ Thông tư 41/2025/TT-NHNN) |

## Kiến trúc

```
PDF -> đọc chữ -> tách theo "Điều N." -> chia cửa sổ 512 token (chồng 64)
   -> bge-m3 (embedding) + FAISS IndexFlatIP ┐
   -> BM25 (từ khóa)                          ├-> trộn RRF (k=60) -> 20 ứng viên
                                              ┘
   -> bge-reranker-v2-m3 (cross-encoder) chấm lại -> giữ 5 đoạn
   -> điểm cao nhất < 0.30 ?  -> từ chối (không gọi LLM)
   -> ngược lại: LLM trả lời, trích dẫn [1][2]
```

| Thành phần | Chọn |
|---|---|
| Embedding | `BAAI/bge-m3` |
| Tìm kiếm | FAISS (vector) + BM25 (từ khóa), trộn bằng Reciprocal Rank Fusion |
| Rerank | `BAAI/bge-reranker-v2-m3` |
| Ngưỡng từ chối | 0.30 (điểm rerank cao nhất) |
| LLM | Bất kỳ API tương thích OpenAI (đã chạy thử với Gemini qua endpoint tương thích OpenAI) |

## Cách chạy

```bash
pip install -r requirements.txt

# đặt 2 file PDF vào docs/ (vbhn75-tt15.pdf, vbhn76-tt40.pdf)
python rag.py ingest docs/

# hỏi, chỉ xem các đoạn được tìm ra (không cần key LLM)
python rag.py ask "Hạn mức giao dịch ví điện tử cá nhân mỗi tháng?" --no-llm

# hỏi có LLM
export OPENAI_API_KEY="..."        # không ghi key vào code
export OPENAI_BASE_URL="..."       # nếu dùng nhà cung cấp tương thích OpenAI
export LLM_MODEL="..."
python rag.py ask "Hạn mức giao dịch ví điện tử cá nhân mỗi tháng?"

# đánh giá
python rag.py eval qa.jsonl            # chỉ đo tìm kiếm và từ chối
python rag.py eval qa.jsonl --judge    # thêm faithfulness do LLM chấm
```

Định dạng `qa.jsonl` (mỗi dòng một câu):

```json
{"question": "...", "gold_doc": "vbhn76-tt40", "gold_article": "Điều 26", "type": "answerable"}
{"question": "...", "gold_doc": "", "gold_article": "", "type": "unanswerable"}
```

`eval` ghi các câu sai vào `errors.csv` (cột `human_label` để tự gán nhãn).

## Kết quả

Bộ test cuối cùng gồm **61 câu** (48 có đáp án + 13 ngoài phạm vi), gộp từ ba phần: bộ chính (21 câu), bộ khó (10 câu) và bộ mở rộng (30 câu, chủ yếu bổ sung cho `vbhn75-tt15`). Bộ chính và bộ khó đã được chạy riêng trước khi gộp.

**Kết quả trên bộ gộp 61 câu (chỉ đo tìm kiếm và từ chối, không gọi LLM):**

| Chỉ số | Trước rerank | Sau rerank |
|---|---|---|
| Recall@5 | 0.88 | **1.00** |
| MRR | 0.73 | **0.95** |

| Từ chối nhầm (câu có đáp án) | Từ chối đúng (câu ngoài phạm vi) |
|---|---|
| 0/48 | 12/13 |