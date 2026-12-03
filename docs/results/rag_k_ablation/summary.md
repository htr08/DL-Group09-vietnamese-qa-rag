# Ablation số đoạn ngữ cảnh `k ∈ {3, 5, 10}` đưa vào LLM (`domain_dev`)

- **Commit:** `99e456f` (dirty=False) | **Model:** `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 (bnb_4bit_compute_dtype=float16)) | **Prompt:** `v1` | **max_new_tokens:** `256`
- **Retrieval:** Hybrid RRF (`rrf_k=60`, `rerank=False`, `pool_k=10`) | **Tập dữ liệu:** `domain_dev` (30 câu; `limit=None`, `dry_run=False`)

## 1. Bảng kết quả theo `k`

| top_k | R@k (tiền tố) | R@k (khớp chính xác) | MRR@k | EM (bỏ `[n]`) | F1 (bỏ `[n]`) | Chứa đáp án | Trích đúng gold | Lỗi citation | Từ chối sai | Từ chối đúng (OOS) | Lẫn CJK | Độ trễ TB / p95 (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3 | 1.0000 | 0.8148 | 0.9630 | 0.2222 | 0.5902 | 0.9630 | 0.8889 | 0 | 0.0000 (0/27) | 1.0000 (3/3) | 0.0000 | 1.757 / 2.615 |
| 5 | 1.0000 | 0.8148 | 0.9630 | 0.1111 | 0.5063 | 0.9630 | 0.8519 | 1 | 0.0370 (1/27) | 1.0000 (3/3) | 0.0000 | 2.278 / 3.175 |
| 10 | 1.0000 | 0.8148 | 0.9630 | 0.1481 | 0.5052 | 0.9630 | 0.8889 | 1 | 0.0370 (1/27) | 1.0000 (3/3) | 0.0000 | 2.840 / 3.944 |

## 2. Kiểm định ghép cặp Paired Bootstrap 95% CI (F1 đã bỏ `[n]`)

| So sánh (A − B) | Chỉ số | Ước lượng (Δ) | 95% CI | 95% CI không chứa 0? |
| :--- | :--- | :---: | :---: | :---: |
| k=3 - k=5 | F1 (in-scope, stripped [n]) | +0.0839 | [+0.0254, +0.1542] | Không chứa 0 (chưa hiệu chỉnh đa so sánh) |
| k=3 - k=10 | F1 (in-scope, stripped [n]) | +0.0850 | [+0.0042, +0.1765] | Không chứa 0 (chưa hiệu chỉnh đa so sánh) |
| k=5 - k=10 | F1 (in-scope, stripped [n]) | +0.0012 | [-0.0669, +0.0792] | Chứa 0 |

> **Nhận xét CI:** Một số cặp có 95% CI không chứa 0 nhưng chưa hiệu chỉnh đa so sánh (3 cặp, `n=27`) và F1 còn chịu ảnh hưởng độ dài câu trả lời, nên chưa dùng kết quả này làm căn cứ kết luận chọn `k` khi chưa có kết quả chấm mù.

## 3. Lưu ý và giới hạn

- **Ảo giác (chưa đo tự động):** Bảng trên chưa phải kết quả về tỷ lệ ảo giác cho Bảng 4 (`docs/project_plan.md`). Đã xuất `blind_items.jsonl` (ẩn `top_k` và bỏ `sources` để tránh lộ độ dài 3/5/10); `blind_key.json` giữ cục bộ và không commit lên nhánh chung cho tới khi chấm xong.
- **EM/F1 và độ dài câu trả lời:** LLM sinh câu trả lời dài tự nhiên nên F1 chịu ảnh hưởng trực tiếp bởi độ dài câu trả lời (cùng tỉ lệ `Chứa đáp án` ở mức `0.9630` = 26/27 trên cả 3 mức `k` ở lần chạy chính thức). EM/F1 chỉ mang tính tham khảo.
- **Recall và từ chối:** `R@k (tiền tố)` bão hòa từ `k=3` (`1.0000` khi đủ 27 câu). Từ chối sai là `0/27` (`k=3`) và `1/27` (`k=5, 10`) — chênh 1 câu trên 27 chưa đủ kết luận; từ chối đúng OOS là `3/3` ở cả ba `k`.
- **Độ trễ:** `retrieval_seconds` dùng chung một giá trị pool (`pool_k=10`) cho cả ba `k`, nên chênh lệch độ trễ giữa các `k` chỉ phản ánh thời gian sinh câu trả lời của LLM.
