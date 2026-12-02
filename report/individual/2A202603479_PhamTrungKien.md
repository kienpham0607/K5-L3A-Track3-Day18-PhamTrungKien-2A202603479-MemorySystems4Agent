# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Phạm Trung Kiên
- MSSV: 2A202603479
- Link repo và commit code đã chạy:
  - Tên repo nộp (mẫu đề): `K5-L34-Track3-DAY18-PhamTrungKien-2A202603479-MemorySystems4Agent`
  - Commit code đã chạy local: `fab9df1` (cập nhật lại SHA sau khi commit/push bài làm)
  - Link repo cá nhân: [điền sau khi fork/push]
- Python, hệ điều hành, lệnh cài đặt và chạy:
  - Python 3.12.10 · Windows 10 (PowerShell)
  - `python -m venv .venv`
  - `.\.venv\Scripts\Activate.ps1`
  - `python -m pip install -r lab/config/requirements.txt`
  - `python lab/tools/check_frozen.py`
  - `python lab/tools/test_lab.py lab/tests/autograder -q`
  - `python lab/tools/test_lab.py lab/tests/student -q`
  - `python lab/src/benchmark.py`
  - `python lab/tools/test_lab.py -q`

## Thiết kế CP1–CP3

Ba lớp nhớ tách riêng:

1. **Short-term / within-session:** Baseline giữ `SessionState.messages` theo `thread_id`; Advanced dùng `CompactMemoryManager` theo thread.
2. **Persistent `User.md`:** `UserProfileStore` map mỗi user → `profiles/<safe_id>/User.md`. ID có `..`, `/`, `\`, `:` bị `ValueError` để không thoát root; ID có khoảng trắng/ký tự ngoài ASCII được gắn thêm hậu tố SHA-256 ngắn (`--<digest>`) để hai user hợp lệ khác nhau (ví dụ `"ngọc"` vs `"ngạc"`, `"user a"` vs `"user_a"`) không bao giờ dùng chung file. Fact lưu dạng field có cấu trúc (`name`, `location`, `profession`, ...).
3. **Compact memory:** khi context vượt `threshold_tokens`, phần cũ vào summary (giữ fact sớm + cắt cứng ≤800 ký tự), giữ đúng `keep_messages` gần nhất; counter theo từng thread.

Estimator dùng chung: `estimate_tokens` ≈ `ceil(len/4)`, chuỗi rỗng/whitespace = 0.

Extraction (`extract_profile_updates`) bỏ câu hỏi/`question-like`, bỏ nhiễu họp/đùa, xử lý correction (`không còn ở… chuyển sang…`, đổi nghề), merge `response_style`/`interests` thay vì ghi đè mất fact cũ.

Baseline quên ở thread mới; Advanced đọc lại hồ sơ sau instance mới từ cùng `state_dir`.

## Hai bảng benchmark CP4

Nguồn: `lab/results/benchmark.txt` (chạy lại lần 2 trùng số liệu trong `lab/results/benchmark-rerun.txt`).

### Standard benchmark

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                3010 |                     13566 |                      0 |             2      |                       0 |             0 |
| Advanced |                3761 |                     24508 |                      1 |             4.7857 |                     420 |             0 |

### Long-context stress benchmark

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2634 |                     21923 |                      0 |             2      |                       0 |             0 |
| Advanced |                2834 |                      8423 |                      1 |             4.6667 |                     278 |             7 |

**Công thức quality (0–5):** `1.0` nếu có câu trả lời + `3.0 * recall_points` + tối đa `1.0` nếu câu ngắn (`≤40` token ước lượng; `≤80` → `+0.5`). Giới hạn: đây là heuristic offline, không đo ngữ nghĩa LLM thật.

**Recall:** chuẩn hóa NFC + `casefold()`; đủ mọi `expected_contains` = 1, một phần = 0.5, không có/`expected` rỗng = 0.

**Token:** *Agent tokens only* = tổng `estimate_tokens(user)+estimate_tokens(assistant)` mọi lượt (kể cả recall). *Prompt tokens processed* = tổng context thực sự dùng mỗi lượt (Baseline: lịch sử thread; Advanced: profile + summary + recent, message hiện tại chỉ một lần vì đã nằm trong recent). Suite dùng `TemporaryDirectory` + `dataclasses.replace(state_dir=...)` nên hai lần chạy lặp lại được.

## Phân tích và test CP5

- **Recall qua instance mới:** Advanced ghi `User.md` trước khi trả lời; tạo agent mới cùng `state_dir` vẫn đọc được fact. Baseline không có file → thread mới quên.
- **Hội thoại ngắn (Standard):** Advanced tốn *prompt* cao hơn Baseline (24508 vs 13566) vì mỗi lượt mang thêm hồ sơ bền vững, trong khi tin nhắn chưa đủ dài để compact (`Compactions = 0`). Đây là trade-off cố ý: trả giá token để đổi lấy recall = 1.
- **Thread dài (Stress):** compact kích hoạt 7 lần; prompt Advanced giảm còn 8423 so với Baseline 21923 (~61.6% tiết kiệm ngữ cảnh), vẫn giữ recall = 1.
- **Memory growth:** Baseline luôn 0; Advanced ~420 / ~278 bytes theo kích thước `User.md`.
- **Rủi ro:** summary/heuristic extraction có thể giữ sai fact nếu không tách nhiễu/correction; so khớp chuỗi không phát hiện câu trả lời liệt kê cả giá trị cũ lẫn mới — đã xử lý bằng upsert field và chỉ trả fact hiện tại, kết hợp fallback sang `summary` của phiên khi thông tin chưa nằm trong `User.md`.

Sáu test cá nhân trong `lab/tests/student/test_agents.py` (4 hàm theo khung đề + 2 test mở rộng ngoài dataset): CRUD `User.md`, compact giữ recent + tách thread + giữ fact sớm, cross-session recall Baseline vs Advanced, so prompt load thread dài, chống va chạm `user_id`/path traversal, và trích xuất nghề/sở thích/correction ngoài dataset mẫu. Log: `lab/results/pytest-core.txt`, `pytest-student.txt`.

Lỗi đã gặp và sửa: (1) pattern `ở …` khớp nhầm `không còn ở Đà Nẵng` → ưu tiên nhánh correction; (2) summary đệ quy phình to → tóm tắt theo fact/prefix + hard cap; (3) câu hỏi không dấu `?` ghi đè đồ uống/nghề → `_is_question_like` + tổng quát hóa pattern nghề/sở thích để không phụ thuộc từ vựng cứng của dataset; (4) tránh hai `user_id` có dấu/khoảng trắng trùng file bằng hậu tố SHA-256. Sau sửa: autograder 27/27, student 6/6, full suite 53/53.

## Bonus và tự đánh giá

Không thực hiện bonus (B1–B3).

Tự chấm bắt buộc:

| Mã | Điểm tối đa | Tự chấm | Ghi chú |
|---|---:|---:|---|
| C1 | 5 | 5 | estimator ổn định |
| C2 | 10 | 10 | CRUD + path containment |
| C3 | 15 | 15 | compact + giảm prompt stress |
| C4 | 10 | 10 | Baseline nhớ/quên đúng thread |
| C5 | 15 | 15 | persistent recall sau restart |
| C6 | 10 | 10 | correction / nhiễu / tách user |
| C7 | 10 | 10 | 6 chỉ số + công thức quality |
| C8 | 10 | 10 | fresh recall thread, state sạch, lặp lại |
| C9 | 5 | 5 | 4 test có assertion thật |
| C10 | 10 | 10 | báo cáo đủ mục, đúng tên `2A202603479_PhamTrungKien.md` |
| **Tổng** | **100** | **100** | Còn cập nhật link repo cá nhân sau khi push |
| Bonus | 10 | 0 | Không làm |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** Cursor Agent và Antigravity hỗ trợ đọc đề, triển khai CP1–CP5, rà soát tổng quát hóa ngoài dataset, chạy test và hoàn thiện báo cáo; đã tự chạy autograder/student/benchmark để kiểm chứng.
- **Nguồn:** `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/student_guide.md`, `docs/RUBRIC.md`, dataset trong `lab/raw-data/`.
- **Khó khăn chính:** tách fact ổn định khỏi câu hỏi/nhiễu/correction trong tiếng Việt không dấu hỏi; cân bằng summary đủ giữ fact nhưng không làm prompt Advanced kém Baseline ở hội thoại ngắn. Quyết định giữ field có cấu trúc + merge style/interests để correction và recall cùng đúng.
