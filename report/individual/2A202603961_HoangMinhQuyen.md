# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Hoàng Minh Quyền
- MSSV: 2A202603961
- Link repo và commit code đã chạy: https://github.com/EddyTryToCode/K5-L3B-Track3-Day18-HoangMinhQuyen-2A202603961-MemorySystems4Agent — log trong `lab/results/` được tạo từ working tree trên nền commit `fab9df1` trước khi commit bài làm; commit nộp bài: [điền hash sau khi commit và chạy lại log]
- Môi trường: WSL2 Ubuntu (Linux 6.18), conda env `day18` với Python 3.11.18, pytest 8.4.2, tabulate 0.9.0, python-dotenv 1.0.1. Live bonus: conda env riêng `day18-live` (Python 3.11.18, langchain 1.5.2, cài từ `lab/config/requirements-live.txt`), Ollama local với model `qwen2.5`.
- Lệnh:

```bash
conda create -n day18 python=3.11 -y && conda activate day18
python -m pip install -r lab/config/requirements.txt
set -o pipefail
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark-run2.txt   # đối chiếu tính lặp lại
python lab/tools/test_lab.py -q 2>&1 | tee lab/results/pytest-all.txt
python lab/src/benchmark.py --bonus 2>&1 | tee lab/results/bonus-offline.txt
```

## Thiết kế CP1–CP3

**Ba lớp memory tách biệt** (`lab/src/memory_store.py`, `lab/src/agent_advanced.py`):

1. **Short-term / recent:** `CompactMemoryManager` giữ message của từng thread. Khóa thread nội bộ là `thread_key(user_id, thread_id)` nên hai user dùng trùng `thread_id` không thấy lịch sử của nhau.
2. **Persistent `User.md`:** `UserProfileStore` ánh xạ mỗi user tới `state/profiles/<user>/User.md`, mỗi fact một dòng `- field: value` (ví dụ `- location: Đà Nẵng`). Advanced đọc lại file **từ đĩa** ở mọi lượt (`_offline_response` → `profile_store.facts`), không giữ dict fact trên RAM; vì vậy instance mới vẫn nhớ.
3. **Compact summary:** khi `token(summary) + token(messages) > compact_threshold_tokens` và còn message cũ ngoài `keep_messages` gần nhất, phần cũ được nén **một lần** vào summary dạng `Facts: k=v; …` + `Notes:` (tối đa 6 ghi chú ≤ 100 ký tự). Summary cũ được truyền vào lần nén sau (role `summary`) nên fact đầu thread không mất; fact mới cùng field ghi đè fact cũ.

**Estimator:** `estimate_tokens(text) = ceil(len(text.strip())/4)`, rỗng = 0; dùng chung cho cả hai agent và benchmark (`messages_tokens` cộng từng message một lần).

**Trích fact và correction/nhiễu** (`extract_profile_candidates`): tách câu (`split_sentences`) → bỏ câu hỏi và lời nhờ nhắc lại (`is_recall_request`) → tách mệnh đề tại dấu câu và liên từ (nhưng/chứ/dù/để/nếu/thì) → mệnh đề phủ định/cũ ("không còn", "lúc đầu", "trước đó", "đừng", mở đầu bằng "nếu") và mệnh đề nhiễu ("họp", "công tác", "đùa", "ví dụ"…) không được ghi nơi ở/nghề; mẫu "từ X sang Y" lấy Y. Nghề với động từ "là" chỉ nhận khi chủ ngữ ngay trước là ngôi thứ nhất hoặc "nghề". Mỗi fact có confidence (0.9 khẳng định, 0.95 đính chính, 0.4 phỏng đoán); chỉ fact ≥ `config.confidence_threshold` (0.7) được ghi. Correction ghi đè đúng dòng cũ bằng `edit_text`, nên `User.md` không còn giá trị hết hiệu lực; câu trả lời (`answer_from_facts`) chỉ nêu giá trị hiện hành của field được hỏi và **không chép lại câu hỏi**, nên không lọt địa danh cũ trong câu hỏi vào response.

**Bảo vệ đường dẫn:** `path_for` từ chối ID rỗng hoặc chứa `/ \ : NUL ..` bằng `ValueError`; ID an toàn `[a-z0-9_-]` dùng nguyên, ID khác dùng `slug.sha256[:10]` (không trùng giữa `a.b`/`a_b`, `A`/`a`); cuối cùng kiểm `is_relative_to(root)`.

**Baseline** (`lab/src/agent_baseline.py`): chỉ có lịch sử của chính (user, thread) trên RAM; trả lời bằng cùng hàm `answer_from_facts` nhưng facts gấp từ message của thread hiện tại (`fold_facts`), không tạo `User.md`. Hai agent vì vậy chỉ khác **phạm vi nhớ**, so sánh công bằng.

## Hai bảng benchmark CP4

Nguồn: `lab/results/benchmark.txt` (lần 2: `lab/results/benchmark-run2.txt`, `diff` không khác byte nào).

## Standard — 10 conversations / 101 turns / 14 recall questions
| Agent    | Agent tokens only   | Prompt tokens processed   | Cross-session recall   | Response quality   | Memory growth (bytes)   | Compactions   |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline | 2475                | 10323                     | 0.00                   | 1.00               | 0                       | 0             |
| Advanced | 2513                | 19915                     | 1.00                   | 5.00               | 442                     | 0             |

## Long-Context Stress — 1 conversations / 16 turns / 3 recall questions
| Agent    | Agent tokens only   | Prompt tokens processed   | Cross-session recall   | Response quality   | Memory growth (bytes)   | Compactions   |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline | 2661                | 22178                     | 0.00                   | 1.00               | 0                       | 0             |
| Advanced | 2682                | 8544                      | 1.00                   | 5.00               | 254                     | 12            |

- **Recall:** chuẩn hóa NFC + `casefold()`; đủ mọi chuỗi kỳ vọng = 1, một phần = 0.5, không có hoặc expected rỗng = 0; lấy trung bình trên số câu recall (14 và 3).
- **Quality 0–5** = `3·coverage + 1·concise + 1·grounded`: coverage = tỉ lệ chuỗi kỳ vọng xuất hiện; concise = 1 nếu câu trả lời có 1–80 token ước lượng; grounded = 1 nếu không rỗng và không chứa "chưa có thông tin". Đây là heuristic chuỗi, không phải đánh giá ngữ nghĩa của LLM thật; nó thưởng cho câu trả lời có đúng chuỗi, ngắn và không né.
- **Agent tokens only:** cộng `estimate(user) + estimate(assistant)` của mọi lượt, gồm 14/3 lượt recall.
- **Prompt tokens processed:** mỗi lượt cộng context thực sự dùng: Baseline = toàn bộ lịch sử thread (message hiện tại đúng một lần); Advanced = `User.md` + summary + recent (message hiện tại nằm trong recent, không cộng lần hai). Offline không có system prompt.
- **Memory growth:** tổng kích thước file của các user trong suite sau trừ trước; Baseline = 0. **Compactions:** tổng ở mọi training và recall thread.
- **State sạch:** mỗi suite × agent dùng agent mới và `tempfile.TemporaryDirectory` qua `dataclasses.replace(config, state_dir=…)`; thư mục tự xóa, không đụng `state/` thật (có test `test_benchmark_does_not_touch_repo_state`). Recall hỏi ngay sau mỗi conversation, mỗi câu một thread mới; `expected_contains` chỉ đi vào hàm chấm.

## Phân tích và test CP5

- **Recall qua phiên:** Baseline đạt 0.00 vì mọi câu recall ở thread mới; nó vẫn nhớ trong thread cũ (autograder `test_baseline_same_thread_and_fresh_thread`). Advanced đạt 1.00 ở cả hai suite vì fact nằm trên đĩa; test `test_cross_session_recall` tạo **instance mới** rồi hỏi ở thread mới.
- **Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard: 19915 vs 10323, +93%):** mỗi conversation chỉ ~10 lượt ngắn, chưa bao giờ chạm ngưỡng 600 token nên không compact (0 compactions); trong khi mỗi lượt Advanced cộng thêm cả `User.md` (~100 token khi hồ sơ đầy). Agent tokens gần như bằng nhau (2513 vs 2475) vì câu trả lời đều ngắn. Persistent memory là chi phí cố định mỗi lượt, đổi lấy recall.
- **Compact ở thread dài (Stress: 8544 vs 22178, giảm ~61%):** 16 lượt dài (~200 token/lượt) làm prompt của Baseline tăng gần bậc hai theo số lượt; Advanced compact 12 lần, mỗi lượt chỉ mang `User.md` + summary bị chặn kích thước + 4 message gần nhất. Test `test_compact_reduces_prompt_load_on_long_thread` kiểm cả tổng prompt lẫn prompt của **lượt cuối** và việc summary vẫn giữ tên dạy ở đầu thread.
- **Memory growth:** 442 byte (Standard) và 254 byte (Stress): hồ sơ có cấu trúc nên tăng theo số **field**, không theo số lượt; nhưng field gộp (`interests`, `response_style`) vẫn phình (đã chặn 10 item, item nhắc lại được chuyển về cuối).
- **Rủi ro/giới hạn:** (1) quy tắc tiếng Việt dựa trên từ khóa; cách nói lạ có thể bị bỏ sót (mất fact) hoặc hiểu sai (fact sai bị ghi bền vững, nguy hiểm hơn quên); (2) summary chỉ giữ 6 ghi chú cắt 100 ký tự nên chi tiết tin tức trong Stress (số liệu NASA/WMO) bị mất, và note có thể chứa câu đã bị đính chính; (3) recall so khớp chuỗi: câu trả lời liệt kê cả giá trị cũ lẫn mới vẫn được điểm, nên các test correction kiểm thêm giá trị **không được** xuất hiện; (4) token là ước lượng 4 ký tự/token, không phải hóa đơn API.

**Test cá nhân** (`lab/tests/student/`, log `lab/results/pytest-student.txt`: 81 passed; core `lab/results/pytest-core.txt`: 27 passed; toàn bộ `pytest-all.txt`: 128 passed):

- `test_agents.py` (4 test bắt buộc): `test_user_markdown_read_write_edit` (đọc/ghi/sửa một lần/không tìm thấy/kích thước/instance mới, và agent ghi fact ngoài dataset xuống đĩa); `test_compact_trigger` (recent đúng nguyên văn, summary ngắn hơn phần bị thay và còn tên); `test_cross_session_recall` (correction Cần Thơ → Hải Phòng, instance mới, Baseline quên ở thread mới); `test_compact_reduces_prompt_load_on_long_thread`.
- `test_memory_edge_cases.py`: tên/thành phố/nghề **ngoài dataset**, các kiểu đính chính, nhiễu (công tác, đùa, câu điều kiện), câu nhờ nhắc lại không có "?", hai user trùng thread_id, ID user lạ, message lớn hơn ngưỡng, benchmark lặp lại và không đụng `state/`.
- **Kiểm tra test có bắt lỗi** (chạy trên bản sao tạm): (1) Baseline dùng chung session → `test_cross_session_recall` fail; (2) Advanced không đọc `User.md` → `test_cross_session_recall` + 3 test B1 fail; (3) compact bỏ summary cũ → `test_compact_trigger`, `test_compact_reduces_prompt_load_on_long_thread`, `test_summary_keeps_newest_fact_after_correction` fail; (4) hỏi recall trong training thread → ban đầu chỉ autograder bắt, nên tôi thêm `test_benchmark_recall_questions_use_fresh_threads` và xác nhận nó fail trên bản đột biến.

**Lỗi đã tìm và sửa:**

1. Quét trích fact trên toàn bộ dataset cho thấy câu conv-10 "Mình nghĩ đây **là** phần sinh viên học được…" bị trích thành nghề `phần sinh viên`, ghi đè `MLOps engineer` ngay trước câu recall cuối. Sửa tổng quát: với "là", chủ ngữ ngay trước phải là ngôi thứ nhất hoặc "nghề" (`_self_subject`). Bản sửa đầu chặn nhầm "Nghề nghiệp thì vẫn là MLOps engineer" (do tách mệnh đề tại "thì"); sửa tiếp bằng cách xét cả phần câu trước trigger. Bằng chứng: `test_profession_requires_first_person_subject`, `test_profession_subject_variants` đỏ → xanh.
2. Lần chạy benchmark đầu, Advanced chỉ đạt recall 0.67 ở Stress: câu "Sang thread mới rồi, nhắc lại giúp mình tên…" không được coi là câu hỏi vì "nhắc lại" không đứng đầu câu, agent chỉ trả "Đã ghi nhận.". Sửa: nhận động từ nhắc lại ở đầu bất kỳ mệnh đề nào; test `test_recall_verb_after_leading_clause_is_a_question` đỏ → xanh, Stress recall lên 1.00.
3. **Review độc lập** (một agent reviewer chưa đọc code trước đó) thử các câu ngoài dataset và tìm 4 nhóm lỗi: câu hỏi không có "?" ("Mình ở Huế hay Hà Nội nhỉ") bị ghi thành fact; fact của người khác ("Bạn mình là kỹ sư AI ở Seoul", "Vợ mình sống ở Đà Nẵng") bị gán cho user; nghề bị mất/cắt ("AI engineer" bị coi là từ hỏi "ai", "kỹ sư phần mềm" thành "kỹ sư", "công việc của mình là kế toán" không nhận); quá khứ/quê/chuyến đi ngắn ("Trước đây…", "Quê mình ở…", "đang ở Singapore để phỏng vấn") ghi đè nơi ở/nghề hiện tại. Sửa tổng quát: tiểu từ nghi vấn cuối câu và động từ hỏi lại; xác định chủ ngữ sở hữu (`_subject_owner`); bổ ngữ cho nghề tiếng Việt và mẫu "nghề/công việc … là X"; thêm dấu hiệu quá khứ/quê/hội thảo/phỏng vấn và mẫu "chuyển vào", "về lại". 31 ca test mới đỏ → xanh, toàn bộ 128 test xanh, profile cuối của hai dataset không đổi. Đánh đổi: câu hỏi gián tiếp "kiểm tra xem … có … không" giờ cũng bị coi là câu hỏi (không chứa fact nên không ảnh hưởng hồ sơ).

## Bonus và tự đánh giá

**B1 — Confidence threshold** (`extract_profile_candidates`, `AdvancedAgent._remember`, `lab/tests/student/test_bonus.py`, `lab/results/bonus-offline.txt`):

## Bonus B1 — confidence threshold (dữ liệu giả lập ngoài dataset)
| Kịch bản   |   Ngưỡng | Trả lời ở thread mới                            | Fact bị chặn           | Đúng thực tế?   |
|------------|----------|-------------------------------------------------|------------------------|-----------------|
| hedged     |      0   | Theo những gì mình nhớ: nơi ở hiện tại: Hà Nội. | -                      | SAI             |
| hedged     |      0.7 | Theo những gì mình nhớ: nơi ở hiện tại: Đà Lạt. | location=Hà Nội (0.40) | đúng            |
| confirmed  |      0   | Theo những gì mình nhớ: nơi ở hiện tại: Hà Nội. | -                      | đúng            |
| confirmed  |      0.7 | Theo những gì mình nhớ: nơi ở hiện tại: Hà Nội. | -                      | đúng            |

Ngưỡng 0.7 chặn câu phỏng đoán ("hình như… sẽ chuyển") nên hồ sơ giữ nơi ở đúng; tắt ngưỡng (0.0) thì tin đồn ghi đè fact thật. Câu đã chắc chắn vẫn được cập nhật ở cả hai ngưỡng. Fact bị chặn được trả về trong `skipped_low_confidence`. Rủi ro: confidence dựa trên từ khóa, câu khẳng định có "sẽ" (kế hoạch đã chốt) cũng bị chặn → mất cập nhật thật.

**B2 — Memory decay** (`AdvancedAgent._apply_decay`, mặc định tắt): đồng hồ logic = số user message của user (xác định, không dùng giờ thật); `score = hits · 0.5^((clock − last_seen)/half_life)`; field (trừ `name`) có score < 0.5 bị chuyển khỏi `User.md` sang mục `archived` của `memory_meta.json`, nhắc lại thì được khôi phục. Test: nhắc 1 lần lâu → quên; nhắc 3 lần → còn; tắt decay → giữ hết.

## Bonus B2 — memory decay trên Standard (đồng hồ logic = số user message của user)
| Agent                         | Agent tokens only   | Prompt tokens processed   | Cross-session recall   | Response quality   | Memory growth (bytes)   | Compactions   |
|-------------------------------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Advanced (decay off)          | 2513                | 19915                     | 1.00                   | 5.00               | 442                     | 0             |
| Advanced (decay half-life=30) | 2525                | 19023                     | 0.86                   | 4.31               | 707                     | 0             |
| Advanced (decay half-life=10) | 2481                | 15449                     | 0.79                   | 3.87               | 500                     | 0             |

Decay làm giảm prompt (15449 so với 19915 ở half-life 10) nhưng recall giảm (0.79) vì quên các fact **vẫn đúng** nhưng ít được nhắc (món ăn, thú cưng, đồ uống). Memory growth tăng vì tính cả file metadata `memory_meta.json` (đo trung thực). Kết luận: decay chỉ nên áp cho fact dễ thay đổi, giữ mặc định tắt cho core.

**B3 — Live mode** (`_maybe_build_langchain_agent` → `build_chat_model(config.model)`; `_reply_live` ở hai agent; `python lab/src/benchmark.py --live`): chạy local bằng Ollama `qwen2.5`, không có API key nên log không có secret; dữ liệu chỉ là dataset giả lập và không rời máy. Advanced gửi `User.md` + summary trong system prompt + recent messages; Baseline gửi lịch sử thread. Lỗi gọi model được đếm (`live_errors`) và rơi về câu trả lời offline. Test wiring dùng model giả, không cần mạng (`test_live_*` trong `test_bonus.py`). Kết quả: `lab/results/benchmark-live.txt`.

Kết quả live thật (Ollama `qwen2.5` 7B chạy local trên RTX 3050 Ti 4GB, `--live --only=stress`, 0 lỗi gọi model):

| Agent | Agent tokens only | Prompt tokens processed | Recall | Quality | Memory (bytes) | Compactions | Provider input tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 3612 | 29545 | 0.00 | 2.00 | 0 | 0 | 32948 |
| Advanced | 4322 | 12384 | 1.00 | 4.33 | 254 | 26 | 14364 |

So với offline (Stress): recall giữ nguyên (Advanced 1.00, Baseline 0.00) vì recall đến từ `User.md` chứ không phụ thuộc model. Câu trả lời LLM dài hơn template nên agent tokens tăng (2682 → 4322) và số lần compact tăng (12 → 26). Advanced vẫn giảm 58% prompt theo estimator (12384 so với 29545) và 56% theo số token provider báo (14364 so với 32948). Quality của Advanced giảm nhẹ (5.00 → 4.33) vì có câu trả lời vượt 80 token. Quality của Baseline tăng (1.00 → 2.00) vì LLM trả lời tự nhiên dù không nhớ.

Giới hạn: chỉ chạy live suite Stress. Live Standard cần khoảng 230 lượt gọi × 5–7 s, tức khoảng 25 phút trên GPU 4GB; lần chạy đầu bị ngắt giữa chừng nên không có bảng. Chi phí: 0 đồng (model local). Rủi ro: model nhỏ đôi khi trả lời dài và nhắc thừa thông tin; khi lỗi, agent rơi về câu trả lời offline và tăng `live_errors`.

**Tự chấm** (TA quyết định điểm cuối):

| Mã | Tối đa | Tự chấm | Bằng chứng |
|---|---:|---:|---|
| C1 | 5 | 5 | estimator, cp1 4/4 |
| C2 | 10 | 10 | CRUD/path/isolation, cp1 + test cá nhân |
| C3 | 15 | 15 | compact giữ recent, summary kế thừa, Stress −61% prompt |
| C4 | 10 | 10 | cp2 2/2, Baseline recall 0 ở thread mới |
| C5 | 15 | 15 | cp3, instance mới, recall 1.00 |
| C6 | 10 | 10 | correction/nhiễu/tách user, test ngoài dataset |
| C7 | 10 | 10 | 6 cột, công thức quality/recall |
| C8 | 10 | 10 | spy test, 2 lần chạy giống nhau |
| C9 | 5 | 5 | 4 test bắt buộc + 77 ca bổ sung, bắt được 4 đột biến |
| C10 | 10 | 10 | báo cáo + `lab/results/` |
| **Tổng** | **100** | **100** | |
| B1 | +3 | +3 | bảng trước/sau ngưỡng |
| B2 | +3 | +3 | test thời gian/tần suất + bảng on/off |
| B3 | +4 | +4 | live Ollama, so offline/live |
| **Bonus** | **+10** | **+10** | |

Còn thiếu / giới hạn: heuristic tiếng Việt chưa bao phủ mọi cách nói; live chỉ thử một model local, chưa thử provider trả phí.

## AI, tài liệu tham khảo và khó khăn

- **AI:** dùng Claude Code (Claude Opus 5.5) để đọc đề, lập kế hoạch theo rubric, test và bản nháp báo cáo theo chỉ đạo của tôi. Tôi kiểm chứng bằng cách tự chạy lại toàn bộ lệnh ở trên, đọc `User.md` sinh ra, đối chiếu từng câu trả lời recall với hồ sơ, và xem kết quả 4 phép đột biến.
- **Tài liệu:** `docs/contracts.md`, `docs/student_guide.md`, `docs/RUBRIC.md`, `docs/CHECKPOINTS.md` của repo đề; helper `vi_text.py`, `model_provider.py`; tài liệu LangChain/Ollama cho phần live.
- **Khó khăn và quyết định:** (1) phân biệt nơi ở thật với nơi đi họp/câu đùa/câu điều kiện → xử lý theo mệnh đề thay vì theo cả câu, để "Mình sống ở Huế, tuần này đi công tác Hà Nội" vẫn giữ Huế; (2) không để câu hỏi chứa địa danh cũ làm hỏng hồ sơ → bỏ câu hỏi khỏi extraction và không chép câu hỏi vào response; (3) đánh đổi token: Advanced đắt hơn ở hội thoại ngắn nhưng rẻ hơn nhiều ở thread dài; (4) summary bị chặn kích thước đổi lấy mất chi tiết cũ.
