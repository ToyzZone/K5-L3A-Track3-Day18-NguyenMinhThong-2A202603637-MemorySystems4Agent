# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyen Minh Thong
- MSSV: 2A202603637
- Link repo: <https://github.com/ToyzZone/K5-L3A-Track3-Day18-NguyenMinhThong-2A202603637-MemorySystems4Agent>
- Commit code đã chạy: `5983b66dc33f4bd1d984651ab7faa0c4ed8d1efc` (code, test và log; báo cáo này nằm ở commit ngay sau)
- Môi trường: macOS (Darwin 27.2, Apple Silicon), Python 3.12.2, venv chỉ cài `lab/config/requirements.txt` (pytest 8.4.2, python-dotenv 1.0.1, tabulate 0.9.0).

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt
set -o pipefail
python lab/tools/check_frozen.py                                   # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
```

Kết quả: autograder 27/27 pass, test cá nhân 19/19 pass, toàn bộ `python lab/tools/test_lab.py -q` 66/66 pass. Benchmark chạy lần hai cho output giống từng byte với `lab/results/benchmark.txt`.

## Thiết kế CP1–CP3

Có ba lớp nhớ. Mỗi lớp nằm ở một chỗ riêng và có một nhiệm vụ riêng:

| Lớp | Lưu ở đâu | Phạm vi | Vào prompt thế nào |
|---|---|---|---|
| Short-term (recent) | `CompactMemoryManager.state[key]["messages"]`, RAM | một thread | nguyên văn `keep_messages` message gần nhất |
| Compact summary | `state[key]["summary"]`, RAM | một thread | dòng `Facts:` và tối đa 6 gist |
| Persistent profile | `state/profiles/<slug>-<hash>/User.md`, đĩa | một user, qua mọi thread/instance | các fact còn đủ tin cậy |

- **Estimator** ([memory_store.py:36](../../lab/src/memory_store.py#L36)): `ceil(len(text.strip()) / 4)`, chuỗi rỗng trả 0. Cả hai agent, compact manager và benchmark đều dùng chung hàm này.
- **`UserProfileStore`** ([memory_store.py:52](../../lab/src/memory_store.py#L52)).
  - `path_for` ghép slug dễ đọc với 12 ký tự sha256 của user ID gốc. Nhờ vậy `../../outside`, `..\outside`, `C:/outside` không thể thoát khỏi `root_dir`, và hai ID khác nhau không bao giờ trùng thư mục, kể cả `An` với `an` trên ổ đĩa không phân biệt hoa thường.
  - `write_text` ghi bytes UTF-8 (không đổi xuống dòng trên Windows), ghi qua file tạm rồi `os.replace` để không để lại file ghi dở.
  - `edit_text` chỉ thay lần xuất hiện đầu tiên; trả `False` nếu không tìm thấy chuỗi hoặc chuỗi tìm rỗng.
- **Định dạng `User.md`**: Markdown thường. Mỗi fact là một dòng `- location: Huế <!-- conf=0.90 seen=87 -->`, thêm một dòng `<!-- turn: N -->` làm đồng hồ decay. Dòng nào không phải fact (ghi chú tay) được giữ nguyên khi ghi lại ([memory_store.py:93-110](../../lab/src/memory_store.py#L93-L110)).
- **Trích fact** ([`extract_profile_facts`, memory_store.py:308](../../lab/src/memory_store.py#L308)): trả về `{field: (giá trị, confidence)}`, giá trị giữ nguyên văn như người dùng viết ("3 bullet", "DũngCT Stress", "MLOps engineer"). `extract_profile_updates` là lớp bọc giữ đúng contract `dict[str, str]`.
  1. Tách câu bằng `split_sentences`. Câu hỏi và câu yêu cầu nhắc lại ("Nhắc lại giúp mình…", "Tóm tắt ngắn về mình…", "…là gì.") bị bỏ hẳn.
  2. Câu giả định ("Nếu…") chỉ được giữ chỉ dẫn về style, không bao giờ cập nhật nơi ở hay nghề.
  3. Nơi ở và nghề được xét theo từng vế câu (tách bởi `, ; :`, "nhưng", "dù"). Một địa danh chỉ được nhận nếu trước nó có động từ cư trú ("ở", "sống", "chuyển"). Nó bị loại nếu đoạn nằm giữa địa danh trước và địa danh này có dấu phủ định hoặc chỉ quá khứ ("không còn", "chứ không", "từng", "lúc đầu", "trước đó", "quê", "từ X"). Nó cũng bị loại nếu ngay sau là "chỉ là…" hoặc vế câu có tín hiệu nhiễu ("đi họp", "bay ra", "công tác"). Nhờ xét từ phải sang trái như vậy, câu "giờ ở Huế chứ không còn ở Đà Nẵng" chỉ giữ Huế, bất kể thứ tự.
  4. Một vế nhiễu không có fact của riêng nó sẽ hủy các fact vế trước vừa nêu. Vế đùa ("…, nhưng đó chỉ là câu đùa") hủy mọi fact, vế công tác ("…, chỉ là đi công tác") hủy nơi ở.
  5. Nghề chỉ được nhận khi cụm từ có chứa một từ chỉ vai trò (engineer, developer, kỹ sư, giáo viên…). "là X" đứng trần chỉ được tính khi chủ ngữ là người dùng ("mình là…").
  6. Tên chỉ nhận theo mẫu "mình tên là / tên mình là", nên câu "nuôi một bé corgi tên Bơ" không ghi đè tên người dùng.
- **Correction**: field đơn giá trị lấy giá trị mới nhất. `interests` và `response_style` gộp kiểu hợp tập: mục được nhắc lại chuyển xuống cuối, giữ tối đa 8 và 6 mục; nếu người dùng chuyển từ "ngắn gọn" sang "chi tiết" thì nhóm cũ bị bỏ ([`merge_fact`, memory_store.py:136](../../lab/src/memory_store.py#L136)). Gộp như vậy để không mất "ngắn gọn" khi người dùng thêm "bullet ngắn" ở phiên sau.
- **Compact** ([memory_store.py:421-487](../../lab/src/memory_store.py#L421-L487)). Khi `summary + messages` vượt ngưỡng và còn nhiều hơn `keep_messages` message, phần cũ được nén vào summary và counter của thread đó tăng 1. Summary gồm một dòng `Facts:` (không bao giờ bị đẩy ra) cộng tối đa 6 gist (câu đầu của mỗi message, cắt ở 80 ký tự, đã bỏ trùng). Summary cũ được đưa vào như một message có role `summary`, nên nén nhiều lần vẫn giữ fact từ đầu thread. `keep_messages=0` được xử lý riêng, vì `list[-0:]` trả về cả list.
- **Advanced** ([`_run_turn`, agent_advanced.py:76](../../lab/src/agent_advanced.py#L76)) đi đúng thứ tự: trích fact → ghi `User.md` → thêm message user → đo prompt (hồ sơ + summary + recent, trong đó message hiện tại chỉ đếm một lần) → sinh câu trả lời → thêm message assistant → cộng counter.
  - Key memory trong thread là `repr((user_id, thread_id))`, để hai user dùng trùng tên thread cũng không thấy message của nhau. Counter vẫn tính theo `thread_id` như interface yêu cầu.
  - Câu trả lời offline ([`answer_from_profile`, memory_store.py:401](../../lab/src/memory_store.py#L401)) chỉ trả các field được hỏi, không lặp lại câu hỏi. Vì hồ sơ chỉ chứa giá trị hiện tại, câu trả lời không thể nêu cả nơi cũ lẫn nơi mới.
- **Baseline** ([agent_baseline.py:57-78](../../lab/src/agent_baseline.py#L57-L78)): mỗi lượt gửi lại toàn bộ thread. Nó trả lời bằng cách chạy cùng bộ trích fact nhưng chỉ trên message của thread hiện tại, nên nhớ trong thread và quên ở thread mới, không tạo `User.md`, compaction luôn bằng 0.

## Hai bảng benchmark CP4

Log gốc: [lab/results/benchmark.txt](../../lab/results/benchmark.txt) (offline, `compact_threshold_tokens=600`, `keep_messages=4`).

**Standard** (10 conversation, 101 lượt, 14 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2321 | 9947 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2423 | 19568 | 1.000 | 5.00 | 648 | 0 |

**Long-Context Stress** (1 conversation, 16 lượt, 3 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2569 | 20959 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2601 | 8481 | 1.000 | 5.00 | 426 | 8 |

**Cách đo:**
- **Recall**: chuẩn hóa NFC + `casefold()` cả câu trả lời lẫn chuỗi kỳ vọng. Có đủ tất cả chuỗi = 1, có một phần = 0.5, không có chuỗi nào hoặc expected rỗng = 0. Lấy trung bình trên 14 câu (Standard) và 3 câu (Stress).
- **Quality (0–5)** = `3 × tỉ lệ chuỗi kỳ vọng có mặt + 1 nếu câu trả lời ≤ 60 token + 1 nếu không né ("chưa có thông tin", "không biết", "không nhớ")`. Đây là heuristic so khớp chuỗi, không phải đánh giá ngữ nghĩa của một model thật. Nó không phát hiện được câu trả lời vừa đúng vừa kèm fact cũ đã hết hiệu lực.
- **Phạm vi đếm**: agent tokens = user + assistant của mọi lượt, kể cả lượt recall. Prompt = context mà từng lượt thực sự mang theo (Baseline: toàn bộ thread; Advanced: hồ sơ còn hiệu lực + summary + recent). Compactions và memory growth cộng trên mọi thread training và recall; growth tính theo từng user, sau trừ trước.
- **Giao thức** ([`run_agent_benchmark`, benchmark.py:84](../../lab/src/benchmark.py#L84)): mỗi agent chạy trong một `tempfile.TemporaryDirectory` riêng, tạo bằng `dataclasses.replace(config, state_dir=...)`. Hai agent nhận cùng danh sách conversation theo cùng thứ tự. Ngay sau mỗi conversation, mỗi câu recall được hỏi trong một thread mới tên `NN-<id>-recall-<k>`. Agent chỉ nhận chuỗi câu hỏi; `expected_contains` chỉ đi vào hàm chấm. Đầu ra không lặp qua `set`, nên không phụ thuộc hash randomization.
- **Hai lần chạy**: output giống từng byte (`cmp` không báo khác biệt).

## Phân tích và test CP5

**Recall qua instance mới.** Hồ sơ nằm trên đĩa. `test_advanced_recalls_after_instance_restart` và `test_cross_session_recall` tạo một `AdvancedAgent` mới trên cùng `state_dir` rồi hỏi trong thread chưa có message nào, nên câu trả lời chỉ có thể đến từ `User.md`. Baseline đạt 0 recall ở cả hai bộ vì mọi câu recall đều ở thread mới. Đây đúng là phạm vi của nó, không phải lỗi.

**Vì sao Advanced tốn hơn ở hội thoại ngắn.** Ở bộ Standard, mỗi conversation chỉ khoảng 10 lượt ngắn, chưa lần nào vượt ngưỡng 600 token (0 compaction). Vì vậy Advanced gửi lại đúng lượng lịch sử như Baseline, cộng thêm hồ sơ ở mọi lượt: (19568 − 9947) / 115 lượt ≈ 84 token mỗi lượt, gần như toàn bộ là `User.md`. Đổi lại, recall tăng từ 0 lên 1. `test_compact_reduces_prompt_load_on_long_thread` cũng khẳng định chiều ngược lại trên thread 2 lượt: Advanced > Baseline.

**Compact ở thread dài.** Prompt mỗi lượt của thread training ở bộ Stress (Baseline/Advanced):

| Lượt | 1 | 2 | 3 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 187 | 342 | 495 | 655 | 976 | 1271 | 1511 | 1811 | 2088 | 2367 |
| Advanced | 223 | 378 | 531 | 427 | 483 | 503 | 482 | 526 | 497 | 513 |

Baseline tăng tuyến tính, nên tổng prompt tăng theo bình phương số lượt. Advanced bắt đầu compact từ lượt 4, sau đó dao động quanh 430–660 token. Tổng prompt giảm 59,5% (8481 so với 20959) mà recall vẫn bằng 1. Summary cuối vẫn còn dòng `Facts: location=Đà Nẵng | profession=MLOps engineer | name=DũngCT Stress | …`, dù câu tên được nói từ lượt 1 và đã qua 8 lần nén.

**Memory growth.** 648 B cho 8 field ở Standard và 426 B cho 5 field ở Stress, trong đó khoảng 30 B mỗi fact là metadata `conf/seen`. File không phình theo số lượt nói, vì field đơn được ghi đè và field danh sách có giới hạn. Tuy vậy mỗi lượt vẫn ghi lại cả file (để tăng `turn`), tức là có chi phí I/O ở mỗi lượt.

**Rủi ro và giới hạn:**
- **Fact sai bị lưu bền**: extractor dựa trên regex. Một cách nói lạ có thể ghi sai fact, và fact sai đó sẽ bị mang sang mọi phiên sau (khác với Baseline, vốn quên đi). Đây là lý do chỉ ghi các fact có confidence ≥ 0.7, và câu hỏi, câu đùa, câu giả định bị loại cứng thay vì chỉ hạ điểm.
- **Summary mất thông tin**: gist chỉ giữ câu đầu của mỗi message và 6 gist gần nhất. Chi tiết trong thân message (ví dụ số liệu WMO, X-59) bị mất sau khi nén; chỉ các fact có cấu trúc chắc chắn còn lại.
- **So khớp chuỗi**: recall/quality là chấm bằng chuỗi con. "AI" sau `casefold` khớp cả "hai", "sai", vì vậy mọi câu mẫu của agent đều tránh những từ này. Ngược lại, một câu trả lời liệt kê cả nơi cũ lẫn nơi mới vẫn được điểm recall; test correction phải kiểm tra thêm giá trị cũ *không* xuất hiện.
- **Từ vựng cố định**: danh sách từ chỉ vai trò và gợi ý style là cố định. Nghề không có trong danh sách (ví dụ "thợ mộc") sẽ không được nhận. Địa danh ngoài `KNOWN_LOCATIONS` chỉ được nhận khi đi sau "đang ở / sống ở / hiện ở / chuyển về".

**Test cá nhân** ([test_agents.py](../../lab/tests/student/test_agents.py)), log tại [lab/results/pytest-student.txt](../../lab/results/pytest-student.txt):
1. `test_user_markdown_read_write_edit`: CRUD thô (file chưa có, edit đúng một lần, edit không thấy chuỗi, đọc lại bằng instance mới, kích thước theo byte); tách user kể cả ID chỉ khác hoa thường; chặn path traversal. Kiểm tra qua agent: `User.md` được tạo ở fact đầu tiên rồi sửa tại chỗ khi có correction.
2. `test_compact_trigger`: thread ngắn không compact; thread dài compact ≥ 2 lần, 2 message cuối giữ nguyên văn và đúng thứ tự, tên từ message đầu còn trong summary, summary < 1/2 lượng token đã thay; thread khác không bị ảnh hưởng; trường hợp `keep_messages=0`.
3. `test_cross_session_recall`: dữ liệu ngoài dataset (Bảo Trâm, Cần Thơ → Đà Lạt, data analyst, nhiễu "Vinh chỉ là nơi đi công tác"). Baseline nhớ trong thread và quên ở thread mới; Advanced tạo lại instance vẫn nhớ đúng giá trị mới, không nhắc Cần Thơ hay Vinh, không lẫn sang user khác.
4. `test_compact_reduces_prompt_load_on_long_thread`: 31 lượt dài, Advanced < 1/2 Baseline, vẫn nhớ tên sau khi compact; trên thread ngắn thì Advanced tốn hơn.
5. Thêm `test_extraction_outside_dataset` (12 câu ngoài dataset): đổi nghề, "từ X sang Y", "ở X chứ không còn ở Y", quê khác nơi ở, thành phố ngoài danh sách, đi công tác, câu đùa, tên thú cưng, câu hỏi, câu giả định.

**Kiểm tra test có bắt lỗi thật** (mutation test, chạy trên bản sao repo trong thư mục tạm): Baseline dùng chung session → bắt được; không đọc `User.md` → bắt được; compact bỏ summary cũ → bắt được; vế đùa không hủy fact → bắt được; bỏ ngưỡng confidence, tắt decay, live không đưa hồ sơ vào prompt → đều bắt được. Biến thể "bỏ kiểm tra phủ định nơi ở" ban đầu **lọt**: mọi ca test đều đặt nơi mới ở cuối câu, nên lấy giá trị cuối vẫn đúng. Đã thêm ca "Giờ mình sống ở Cần Thơ chứ không còn ở Vũng Tàu nữa" và biến thể này giờ bị bắt.

**Lỗi tìm được khi soi extraction trên từng câu của dataset:**
- **Nghề bị ghi đè**: "là" đứng trần là trigger nghề, nên câu "Mình nghĩ đây là phần sinh viên học được nhiều nhất từ lab." (conv-10) ghi đè nghề thành "phần sinh viên học" ngay trước câu recall tổng hợp.
  - Sửa: "là X" chỉ được tính khi chủ ngữ là người dùng.
  - Kiểm lại: câu này nằm trong `test_extraction_outside_dataset`, và hồ sơ cuối bộ Standard có `profession: MLOps engineer`.
- **"giải thích"/"yêu thích" bị đọc thành "thích X"**: làm rác mục sở thích ("kỹ thuật", "benchmark", "là mì Quảng").
  - Sửa: thêm lookbehind `(?<!giải )(?<!yêu )`.
- **"chuyển sang MLOps engineer" bị đọc thành nơi ở "MLOps"**.
  - Sửa: bỏ "sang" khỏi các mẫu nhận địa danh lạ.
- **Câu "Sang thread mới rồi, nhắc lại giúp mình…" không bị coi là câu hỏi**.
  - Sửa: thêm mẫu "nhắc lại giúp".
- **Nói lại cùng giá trị bằng cách nói yếu hơn ("Mình vẫn uống cà phê sữa đá") hạ confidence từ 0.90 xuống 0.80**, làm fact decay sớm hơn.
  - Sửa: nói lại cùng giá trị thì lấy `max` của confidence.

## Bonus và tự đánh giá

**B1 — Confidence threshold (+3).**
- **Cách hoạt động**:
  - Mỗi fact có confidence riêng, gồm bốn mức:
    - 0.9 cho câu khẳng định trực tiếp.
    - 0.8 cho thói quen ("vẫn uống X").
    - 0.75 cho đồ uống suy ra từ danh sách "thích A, B và C".
    - 0.4 cho câu rào đón ("hình như", "có lẽ", "sẽ", "dự định").
  - `AdvancedAgent._update_profile` chỉ ghi fact khi confidence ≥ `config.confidence_threshold`.
- **So sánh trước/sau** (`test_b1_confidence_threshold_gates_hedged_facts`): cùng đầu vào "Mình đang sống ở Cần Thơ." rồi "Hình như tháng sau mình sẽ chuyển ra Hà Nội.". Ngưỡng 0.7 giữ Cần Thơ, ngưỡng 0.3 ghi đè thành Hà Nội.
- **Quét ngưỡng trên Standard (Advanced)**:

| Ngưỡng | Recall | Ghi chú |
|---:|---:|---|
| 0.30 | 1.000 | giống 0.70, vì dataset không có câu rào đón nào |
| 0.70 | 1.000 | mặc định |
| 0.85 | 0.821 | cả 4 câu sai đến từ decay: khoảng an toàn 0.9 → 0.85 chỉ còn khoảng 41 lượt; tắt decay thì 0 câu sai |
| 0.95 | 0.000 | không fact nào được ghi; growth chỉ còn 29 B (header + `turn`) |

- **Rủi ro**: ngưỡng cao làm mất fact đúng nhưng được nói bằng câu yếu; ngưỡng thấp cho phép kế hoạch tương lai ghi đè hiện tại.

**B2 — Memory decay có kiểm soát (+3).**
- **Cách hoạt động**:
  - Đồng hồ là số lượt nói của user, lưu trong `User.md`, không dùng giờ hệ thống. Nhờ vậy cùng đầu vào luôn cho cùng kết quả.
  - `effective = conf × 0.5^(tuổi / DECAY_HALF_LIFE_TURNS)`. Fact có `effective < threshold` bị ẩn khỏi prompt và câu trả lời, nhưng vẫn nằm trên đĩa.
  - Nói lại một fact làm mới nó. `name` không bao giờ decay, vì tên chỉ được nói một lần ở conv-01 mà lại được hỏi ở conv-10.
- **Test xác định** (`test_b2_decay_hides_unrepeated_facts_but_never_the_name`, half-life = 4 lượt): ở lượt 2 vẫn nhớ "mèo" (0.76), qua lượt 7 thì ẩn (0.32) nhưng tên còn; nói lại thì hiện lại; với half-life mặc định 500 thì không ẩn.
- **Quét half-life trên Standard (Advanced)**:

| Half-life (lượt) | Recall | Quality | Prompt tokens |
|---:|---:|---:|---:|
| 500 (mặc định) | 1.000 | 5.00 | 19568 |
| 100 | 0.893 | 4.43 | 18313 |
| 50 | 0.857 | 4.20 | 16629 |
| 20 | 0.500 | 2.65 | 13944 |

- **Đánh đổi**: decay giảm prompt (hồ sơ ngắn lại) nhưng làm quên fact *vẫn còn đúng* mà người dùng chỉ không nhắc lại. Ví dụ món ăn và thú cưng chỉ được nói ở conv-04 nhưng được hỏi lại khoảng 78 lượt sau ở conv-10.
- **Lý do chọn 500**: để benchmark khoảng 115 lượt không bị ảnh hưởng. Nên chỉnh theo từng field nếu có dữ liệu thật về tần suất thay đổi.

**B3 — Live mode (+4).**
- **Cách hoạt động**:
  - Pipeline bộ nhớ (extract → `User.md` → compact) giữ nguyên. Chỉ bộ sinh câu trả lời đổi: `build_chat_model(config.model)` của `model_provider.py` thay cho `answer_from_profile`.
  - Advanced đưa `User.md` (sau decay) và summary vào system prompt, rồi đến các message recent. Baseline chỉ gửi lịch sử của thread.
  - Token đầu vào do provider báo về được cộng dồn qua `input_tokens_from_usage` vào `provider_input_tokens`.
  - Chỉ bật khi chạy `benchmark.py --live` và có `LLM_PROVIDER`. Autograder và test cá nhân luôn chạy offline, nên người chấm không cần API key. `test_b3_live_path_injects_memory_into_the_model_prompt` dùng model giả, không gọi mạng.
- **Môi trường live**:
  - Provider: Ollama chạy local, model `qwen2.5:3b`. Không dùng API key, nên log không có secret nào; đường dẫn venv trong log đã thay bằng `<venv-live>`.
  - Venv riêng: chỉ cài `requirements.txt` cộng `langchain-ollama==1.2.0` (kéo theo langchain-core 1.8.5). Không sửa `requirements.txt`, vì file này bị khóa.
  - Tái hiện:

```bash
python3 -m venv /tmp/venv-live
/tmp/venv-live/bin/pip install -r lab/config/requirements.txt langchain-ollama==1.2.0
ollama serve &                 # server phải chạy trước khi pull
ollama pull qwen2.5:3b
set -o pipefail
LLM_PROVIDER=ollama LLM_MODEL=qwen2.5:3b /tmp/venv-live/bin/python lab/src/benchmark.py --live 2>&1 | tee lab/results/live-benchmark.txt
```

- **So sánh offline và live** (số liệu lấy từ `lab/results/benchmark.txt` và `lab/results/live-benchmark.txt`; prompt tokens là ước lượng `ceil(len/4)`, cột provider là số Ollama báo về):

| Suite | Agent | Recall offline → live | Quality offline → live | Prompt tokens offline → live | Provider input tokens | Compactions offline → live |
|---|---|---:|---:|---:|---:|---:|
| Standard | Baseline | 0.000 → 0.214 | 1.00 → 2.49 | 9947 → 22593 | 33066 | 0 → 0 |
| Standard | Advanced | 1.000 → 0.964 | 5.00 → 4.89 | 19568 → 32366 | 49990 | 0 → 3 |
| Stress | Baseline | 0.000 → 0.000 | 1.00 → 2.00 | 20959 → 30733 | 35191 | 0 → 0 |
| Stress | Advanced | 1.000 → 1.000 | 5.00 → 5.00 | 8481 → 9338 | 12033 | 8 → 19 |

- **Nhận xét**:
  - Kết luận của bài vẫn đứng khi chạy với LLM thật. Ở Stress, Advanced tốn ít hơn Baseline 65,8% token đầu vào theo số provider báo (12033 so với 35191) mà vẫn recall 1.000. Ở Standard, Advanced tốn nhiều hơn 51,2% (49990 so với 33066), vì hồ sơ được gửi kèm ở mọi lượt trong khi các thread còn ngắn.
  - Câu trả lời live dài hơn (agent tokens Standard của Advanced tăng từ 2423 lên 6038). Thread vì thế vượt ngưỡng 600 sớm hơn: compaction tăng từ 8 lên 19 ở Stress, và từ 0 lên 3 ở Standard.
  - Số token provider báo cao hơn ước lượng khoảng 1,15–1,55 lần. Tỉ lệ cao nhất ở nơi prompt ngắn nhất (Standard, nhiều thread recall chỉ có một câu hỏi), nên phần chênh chủ yếu là chi phí cố định mỗi lượt gọi: system prompt và token của chat template, vốn không nằm trong ước lượng `ceil(len/4)`.
  - Chạy 268 lượt gọi model mất 13 phút 35 giây, khoảng 3 giây mỗi lượt trên máy local. Tổng cộng 130 280 token đầu vào. Với provider tính phí theo token, chi phí tỉ lệ thuận với cột provider, nên lợi ích của compaction ở thread dài là tiền thật.
- **Các câu sai và rủi ro** (thấy khi chạy lại riêng 14 câu hỏi recall bằng một script tạm, không nằm trong repo; train offline vì `User.md` không phụ thuộc bộ sinh):
  - **Advanced mất điểm vì bộ sinh, không phải vì bộ nhớ.** `User.md` có đủ "ngắn gọn", "Python" và "AI", nhưng model 3B chỉ chọn vài mục trong danh sách. Ví dụ ở conv-09 nó trả lời hai mối quan tâm là "evaluation, chạy bộ" thay vì Python và AI. Trong lần chạy benchmark chỉ có 1 câu bị nửa điểm; trong lần chạy lại có 3 câu. Live không cho kết quả lặp lại được như offline.
  - **Recall 0.214 của Baseline là dương tính giả.** Không câu nào được điểm nhờ nhớ thật. Có hai nguồn:
    - Model nhại lại chữ có sẵn trong câu hỏi ("DũngCT", "Huế") hoặc trong system prompt của chính nó ("ngắn gọn"), đồng thời bịa thông tin ("ở Hà Nội", "đồ uống yêu thích là nước lọc").
    - Bộ chấm so chuỗi con: "AI" sau khi casefold khớp bên trong "h**ai**", "t**ại**", "l**ại**". Ví dụ câu Baseline từ chối ở conv-09 vẫn được 0.25 coverage. Đây là giới hạn của scorer. Mình không sửa scorer vì sửa sẽ làm các log đã nộp không còn khớp code.
    - Cùng hai nguồn này làm quality của Baseline tăng từ 1.00 lên 2.49.
  - **Baseline chạm giới hạn ngữ cảnh.** Ollama chạy với cửa sổ 4096 token. Hai lượt cuối của Baseline ở Stress có prompt 4048 và 4079 token. Prompt vẫn vừa, nên số token provider không bị cắt và mức chênh 65,8% vẫn đúng. Nhưng khi sinh câu trả lời, ngữ cảnh tràn và server bỏ 2045 token cũ nhất (log Ollama: `context shift`, `truncated = 1`). Chỉ cần thread dài thêm vài lượt là Baseline sẽ âm thầm mất các message đầu, gồm cả tên người dùng. Advanced không gặp vấn đề này: compact giữ phần hội thoại quanh ngưỡng 600 token, và cả 3 lượt gọi có prompt trên 3500 token trong log đều là của Baseline.
  - **Nhầm vai.** Model 3B có lúc nói như thể mình là người dùng ("Mình thích trả lời có cấu trúc…", "Tên tôi là trợ lý"). Model lớn hơn hoặc system prompt chặt hơn sẽ giảm lỗi này.
  - **Quyền riêng tư.** Live mode gửi `User.md` lên provider ở mọi lượt. Với Ollama local, dữ liệu không rời khỏi máy. Với provider cloud, đây là dữ liệu cá nhân đi ra ngoài, nên cần cân nhắc trước khi bật.

**Tự đánh giá** (người chấm quyết định; dưới đây là ước lượng đối chiếu rubric):

| Mã | Điểm tối đa | Tự chấm | Bằng chứng |
|---|---:|---:|---|
| C1 | 5 | 5 | estimator dùng chung, test `cp1` |
| C2 | 10 | 10 | CRUD, tách user, chặn path, `test_user_markdown_read_write_edit` |
| C3 | 15 | 15 | compact giữ recent, kế thừa summary, giảm 59,5% prompt ở Stress |
| C4 | 10 | 10 | Baseline nhớ trong thread, quên ở thread mới, counter theo lượt |
| C5 | 15 | 15 | recall sau khi tạo lại instance, prompt gồm hồ sơ + summary + recent |
| C6 | 10 | 10 | correction, câu đùa, đi công tác, câu hỏi, câu giả định; có ca ngoài dataset |
| C7 | 10 | 10 | 6 cột, công thức quality, cùng estimator |
| C8 | 10 | 10 | thread recall mới riêng, state tạm, hai lần chạy giống nhau |
| C9 | 5 | 5 | 4 test có assertion, đã kiểm bằng mutation |
| C10 | 10 | 10 | báo cáo này, 3 log bắt buộc và log live |
| **Tổng** | **100** | **100** | |
| B1/B2/B3 | 10 | 10 | B1 +3, B2 +3, B3 +4; xem trên |

Phần còn yếu: extractor dựa trên quy tắc nên có thể nhận sai câu diễn đạt lạ; quality chỉ là heuristic chuỗi; summary chỉ giữ câu đầu của mỗi message.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code (model Claude Opus 5.5, Anthropic), dùng theo yêu cầu "tự làm từ đầu đến cuối".
  - Phần do AI làm: viết toàn bộ code trong 4 module `lab/src/`, các test trong `lab/tests/student/`, chạy test, benchmark và live mode, rồi soạn bản nháp báo cáo này.
  - Phần mình tự làm: chạy lại các lệnh trên để kiểm chứng; đọc và có thể giải thích từng quyết định thiết kế (extractor theo vế câu, merge field danh sách, decay theo lượt) trước khi nộp.
- **Cách kiểm chứng**:
  - Chạy autograder và check FROZEN.
  - In kết quả extraction cho từng câu của hai dataset và soi bằng tay. Đây là nơi tìm ra 5 lỗi nêu ở trên.
  - Mutation test cho test cá nhân.
  - Chạy benchmark hai lần và so từng byte.
  - Quét ngưỡng và half-life có đối chứng (tắt decay).
- **Tài liệu**: chỉ dùng tài liệu trong repo (`docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, helper `vi_text.py`, `model_provider.py`). Không dùng code từ nguồn ngoài.
- **Khó khăn chính**: correction trong tiếng Việt không có cấu trúc cố định. Có câu đặt giá trị mới trước ("ở Huế chứ không còn ở Đà Nẵng"), có câu đặt sau ("không còn ở Đà Nẵng, giờ ở Huế"), và nhiễu nằm ở vế sau ("…, nhưng đó chỉ là câu đùa"). Lấy "giá trị cuối cùng" thì làm xanh được dataset nhưng sai ở các câu đặt giá trị mới trước. Vì vậy phải xét phủ định trong khoảng giữa hai địa danh, và cho vế nhiễu được hủy các fact của vế trước.
