# Kiểm tra bài "3D fracture captioning from curvature disks" bằng baseline rẻ và phép thử teacher

Ngày 26–27/12/2026. Nguồn: repo NoodleGodz/Curvebased_Captioning (commit f9ca4d1), dataset Breaking Bad (everyday, bản nén). **Lúc viết các mục dưới chưa đọc được toàn văn bài báo; xem mục Cập nhật** (ScienceDirect chặn, không có preprint); mọi thứ dựa trên abstract, repo và hai file công khai `captions.csv`, `Reviewer_Scores.csv`.

## Cập nhật 27/12/2026 sau khi đọc toàn văn

Toàn văn (7 trang) đã đọc. Trang HTML đã viết lại theo đó; các mục dưới đây của report giữ nguyên làm nhật ký, đọc kèm ghi chú này.

**Xác nhận**
- 1.257 mảnh có điểm người chấm = tập test của bài: 10.912 lượt, 20.923 điểm, 3,73 ± 1,00, 60,85% điểm 4–5 khớp từng số.
- Bài viết chia theo vật gốc; file công khai: 279/279 vật của tập test có mảnh ngoài tập test; trong 11.309 mảnh ngoài test chỉ 87 thuộc vật không có trong test. Chỉ dùng đường dẫn file.
- Không baseline rẻ, không phép đo nào đối chiếu với mặt vỡ của dataset. Bài tự nhận nhãn do cùng họ model viết.

**Số trong bài chống lại bài**
- R@1 0,006–0,008 cho cả nhãn lẫn caption (đoán mò 0,0008).
- Ref-Text 0,851 / 0,854 / 0,857 cho đĩa độ cong / điểm rời / 6 ảnh; điểm hơn duy nhất là Unique (0,971 / 0,168 / 0,565), có diversity loss ép.
- Điểm người: 39,15% là 2–3 (vị trí sai hoặc đúng một phần); không có điểm 0–1; chỉ chấm model chính.

**Phải rút lại mức kết luận (mục B, kết luận 1, và phần 'nhãn rỗng' ở D)**
- Giả định: `out/.../fractured_N/piece_k.obj` trong captions.csv = mảnh cùng tên của Breaking Bad. Chưa kiểm được, mesh của tác giả không công khai.
- Bài viết corpus = vỡ làm hai mảnh, mặt vỡ 10–20% bề mặt. Theo giả định: 34% mảnh từ lần vỡ làm hai; 30% giữ dưới 1/5 vỏ vật; file chỉ có piece_0 (12.113) và piece_1 (453).
- Cách dùng chữ của nhãn không đổi giữa mảnh vụn (<10% vỏ) và mảnh gần nguyên (≥90%): BOUNDARY 36% / 37%, confidence high 64% / 64%.
- Khả năng cao tác giả tự ghép 'thân lớn + một mảnh rời', giữ tên file. Khi đó chiều cao vỡ thật tính ở đây là của mảnh khác.
- Nhóm vỡ làm hai (4.177 mảnh, 5.085 câu có từ trên/dưới): độ tách 0,51; chỉ có nghĩa nếu thư mục của họ ứng với thư mục dataset.
- '754/1.236 mảnh trùng số đo với mảnh train' cũng dựa vào giả định này.
- Không bị ảnh hưởng: A (baseline theo chỉ số của repo), C (network trên vật chưa thấy), phép hỏi thẳng teacher ở D (ảnh và đáp án tự dựng), tương quan chỉ số với điểm người, phép kiểm chia tập.

**Khác**
- 'Chỉ 360/25.132 dòng có người xem': bài viết mọi caption có một người soát với ảnh render, 23,72% bị sửa. File công khai chỉ đánh dấu 360 dòng (toàn Plate, không dòng nào trong test, 54 bị sửa). Không rõ file là bản trước hay sau khi soát.
- Code mới: `fracture_baseline_lib/paper_full_text_claims_checked_against_public_files.py`; danh sách từ trên/dưới chuyển vào `upper_lower_separation_measure.py` (kết quả chấm không đổi).

**Giải pháp sẵn có (tìm nhanh 27/12, chỉ đọc tóm tắt, chưa chạy)**
- Chưa thấy công cụ nào nhận mảnh vỡ, trả câu tả chỗ vỡ.
- Từng phần đã có: tách mặt vỡ (Jigsaw 2023 trên Breaking Bad; GARF 2025, pretrain 1,9M mảnh, thử trên scan thật), gọi tên bộ phận theo text (Find3D 2025), dữ liệu vật vỡ thật (Fantastic Breaks 2023, Fractura).
- Bài không so với chuỗi ghép 'tách mặt vỡ → tên bộ phận → câu khuôn'; ở đây cũng chưa chạy.
- Trang HTML có thêm bảng này và 7 câu hỏi phản biện (bênh hết mức → chỗ chưa đứng → cần trả lời): `fracture_baseline_lib/html_summary_reviewer_questions_and_existing_solutions.py`.

**Câu hỏi mở thêm**: mesh của tác giả tạo thế nào từ dataset gốc; vì sao tập test công khai không chia theo vật; form chấm có nút 0–1 không; captions.csv đã là bản được soát chưa.

## Cập nhật 28/12/2026: chuỗi ghép rẻ (detector → mạng nhỏ chọn câu) và chi phí

**Chuỗi**: 1.024 điểm → mạng điểm 243k tham số (điểm nào trên mặt vỡ, tâm vỡ, loại vật) → 29 số → MLP 271k tham số → câu gần nhất trong câu mẫu của tập train. Không ảnh, không LLM. Chooser học trên output detector cross-fit (3 detector, mỗi cái không thấy phần nó dự đoán). Không tune gì trên test.

**Điểm theo thước của repo bài báo** (1.236 mảnh thử; model bài: CIDEr-R 0,454 / Ref-Text 0,851 / 97,1% câu không lặp)

| Cách chia | Đầu vào chooser | CIDEr-R | Ref-Text | Câu không lặp | Số câu khác nhau |
|---|---|---|---|---|---|
| Như file công khai (vật đã gặp) | chỉ loại vật | 0,507 | 0,885 | 1,5% | 57 |
| Như file công khai | + mặt vỡ detector tìm | 0,482 | 0,882 | 11,8% | 267 |
| Như file công khai | + mặt vỡ thật | 0,459 | 0,886 | 11,2% | 252 |
| Vật chưa gặp (3 nhóm) | chỉ loại vật | 0,330 | 0,837 | 6,6% | 151 |
| Vật chưa gặp | + mặt vỡ detector tìm | 0,334 | 0,834 | 15,5% | 338 |
| Vật chưa gặp | + mặt vỡ thật | 0,346 | 0,842 | 14,2% | 323 |

- Cách chia của file công khai (mọi vật trong bộ thử đều có mảnh trong tập dạy; bài viết là chia theo vật gốc, file công khai không khớp → không biết model bài thực sự được thử kiểu nào): chuỗi hơn model bài về Ref-Text (+0,028..+0,035, khoảng 95% không chứa 0), CIDEr-R ngang hoặc hơn nhẹ. Thua xa về "không lặp" (chuỗi chọn câu, không viết câu).
- Vật chưa gặp: thấp hơn số của bài, nhưng bài không có số nào trên vật chưa gặp → không so được. Detector: AP điểm 0,806, đúng loại vật 58,7% (vật đã gặp: 0,939 / 91,4%).
- Cho thêm mặt vỡ (kể cả mặt vỡ thật) không tăng điểm so với chỉ biết loại vật → thước đo của bài không thưởng cho việc biết chỗ vỡ.
- Từ trên/dưới trong câu chuỗi chọn so với độ cao vỡ thật: 0,49–0,56, khoảng 95% đều chứa 0,5, kể cả khi đầu vào là mặt vỡ thật. Tức ghép vào câu mẫu thì thừa hưởng luôn vấn đề của câu mẫu (vẫn dưới giả định khớp tên file, Phần 2). Muốn câu nói đúng chỗ vỡ thì lấy thẳng output detector (0,70 ở mục C).

**Chi phí** (giá niêm yết Modal 28/12/2026: T4 $0,000150/s, L40S $0,000553/s)

| | Model của bài | Chuỗi ghép |
|---|---|---|
| Tham số | 7 tỉ (đóng băng) + LoRA 95,2M + CTE 4,4M | 3 × 243k + 271k |
| Dạy | 5,14–5,21 s/bước 2 mảnh, L40S, đỉnh 30,2 GB → 47.740 bước ≈ 68,8 giờ GPU ≈ $137 (cận dưới) | 305 s trên T4 (3 detector 244 s + chooser 15 s + nhúng 22k câu mẫu 46 s) ≈ $0,05 |
| Chạy 1 mảnh | 3,08 s trên L40S, từng mảnh một (CTE 0,41 + LLM 2,68; 2 câu; 17,9 GB) | theo lô: 0,7 ms trên T4, 16 ms trên 1 luồng CPU; từng mảnh một trên CPU laptop (Ryzen 7 5800H): 26 ms (bản soát đo 57 ms) |
| Chạy 1.257 mảnh thử | 65 phút ≈ $2,1 | < 1 s GPU; 20 s CPU |

- Bên bài: bài không nêu thời gian và không công bố trọng số → đo bằng chính `scripts/train_mae.py` (import nguyên, config `mae_v3.yml`), input hình dạng ngẫu nhiên đúng kích thước, target JSON thật từ captions.csv; 24 bước mỗi giai đoạn sau 8 bước làm nóng. Sinh câu: lời gọi như `infer_mae.py`, ép độ dài = độ dài target trung bình (71 token).
- Chưa tính cho bài (nên là cận dưới): dựng đĩa độ cong từ mesh (CPU), đọc cache, validation mỗi 200 bước, checkpoint. Bài dùng RTX PRO 4500 Blackwell 32 GB, không phải L40S → giờ thực có thể lệch. Đỉnh 30,2 GB khớp với việc bài nói N=2048 tràn bộ nhớ.
- Cả hai bên đều cần bộ câu mẫu: theo cột `elapsed_s` của captions.csv, model viết mẫu chạy 19,6 giờ GPU cho 25.132 câu (máy tác giả), chưa kể dựng ảnh và người soát. Detector thì không cần câu mẫu.
- File: `run-fracture-detector-then-sentence-chooser-chain-on-modal.py`, `time-paper-model-training-and-inference-steps-on-modal.py`, `results/detector-then-sentence-chooser-chain*.json`, `results/paper-model-cost-timed-with-paper-code.json`.

- Bản soát độc lập (`code-reviewer-261228-0010-cheap-chain-and-paper-model-cost-timing.md`): không lọt dữ liệu thử, không lỗi chỉ số, 68,8 giờ tính lại khớp; validation bị bỏ ước 4–6 giờ nữa. Lưu ý của bản soát: một câu cố định cho mỗi loại vật vẫn có CIDEr-R 0,70, cao hơn cả chuỗi lẫn model bài → điểm cao = văn điển hình, không phải tả đúng chỗ vỡ. Thời gian từng mảnh một trên GPU của chuỗi chưa đo.

- Trang HTML: mục 1.7 (`fracture_baseline_lib/html_summary_cheap_chain_scores_and_cost.py`), đã đẩy lên artifact 28/12/2026.

**Giới hạn**: detector là mạng nhỏ tự train, chưa phải GARF/Jigsaw; chưa có bước gọi tên bộ phận; một seed; thời gian mỗi bên đo một lần; người chưa chấm câu của chuỗi.

## Cập nhật 28/12/2026 (2): pipeline độc lập, ghép câu theo ô

**Ý** (user): không chọn nguyên câu mẫu; ghép câu từ ô, từ vựng lọc từ câu mẫu tập dạy, nội dung ô do detector quyết định.

**Ô**: vật (loại detector đoán, gọi bằng từ câu mẫu dùng) · bộ phận · cỡ mặt vỡ (3 mức, theo tỉ lệ điểm trên mặt vỡ) · độ phẳng mặt vỡ (3 mức, theo độ tản pháp tuyến). 8 khung câu viết tay; khung + từ đồng nghĩa bốc ngẫu nhiên. Ngưỡng 3 mức = tercile trên tập dạy. Mọi danh sách cố định trước lần chạy đầu, không tune.
- `slots_geometry`: bộ phận theo độ cao vỡ detector đoán (trên/giữa/dưới của loại vật) → từ bộ phận mà câu mẫu của loại đó dùng cho vùng ấy.
- `slots_labels`: bộ phận do classifier học từ từ bộ phận trong câu mẫu.
- `slots_true_geometry`: như geometry nhưng dùng mặt vỡ thật (detector hoàn hảo).

| Cách chia | Bộ | CIDEr-R | Ref-Text | Câu không lặp | Câu khác nhau | Nội dung khác nhau | Trên/dưới vs độ cao thật |
|---|---|---|---|---|---|---|---|
| | Model bài | 0,454 | 0,851 | 97,1% | 1.215 | – | 0,51 [0,47–0,55] (giả định tên file) |
| Vật đã gặp | geometry | 0,251 | 0,837 | 82,2% | 1.122 | 359 | 0,90 [0,87–0,93] |
| Vật đã gặp | labels | 0,270 | 0,840 | 63,3% | 986 | 181 | 0,59 [0,52–0,64] |
| Vật chưa gặp | geometry | 0,185 | 0,795 | 80,3% | 1.108 | 324 | 0,78 [0,74–0,82] |
| Vật chưa gặp | labels | 0,192 | 0,795 | 63,9% | 987 | 204 | 0,48 [0,43–0,54] |

- Đa dạng rẻ: ~80% câu không lặp chỉ bằng ghép ô + khung ngẫu nhiên. Nhưng nội dung khác nhau chỉ 324–359 bộ → phần lớn đa dạng là chữ, không phải nội dung. Đúng điểm yếu của thước "ít lặp".
- Điểm giống câu mẫu thấp hơn model bài (CIDEr-R 0,19–0,27 vs 0,454; Ref-Text thấp hơn 0,011–0,057): khung tự viết, không bắt chước giọng câu mẫu.
- Bám chỗ vỡ thật: geometry 0,78 trên vật chưa gặp, 0,90 trên vật đã gặp. Cùng detector, cùng ô, chỉ đổi nguồn từ bộ phận sang "học từ câu mẫu" → về 0,48–0,59. Tức nguồn sai lệch nằm ở câu mẫu (vẫn dưới giả định khớp tên file).
- `slots_true_geometry` = 1,00 là hiển nhiên (từ sinh ra từ chính độ cao dùng để chấm), không tính là kết quả.
- Lưu ý phép đo: geometry chỉ "khẳng định" ở 1/3 trên và 1/3 dưới (604–655 câu có từ trên/dưới) → dễ hơn 0,70 ở mục C (mọi mảnh đều bị ép chọn trên/dưới).
- Chi phí: 3 detector 200 s T4 + 5 s cho phần còn lại (vật đã gặp) ≈ $0,03; không cần nhúng câu mẫu.
- Refactor: cross-fit detector chuyển vào lib (`cross_fitted_detector_outputs`); lần chạy mới ra lại đúng độ chính xác loại vật 0,9142 / 0,587 của lần trước → không đổi hành vi.
- File: `fracture_baseline_lib/slot_filled_fracture_sentences.py`, `run-slot-filled-fracture-caption-pipeline-on-modal.py`, `results/slot-filled-caption-pipeline*.json`.
- Giới hạn: bộ phận chỉ theo độ cao (đĩa, đồ chơi: kém nghĩa; không có quai/vòi); khung câu tiếng Anh viết tay, chưa ai chấm độ tự nhiên; 1 seed; chưa có bản soát độc lập cho phần này.

## Cập nhật 28/12/2026 (3): đổi chỗ vỡ trong câu của model bài rồi chấm lại

- Đổi từ vị trí sang đầu bên kia (rim→base, bottom→top...; bảng `SWAP` trong `upper_lower_separation_measure.py`, cố định trước khi chấm), giữ nguyên chữ khác. 960/1.257 câu có đổi.
- Trên 960 câu đó: Ref-Text 0,8576 → 0,8549 (−0,003, 95% [−0,004; −0,001]); CIDEr-R 0,460 → 0,426 (−0,034 [−0,045; −0,024]). 45% câu sau đổi có Ref-Text ≥ trước; 39% với CIDEr-R.
- **Sửa sau bản soát** (`code-reviewer-261228-0050-slot-pipeline-and-location-word-swap-test.md`, tự tính lại khớp): câu "thước không phân biệt vành với đáy" là nói quá.
  - Cả 2 câu mẫu cùng nói như model (141 câu): đổi → CIDEr-R −0,18 [−0,22; −0,15], Ref-Text −0,016. Cả 2 nói ngược model (91 câu): +0,09, +0,006. Tức CIDEr-R có nhận ra chỗ vỡ khi câu mẫu nhất quán; Ref-Text gần như không.
  - Điểm tổng không đổi vì model và câu mẫu ít khớp nhau về trên/dưới: 57–58% (độc lập: ~54%, n=550). Hai câu mẫu của cùng mảnh: 62,5% (độc lập: 51%, n=515).
  - Kết luận đúng: điểm tổng của bài gần như y nguyên nếu model nói ngược chỗ vỡ ở mọi câu → không phải bằng chứng model tả đúng chỗ vỡ, kể cả lấy câu mẫu làm chuẩn. Câu mẫu đúng hay sai so với mặt vỡ thật: vẫn phụ thuộc giả định khớp tên file.
  - Ghép ô: 0,90/0,78 chỉ tính trên ~nửa số mảnh có từ trên/dưới. **Đã đo bản ép-chọn** (`slots_geometry_every_piece_claims`: bỏ dải giữa, cắt độ cao mạng đoán tại trung vị theo loại vật đoán được trên tập dạy, chỉ dùng từ mà phép đo đọc được; 1.236/1.236 câu có từ trên/dưới): 0,81 [0,78; 0,84] vật đã gặp, 0,72 [0,68; 0,75] vật chưa gặp; nhóm thiếu mảnh nhỏ (427): 0,84 / 0,72. CIDEr-R 0,252 / 0,190, Ref-Text 0,834 / 0,792, câu không lặp 77,9% / 71,4%, 266 / 249 nội dung. Chạy lại cho ra đúng 1.236 câu cũ của 3 bản kia ở cả hai kiểu chia. File kết quả giờ lưu thêm loại vật và độ cao mạng đoán cho từng mảnh thử. Bản soát (`code-reviewer-261228-0115-slot-pipeline-forced-upper-lower-claim.md`): số khớp, không lọt dữ liệu thử, giới hạn từ không phải mẹo; so với mạng mục 1.6 trên cùng phép đo: chênh 0,000 [−0,021; 0,022] (đã gặp), +0,023 [−0,010; 0,057] (chưa gặp); trên đúng 876 mảnh mà câu của model bài có từ trên/dưới (tự tính lại, nay là tập `where_paper_model_claims` trong file kết quả): model bài 0,51 [0,47; 0,55], ghép ô ép-chọn 0,82 [0,79; 0,85] / 0,74 [0,70; 0,78]; tính kiểu "nói đúng phía so với mức trung bình của loại vật": model bài 50,0% [46; 54], ghép ô 73,2% / 67,5%, luôn chọn phía đông hơn 52,4%. Biểu đồ so trực tiếp này đặt ở đầu trang (kèm 3 lưu ý: số của model bài chịu giả định khớp tên file; mạng nhỏ được dạy thẳng chỗ vỡ; chỉ đo trên/dưới, thước của bài thì model bài cao hơn). Đã sửa câu "ngang mạng ở mục 1.6" trên trang (mục 1.6 chỉ ghi 0,73 của phép đo khác). Câu hỏi 7 viết lại theo khung "giống câu mẫu + không lặp ≠ đúng cho từng mảnh". Bản "học từ câu mẫu": 0,58 (yếu) / 0,48 (đoán mò), không phải "hết bám".
  - Bản soát: không lọt dữ liệu thử; refactor cross-fit tương đương; trùng id `thuoc-do` trên trang đã sửa.
- File: `score-paper-model-captions-with-location-words-swapped-on-modal.py`, `results/paper-model-captions-with-location-words-swapped.json`. Trang: mục 1.8 (ghép ô), 1.9 (thước đo + mẫu câu), câu hỏi 7 viết lại; module `html_summary_slot_pipeline_and_metric_examples.py`.
- Lần chạy đầu bị Modal dừng do client mất kết nối; chạy lại xong.

## Kết luận ngắn

1. Caption (cả nhãn tham chiếu do teacher viết lẫn caption của model 7B trong bài) gần như không mang thông tin chỗ vỡ cao hay thấp: độ tách 0,47–0,55 (0,5 = không có gì).
2. Teacher (Qwen2.5-VL-7B) **đọc được** chỗ vỡ khi vật đứng thẳng trong ảnh (0,82–0,90), nhưng rất yếu khi ảnh dựng theo trục gốc của dataset bằng camera của họ (0,57, bằng đúng mức chỉ biết loại vật). Độ phân giải ảnh không phải nguyên nhân (560×280 và 1032×512 cho cùng kết quả).
3. Giả thuyết "teacher dính nút cổ chai giống bài khuôn nhạc" **không được ủng hộ**: nút cổ chai ở đây là hướng đặt vật trong ảnh, không phải encoder hay khâu LLM đọc token.
4. Network nhỏ (243k tham số) học nhãn mặt vỡ thật, chấm trên vật chưa từng thấy lúc train: 0,73. Teacher với ảnh dựng đứng xếp tốt hơn. Số của network trên tập thử gốc (vật đã thấy) bị bỏ khỏi report vì train và test lẫn nhau.
6. Tập thử công khai trùng với tập train: 754/1.236 mảnh thử có một mảnh train cùng vật với các số đo mặt vỡ giống hệt (rất có thể cùng một vết vỡ; chưa so ở mức mesh).
5. Hai chỉ số của bài (CIDEr-R, Ref-Text) không đi theo điểm người chấm của chính bài (Spearman +0,013 và −0,014, n=1.241), nên so baseline với model 7B bằng hai chỉ số này không kết luận được chất lượng.

## Dữ liệu và tập thử

- `captions.csv`: 25.132 dòng, 12.566 mảnh, 2 caption/mảnh, 11 loại vật. Dựng lại được 12.415 mảnh (151 mảnh thuộc 3 vật không có trong zip).
- Tập thử = 1.257 mảnh có trong `Reviewer_Scores.csv` (dùng được 1.241; 1.236 có nhãn mặt vỡ). **Tập này chia theo mảnh, không theo vật**: 279/288 vật có mảnh ở cả hai phía. Config của bài ghi "chia theo source mesh"; không xác nhận được tập này là tập test của bài.
- 754/1.236 mảnh thử (310/427 mảnh mất phần nhỏ) có mảnh train cùng vật trùng cả 8 số đo mặt vỡ.
- Nhãn thật: mặt vỡ = vách có mặt trùng thuộc mảnh khác. Chiều cao = z của tâm mặt vỡ trong hộp bao vật nguyên (0–1). Kiểm chứng: tương quan với tâm phần bề mặt bị mất 0,96–0,98 ở mảnh giữ ≥80% vỏ ngoài.
- "Mất một phần nhỏ" = mảnh giữ ≥80% vỏ ngoài của vật: 427 mảnh thử.

## A. Baseline caption so với model 7B (chỉ số của chính repo)

| Bộ caption | CIDEr-R | Ref-Text | Số câu khác nhau |
|---|---|---|---|
| Model 7B của bài | 0,454 | 0,851 | 1.220 |
| Một câu điển hình cho mỗi loại vật (biết loại thật) | 0,701 | 0,856 | 10 |
| Network nhỏ đoán loại, vật chưa thấy (bản soát code chạy, 3 nhóm) | 0,475 | 0,801 | — |
| Một câu ngẫu nhiên cùng loại (bản soát code chạy) | 0,37–0,39 | — | — |

- Lợi thế CIDEr-R của câu cố định đến từ việc chọn câu điển hình nhất, và từ việc biết loại vật. Trên vật chưa thấy, network nhỏ ngang model 7B về CIDEr-R (+0,02 [−0,02; +0,06]) và kém về Ref-Text (−0,05).
- Hai caption tham chiếu của cùng một mảnh chỉ đồng ý loại vỡ (BOUNDARY/INTERIOR) ở 713/1.241 mảnh.

## B. Từ ngữ vị trí trong caption so với mặt vỡ thật

Độ tách = xác suất mảnh được gọi "trên" vỡ cao hơn mảnh được gọi "dưới", sau khi trừ trung bình của loại vật.

| Bộ | 1.236 mảnh | 427 mảnh mất phần nhỏ |
|---|---|---|
| Tham chiếu 1 / 2 | 0,475 / 0,474 | 0,502 / 0,535 |
| Model 7B | 0,512 [0,47; 0,55] | 0,545 [0,48; 0,61] |
| Network học nhãn thật, vật chưa thấy | 0,695 [0,66; 0,73] | 0,684 [0,62; 0,74] |

Network được dạy đúng thứ đem chấm, model 7B thì không; phép so chỉ cho thấy thông tin có trong hình học và không có trong caption.

## C. Network vị trí (243k tham số, T4 ~2 phút/lần), vật chưa thấy

288 vật chia 3 nhóm; mỗi mảnh thử do network chưa thấy mảnh nào của vật đó đoán. 1.236 mảnh thử.

| | Network nhỏ |
|---|---|
| AP điểm nằm trên mặt vỡ | 0,822 |
| Tương quan chiều cao | 0,483 |
| Sai số chiều cao (đoán trung bình loại: 0,19) | 0,169 |
| Đúng loại vật | 0,578 |

Vết vỡ nhỏ vẫn khó: trên 427 mảnh mất phần nhỏ, AP 0,31.

## D. Hỏi thẳng teacher: "mặt vỡ cam ở nửa TRÊN hay nửa DƯỚI của vật?"

427 mảnh, ảnh dựng bằng **chính script render của repo** (6 ảnh ghép: 1 toàn cảnh + 5 góc chĩa vào vết vỡ). Điểm = độ nghiêng về UPPER của chữ đầu câu trả lời; cột "xếp đúng" = xác suất mảnh vỡ nửa trên nghiêng về UPPER hơn mảnh vỡ nửa dưới.

| Điều kiện ảnh | Token ảnh | Trả lời UPPER | Xếp đúng [95%] | Tương quan hạng với chiều cao |
|---|---|---|---|---|
| Trục gốc dataset, 560×280 (như script caption của họ) | 1.200 | 3/427 | 0,57 [0,50; 0,64] | +0,15 |
| Trục gốc dataset, 1032×512 | 3.996 | 8/427 | 0,56 [0,50; 0,63] | +0,14 |
| Dựng đứng, 560×280 | 1.200 | 66/427 | 0,82 [0,76; 0,87] | +0,69 |
| Dựng đứng, 1032×512 | 3.996 | 71/427 | 0,83 [0,78; 0,88] | +0,73 |
| Đối chứng: 1 ảnh nhìn ngang từ phía vỡ, đứng thẳng | 666 | 63/427 | 0,90 [0,86; 0,93] | +0,74 |
| Network nhỏ, vật chưa thấy | — | — | 0,73 [0,66; 0,79] | +0,42 |

- Mọi khoảng tin cậy lấy mẫu lại theo vật (195 vật trong 427 mảnh). Teacher dựng đứng 1032×512 hơn network chưa thấy vật (bản soát code: chênh +0,03 đến +0,18).
- Chỉ dùng trung bình chiều cao của loại vật cũng được 0,57. Trong từng loại vật: trục gốc 0,63 / 0,60, dựng đứng 0,87 / 0,88, đối chứng 0,92. Bỏ ToyFigure (chưa kiểm chiều "trên" của loại này): 0,58 / 0,57, 0,83 / 0,85, 0,90.
- So teacher với network không cùng điều kiện: teacher được tô sẵn mặt vỡ thật màu cam và thấy vật nguyên; network phải tự tìm mặt vỡ nhưng được dạy chiều cao thật và có sẵn chiều "trên" của dataset.
- 258/427 mảnh thật sự vỡ ở nửa trên. Câu trả lời hai lựa chọn lệch nặng về LOWER: đúng 40–55%, thấp hơn đoán bừa một phía (60%). Thông tin nằm ở thứ hạng, không ở ngưỡng.
- Với ảnh trục gốc, độ nghiêng của teacher đi theo trục y của dataset (chiều "trên" trong ảnh): +0,38 / +0,51, còn với chiều cao thật chỉ +0,14. Tức nó trả lời theo khung ảnh; vật nằm nghiêng thì "trên/dưới" sai so với vật.
- Vùng cam rất nhỏ: ở 560×280, trung vị 0 ô 28 px có ≥ nửa là cam, 45 ô chạm cam (cộng 6 ảnh). Vậy mà phóng to không giúp gì.

## Giới hạn

- Không biết mesh họ render có cùng trục với dataset hay đã xoay. Điều kiện "trục gốc" là giả định; nếu họ đã dựng đứng thì teacher có thông tin nhưng caption vẫn không chứa nó (mục B).
- Hỏi thẳng một câu khác với việc viết caption tự do; prompt viết nhãn trong repo yêu cầu tả vị trí theo bộ phận của vật (ví dụ 'at the base', 'on the rim'), không hỏi riêng cao/thấp; file còn hai bản prompt cũ bị comment, không rõ bản nào sinh ra nhãn công khai. Câu hỏi bảo "hình dung vật ở tư thế đứng bình thường" trong khi ở điều kiện trục gốc vật đang nằm nghiêng.
- Ảnh đối chứng chọn hướng camera dựa trên vị trí vỡ thật. Plate và Teapot gần hoặc dưới 0,5 ở vài điều kiện; Vase và ToyFigure chiếm phần lớn số gộp.
- Số ảnh khớp với cách họ làm nhãn: `captions.csv` ghi 6 ảnh cho mọi caption. Điểm nghiêng bị làm tròn bước 0,125 (model chạy bfloat16).
- Thước đo trên/dưới chỉ là một trục; không đo trước/sau, trái/phải, quai/vòi.
- Baseline không có điểm người chấm. Chưa thấy bảng số của bài.
- Chi phí Modal ước ~3 USD cho cả phiên, chưa đối chiếu hóa đơn.

## File

- Chạy: `run-fracture-caption-baseline-on-modal.py`, `run-fracture-location-network-on-modal.py` (`--folds 3` = vật chưa thấy), `run-teacher-vlm-fracture-location-test-on-modal.py` (`--step images`, `--step ask`).
- Chấm tại máy: `score-caption-location-claims-against-true-fracture-surface.py`, `score-teacher-vlm-answers-against-true-fracture-height.py`.
- Kết quả: `results/*.json`; ảnh mẫu `results/teacher-test-trial/`.
- File của repo bài báo dùng làm dẫn chứng (prompt viết nhãn, script render, config): `data/paper-repo-files-at-commit-f9ca4d1/`.
- Script đối chứng của bản soát code đầu: `plans/reports/code-reviewer-261226-2355-check-scripts/`.
- Trang tóm tắt: `docs/summary-of-fracture-caption-check.html`, dựng bằng `build-html-summary-of-fracture-caption-check.py`.
- Soát code: `plans/reports/code-reviewer-261226-2355-…md`, `plans/reports/code-reviewer-261227-0113-…md`.

## Câu hỏi còn mở

1. Bài chia train/test thế nào, và 1.257 mảnh có điểm có phải tập test không?
2. Mesh họ đem render nằm theo trục nào?
3. Người chấm được yêu cầu chấm theo tiêu chí gì (điểm không đi theo CIDEr-R lẫn Ref-Text)?
4. Model 7B của bài trên vật chưa thấy thì ra sao (không có checkpoint)?
5. 754 mảnh thử trùng số đo với mảnh train có phải cùng một mesh không?
