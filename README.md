# Soi bài báo chú thích vết vỡ 3D

Kiểm tra độc lập bài báo **“3D fracture captioning from curvature disks with vision-language models”**
(Pattern Recognition Letters 212 (2027) 105–111, DOI `10.1016/j.patrec.2026.12.004`), dựa trên toàn văn bài báo
và repo công khai của tác giả ([NoodleGodz/Curvebased_Captioning](https://github.com/NoodleGodz/Curvebased_Captioning),
commit `f9ca4d1`).

Bài báo dạy một model ngôn ngữ 7 tỉ tham số viết một câu tiếng Anh tả chỗ vỡ của một mảnh đồ vật 3D.
Repo này hỏi: kết quả trong bài chắc tới đâu, và một cách làm rẻ hơn nhiều có đáp ứng được cùng tác vụ không.

- **Trang tổng hợp, viết cho người ngoài ngành:** [docs/summary-of-fracture-caption-check.html](docs/summary-of-fracture-caption-check.html)
  (tải về rồi mở bằng trình duyệt), hoặc [bản xem trực tuyến](https://claude.ai/artifact/JBSfZ9cvViSFrFcfG6VMLZ).
- **Nhật ký thí nghiệm và các bản soát độc lập:** [plans/reports/](plans/reports/).

Repo này không liên quan tới nhóm tác giả. Đây là phê bình một công trình đã công bố, không phải phê bình con người.

## Kết quả chính

Mọi con số dưới đây đọc từ thư mục `results/` và có trong trang tổng hợp, kèm cách đo.

| Câu hỏi | Kết quả |
|---|---|
| Model có được thử trên vật mới không? | Trong file công khai, cả 279/279 vật của bộ thử đều có mảnh nằm ngoài bộ thử, trái với lời bài viết. |
| Người chấm thấy câu tả đúng chỗ vỡ không? | 61% lượt chấm cho 4–5 điểm; người chỉ chấm model của bài, không chấm câu mẫu hay cách làm khác. |
| Điểm máy có đi theo điểm người không? | Không: tương quan +0,013 và −0,014. |
| Một câu cố định cho mỗi loại vật được bao nhiêu điểm? | Trùng chữ (CIDEr-R) 0,70, cao hơn model của bài (0,45). |
| Đổi chỗ vỡ trong câu của model sang đầu bên kia thì sao? | Điểm giống nghĩa tổng chỉ giảm 0,003 trên 960 câu. |
| Model viết câu mẫu có nhìn ra chỗ vỡ khi hỏi thẳng không? | 0,57 khi vật nằm nghiêng như file gốc, 0,82–0,83 khi dựng đứng, 0,90 với ảnh nhìn ngang (0,5 = đoán mò). |
| Cách rẻ (mạng nhỏ tìm mặt vỡ rồi ghép câu) có nói đúng chỗ vỡ cao hay thấp không? | 0,82 trên vật đã gặp, 0,74 trên vật chưa gặp; model của bài 0,51 trên cùng 876 mảnh. |
| Chi phí? | Model của bài: ước tính ít nhất 68,8 giờ GPU để dạy, khoảng 3 giây mỗi mảnh. Cách rẻ: khoảng 5 phút dạy trên một GPU T4. |

## Giới hạn, cần đọc trước khi trích dẫn

- **Giả định chưa kiểm được.** Tác giả không công bố các mảnh 3D họ dùng, chỉ công bố tên file. Repo này coi
  `fractured_11/piece_0.obj` là mảnh cùng tên trong bộ Breaking Bad. Mọi kết luận về việc câu mẫu hay câu của
  model của bài có khớp chỗ vỡ thật hay không (con số 0,51 ở trên) đều phụ thuộc giả định này. Các kết quả
  khác thì không.
- **Hai bên không cùng điều kiện.** Mạng nhỏ được dạy thẳng mặt vỡ ghi trong dữ liệu; model của bài chỉ được
  dạy bằng câu mẫu. Phép so chỉ đo một việc là vỡ ở trên hay ở dưới, không đo cả câu. Theo thước của chính
  bài báo thì model của bài vẫn cao hơn cách rẻ.
- **Không biết model của bài được thử thế nào.** Tác giả không công bố trọng số; câu của model lấy từ bảng
  điểm người chấm.
- **Chi phí là ước tính.** Thời gian đo bằng code của tác giả với dữ liệu hình học ngẫu nhiên, trên GPU khác
  loại bài dùng; chưa tính bước tiền xử lý và kiểm định.
- **Câu của cách rẻ chưa có người chấm.** Khung câu tiếng Anh viết tay, chưa đo độ tự nhiên.
- **Mỗi thí nghiệm chạy một lần**, phần lớn với một hạt giống ngẫu nhiên.

## Cấu trúc

```
download-paper-repo-files-at-pinned-commit.py   tải các file của repo bài báo về data/
run-*-on-modal.py, time-*-on-modal.py           thí nghiệm chạy trên Modal (cần GPU)
score-*.py                                      chấm điểm trên máy, đọc results/
build-html-summary-of-fracture-caption-check.py dựng trang tổng hợp từ results/
fracture_baseline_lib/                          code dùng chung
results/                                        kết quả đã chạy (JSON) và ba ảnh minh hoạ
docs/                                           trang tổng hợp đã dựng
plans/reports/                                  nhật ký thí nghiệm và các bản soát
```

## Chạy lại

Dựng lại trang từ kết quả có sẵn (không cần GPU; cần Python 3.11+ với `numpy` và `scipy`):

```bash
python download-paper-repo-files-at-pinned-commit.py
python score-caption-location-claims-against-true-fracture-surface.py
python build-html-summary-of-fracture-caption-check.py
```

Chạy lại thí nghiệm cần tài khoản [Modal](https://modal.com); script đầu tiên tự tạo volume `fracture-caption-baseline-data`.
Mỗi script ghi cách gọi ở đầu file. Thứ tự:

```bash
modal run run-fracture-caption-baseline-on-modal.py                  # tải Breaking Bad, lấy điểm, chấm baseline
modal run run-fracture-caption-baseline-on-modal.py --step facts     # mặt vỡ thật của từng mảnh
modal run run-fracture-location-network-on-modal.py                  # mạng nhỏ đoán chỗ vỡ
modal run run-fracture-location-network-on-modal.py --step train --folds 3
modal run run-teacher-vlm-fracture-location-test-on-modal.py --step images
modal run run-teacher-vlm-fracture-location-test-on-modal.py --step ask
modal run run-fracture-detector-then-sentence-chooser-chain-on-modal.py --folds 3
modal run run-slot-filled-fracture-caption-pipeline-on-modal.py --folds 3
modal run score-paper-model-captions-with-location-words-swapped-on-modal.py
modal run time-paper-model-training-and-inference-steps-on-modal.py
```

Bỏ `--folds 3` để chạy theo cách chia của file công khai (vật trong bộ thử đã gặp lúc dạy).

## Dữ liệu và giấy phép

- Repo của bài báo không ghi giấy phép, và bảng điểm người chấm của họ có mã thiết bị của từng người chấm.
  Vì vậy repo này **không chép lại** các file đó; script tải ở trên lấy chúng từ repo gốc tại đúng commit đã dùng.
- Các file trong `results/` có chứa câu tả của model của bài và câu mẫu của các mảnh thử, giữ lại để dựng
  được trang mà không phải chạy lại. Trang tổng hợp trích một số đoạn lời dặn và code của tác giả để bình luận.
- Code và kết quả của repo này theo giấy phép [MIT](LICENSE). Giấy phép đó không áp cho câu tả, lời dặn và code của tác giả bài báo được trích lại.
- Bộ dữ liệu Breaking Bad (phần `everyday`, [doi:10.5683/SP3/LZNPKB](https://doi.org/10.5683/SP3/LZNPKB)) được tải thẳng từ nguồn gốc khi chạy, không nằm trong repo.

Thấy chỗ sai thì mở issue; mọi con số ở đây đều có thể chạy lại.
