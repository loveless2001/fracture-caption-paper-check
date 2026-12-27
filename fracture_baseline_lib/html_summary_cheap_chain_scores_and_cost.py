"""Section of the HTML summary: the cheap chain (fracture detector, then a small network that picks a sentence)
next to the paper's model, in scores and in cost.

Every number comes from three result files:
- results/detector-then-sentence-chooser-chain.json                    (test objects seen in training)
- results/detector-then-sentence-chooser-chain-on-unseen-objects.json  (test objects never seen)
- results/paper-model-cost-timed-with-paper-code.json                  (the paper's training step and generation call, timed)
and from results/location-claims-against-true-fracture-surface.json for the upper/lower words.
"""

import csv
import json
from pathlib import Path

from fracture_baseline_lib.html_summary_page_parts import count, vn

T4_DOLLARS_PER_SECOND = 0.000150       # modal.com/pricing, read on 28/12/2026
L40S_DOLLARS_PER_SECOND = 0.000553
ONE_PIECE_AT_A_TIME_ON_LAPTOP_CPU_MS = (26, 57)   # measured twice by hand on a Ryzen 7 5800H, one thread (this session, the review)
INPUTS = [("class_only", "chỉ biết loại vật"), ("detected_fracture", "thêm mặt vỡ do mạng tìm ra"),
          ("true_fracture", "thêm mặt vỡ thật <small>(giả sử tìm mặt vỡ hoàn hảo)</small>")]


def dollars(value: float) -> str:
    return "$" + vn(value, 2 if value < 10 else 0)


def cheap_chain_section(here: Path, paper_test_pieces: int) -> tuple[str, dict]:
    """-> (the HTML of the section, a few ready-to-print numbers that other parts of the page quote)."""
    seen = json.loads((here / "results/detector-then-sentence-chooser-chain.json").read_text())
    unseen = json.loads((here / "results/detector-then-sentence-chooser-chain-on-unseen-objects.json").read_text())
    cost = json.loads((here / "results/paper-model-cost-timed-with-paper-code.json").read_text())
    claims = json.loads((here / "results/location-claims-against-true-fracture-surface.json").read_text())["test"]["all | all words"]

    def score_row(label: str, scores: dict) -> str:
        return (f'<tr><td>{label}</td><td class="n">{vn(scores["cider_r"], 3)}</td><td class="n">{vn(scores["ref_text"], 3)}</td>'
                f'<td class="n">{vn(100 * scores["captions_that_occur_once"], 1)}%</td><td class="n">{count(scores["different_captions"])}</td></tr>')

    rows = [score_row("<b>Model của bài</b>", seen["scores"]["sets"]["paper_model"])]
    for title, run in (("Chuỗi ghép, vật đã gặp lúc dạy", seen), ("Chuỗi ghép, vật chưa gặp", unseen)):
        rows += [score_row(f"{title}: {label}", run["scores"]["sets"][name]) for name, label in INPUTS]
    chain_claims = [v["separation_beyond_class"] for k, v in claims.items() if k.startswith("chain_")]
    assert len(chain_claims) == 6
    difference = seen["scores"]["sets"]["detected_fracture"]["minus_paper_model"]["ref_text"]

    with open(here / "data/captions.csv", encoding="utf-8") as handle:        # the label writer logged its seconds per caption
        label_rows = [float(row["elapsed_s"]) for row in csv.DictReader(handle)]
    run, generation, training = seen["runs"][0], cost["generation"], cost["training"]
    chain_seconds = (run["seconds_training_detectors"] + run["sentence_choosers"]["detected_fracture"]["seconds"]
                     + seen["seconds_embedding_all_reference_captions"])
    paper_seconds = 3600 * cost["training_estimate"]["gpu_hours"]
    per_piece = generation["seconds_per_piece"]["total"]
    step_seconds = [phase["seconds_per_step_of_two_pieces"] for phase in training["phases"].values()]
    peak = max(phase["peak_gpu_gigabytes"] for phase in training["phases"].values())
    numbers = {"paper_training_hours": vn(cost["training_estimate"]["gpu_hours"], 0), "paper_seconds_per_piece": vn(per_piece, 1),
               "chain_training_minutes": vn(chain_seconds / 60, 0), "training_time_ratio": count(int(round(paper_seconds / chain_seconds, -2)))}
    html = f"""<h3 id="chuoi-ghep">1.7. Một chuỗi ghép rẻ tiền: điểm và chi phí so với model của bài</h3>
<p>Phép thử: thay model 7 tỉ tham số bằng hai mạng nhỏ nối nhau. Mạng thứ nhất là mạng ở mục 1.6, tìm mặt vỡ và đoán loại vật ({count(round(run["detector_weights"] / 1000))} nghìn tham số). Mạng thứ hai ({count(round(run["sentence_choosers"]["detected_fracture"]["weights"] / 1000))} nghìn tham số) nhận kết quả đó rồi <b>chọn</b> một câu trong các câu mẫu của tập dạy. Chuỗi này không xem ảnh, không có model ngôn ngữ, và không viết ra câu mới.</p>
<div class="card scroll">
<table>
  <tr><th>Cách viết câu, chấm bằng code của tác giả trên {count(seen["scores"]["n_test_pieces"])} mảnh thử</th><th class="n">Trùng chữ<br>với câu mẫu<br><small>CIDEr-R</small></th><th class="n">Giống nghĩa<br>câu mẫu<br><small>Ref-Text</small></th><th class="n">Câu<br>không lặp</th><th class="n">Số câu<br>khác nhau</th></tr>
  {"".join(rows)}
</table>
</div>
<ul>
  <li><b>Vật đã gặp lúc dạy:</b> chuỗi ghép giống nghĩa câu mẫu hơn model của bài (chênh {vn(difference["mean"], 3, True)}, khoảng 95% từ {vn(difference["low"], 3, True)} tới {vn(difference["high"], 3, True)}), và trùng chữ ngang hoặc hơn nhẹ. Đây là cách chia của file công khai: mọi vật trong bộ thử đều có mảnh trong tập dạy (mục 1.1).</li>
  <li><b>Câu không lặp:</b> chuỗi ghép thua xa, vì nó chọn câu có sẵn. Đây là điểm bài báo lấy làm bằng chứng chính.</li>
  <li><b>Vật chưa gặp:</b> điểm của chuỗi tụt xuống; mạng tìm mặt vỡ chỉ đoán đúng loại vật ở {vn(100 * unseen["detector_on_test"]["class_accuracy"], 0)}% số mảnh (vật đã gặp: {vn(100 * seen["detector_on_test"]["class_accuracy"], 0)}%). Bài không có số nào trên vật chưa gặp, nên ba dòng này không so được với model của bài.</li>
  <li><b>Biết chỗ vỡ không làm điểm tăng.</b> Cho mạng chọn câu biết thêm mặt vỡ, kể cả mặt vỡ thật, điểm gần như không đổi so với khi chỉ biết loại vật. Thước đo của bài không thưởng cho việc biết chỗ vỡ.</li>
  <li><b>Câu của chuỗi cũng không bám chỗ vỡ thật.</b> Trên phép đo của Phần 2, từ “trên/dưới” trong câu chuỗi chọn đạt {vn(min(chain_claims))}–{vn(max(chain_claims))} (0,5 = đoán mò), kể cả khi mạng được cho biết mặt vỡ thật. Ghép vào câu mẫu thì thừa hưởng luôn vấn đề của câu mẫu; kết quả này chịu cùng giả định chưa kiểm được ở Phần 2.</li>
</ul>

<div class="card scroll">
<table>
  <tr><th>Chi phí</th><th>Model của bài</th><th>Chuỗi ghép</th></tr>
  <tr><td>Số tham số phải dạy</td><td>{vn(training["weights"]["lora"] / 1e6, 0)} triệu (LoRA) và {vn(training["weights"]["curvature_token_encoder"] / 1e6, 1)} triệu (bộ đọc đĩa độ cong), trên nền model 7 tỉ tham số</td><td>{run["detectors_trained"]} mạng tìm mặt vỡ × {count(round(run["detector_weights"] / 1000))} nghìn, và {count(round(run["sentence_choosers"]["detected_fracture"]["weights"] / 1000))} nghìn cho mạng chọn câu</td></tr>
  <tr><td>Dạy</td><td>ít nhất {vn(paper_seconds / 3600, 0)} giờ trên GPU L40S, khoảng {dollars(paper_seconds * L40S_DOLLARS_PER_SECOND)}</td><td>{vn(chain_seconds / 60, 0)} phút trên GPU T4, khoảng {dollars(chain_seconds * T4_DOLLARS_PER_SECOND)}</td></tr>
  <tr><td>Bộ nhớ GPU lúc dạy</td><td>đỉnh {vn(peak, 1)} GB</td><td>không đo</td></tr>
  <tr><td>Viết câu cho một mảnh</td><td>{vn(per_piece, 1)} giây trên L40S, từng mảnh một, hai câu mỗi mảnh</td><td>{vn(1000 * run["seconds_per_piece_on_gpu"], 1)} ms trên T4 khi chạy theo lô; {ONE_PIECE_AT_A_TIME_ON_LAPTOP_CPU_MS[0]}–{ONE_PIECE_AT_A_TIME_ON_LAPTOP_CPU_MS[1]} ms trên CPU laptop, từng mảnh một</td></tr>
  <tr><td>Viết câu cho {count(paper_test_pieces)} mảnh thử</td><td>{vn(paper_test_pieces * per_piece / 60, 0)} phút, khoảng {dollars(paper_test_pieces * per_piece * L40S_DOLLARS_PER_SECOND)}</td><td>dưới 1 giây GPU</td></tr>
</table>
</div>
<p><b>Cách đo bên bài báo.</b> Bài nêu máy đã dùng (một GPU 32 GB) nhưng không nêu thời gian, và không công bố model đã dạy. Trang này chạy đúng code dạy của tác giả với cấu hình của họ, đưa vào số ngẫu nhiên có cùng kích thước với đĩa độ cong, đo được {vn(min(step_seconds), 1)}–{vn(max(step_seconds), 1)} giây cho mỗi bước hai mảnh, rồi nhân với {count(cost["training_estimate"]["steps_of_two_pieces"])} bước mà cấu hình của họ đòi hỏi. Đỉnh bộ nhớ {vn(peak, 1)} GB khớp với việc bài nói cấu hình 2.048 điểm không vừa bộ nhớ.</p>
<div class="takeaway">Trên thước đo của chính bài, một chuỗi rẻ hơn khoảng {numbers["training_time_ratio"]} lần về thời gian dạy đạt điểm ngang model của bài trên vật đã gặp. Nhưng điều đó nói về thước đo nhiều hơn là về chuỗi: thước đo thưởng cho câu điển hình của loại vật, và cả hai cách đều chưa cho thấy câu tả bám chỗ vỡ thật.</div>
<p class="cap">Con số bên bài là mức thấp nhất: chưa tính bước dựng đĩa độ cong từ hình dạng, các lần kiểm tra giữa chừng và việc lưu model. GPU đo (L40S) khác GPU của tác giả, nên số giờ thật của họ có thể lệch. Giá lấy từ bảng giá Modal ngày 28/12/2026. Cả hai cách đều cần bộ câu mẫu; theo file công khai, riêng model viết mẫu đã chạy khoảng {vn(sum(label_rows) / 3600, 0)} giờ GPU để viết {count(len(label_rows))} câu. Mạng tìm mặt vỡ ở đây là mạng tự dạy, chưa phải công cụ sẵn có như GARF; chuỗi chưa có bước gọi tên bộ phận, mỗi bên chỉ chạy một lần, và chưa có người chấm câu của chuỗi.</p>
"""
    return html, numbers
