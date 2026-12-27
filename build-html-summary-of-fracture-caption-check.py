"""Write docs/summary-of-fracture-caption-check.html: the whole check of the fracture-captioning paper on one page.

The page is written for readers outside the field. It has two parts: what could be checked for
certain (the paper's own numbers, its two public tables, and experiments built here from start to
end), and what could not be settled (whether the captions name the real place of the break), with
the reason why. Every number is read from results/*.json or computed from the paper's public
tables, except the figures copied from the paper itself (PAPER in the lib module) and three figures
that the code review ran and this project did not rerun; those are marked on the page.
Run with a Python that has numpy, scipy and pillow.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from fracture_baseline_lib.html_summary_page_parts import SCALE, STYLE, bar_row, count, picture, share_row, vn  # noqa: E402
from fracture_baseline_lib.html_summary_quoted_prompts_and_code import QUOTE_STYLE, quoted_prompts_and_code  # noqa: E402
from fracture_baseline_lib.html_summary_cheap_chain_scores_and_cost import cheap_chain_section  # noqa: E402
from fracture_baseline_lib.html_summary_slot_pipeline_and_metric_examples import EXAMPLE_STYLE, slot_pipeline_and_metric_sections  # noqa: E402
from fracture_baseline_lib.html_summary_reviewer_questions_and_existing_solutions import QUESTION_STYLE, existing_solutions, reviewer_questions  # noqa: E402
from fracture_baseline_lib.paper_full_text_claims_checked_against_public_files import checks  # noqa: E402


def load(name: str) -> dict:
    return json.loads((HERE / "results" / name).read_text())


def human_score_against_metrics(baseline: dict) -> dict:
    """Rank correlation between the paper's human scores and the paper's two metrics, for the paper model's first caption."""
    scores = defaultdict(list)
    with open(HERE / "data/reviewer-scores.csv", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["score_1"].strip():
                scores[row["path"]].append(float(row["score_1"]))
    paths = baseline["scores"]["paths"]
    human = np.array([np.mean(scores[p]) for p in paths])
    return {metric: float(spearmanr(human, np.array(values, dtype=float))[0])
            for metric, values in baseline["scores"]["per_piece"]["paper_model"].items()} | {"pieces": len(paths)}


def label_table_facts() -> dict:
    """From the paper's public caption table: how often a piece's two captions name the same fracture type, and the images per caption."""
    with open(HERE / "data/captions.csv", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    types = defaultdict(set)
    for row in rows:
        types[row["path"]].add(row["fracture_type"])
    return {"pieces": len(types), "same_type": sum(len(kinds) == 1 for kinds in types.values()),
            "images_per_caption": sorted({len(json.loads(row["images_used"])) for row in rows})}


def pct(share: float, digits: int = 0) -> str:
    return vn(100 * share, digits) + "%"


def main() -> None:
    claims, teacher, baseline = load("location-claims-against-true-fracture-surface.json"), load("teacher-answers-against-true-fracture-height.json"), load("baseline-against-paper-model.json")
    unseen = load("fracture-location-network-on-unseen-objects.json")     # the network is only reported on objects it never saw
    words_all = claims["test"]["all | all words"]
    conditions, networks = teacher["conditions"], teacher["small_network_predicted_height"]
    sets, human, labels = baseline["scores"]["sets"], human_score_against_metrics(baseline), label_table_facts()
    assert labels["images_per_caption"] == [6], labels["images_per_caption"]      # the page says the label writer saw six images per caption
    check = checks(HERE)
    paper, split, scores, reviewed, mapping = check["paper"], check["split"], check["human"], check["reviewed"], check["mapping"]
    # the public review table must be the paper's own human evaluation, or the split check says nothing about the paper
    assert (split["test_pieces"], scores["reviews"], scores["ratings"]) == (paper["test_objects"], paper["reviews"], paper["ratings"])
    assert round(scores["mean"], 2) == paper["rating_mean"] and round(scores["share_4_or_5"], 4) == paper["share_4_or_5"]
    same_object_outside = split["pieces_outside"] - split["pieces_outside_of_objects_not_in_test"]
    taught_at_least = (same_object_outside - round(0.1 * split["pieces"])) // 100 * 100      # if one tenth of the pieces is the validation part, as the paper says
    stored, upright, side = conditions["as_stored, small"], conditions["upright, small"], conditions["side_view, large"]
    network_weights = unseen["training"][0]["weights"]
    splinters, nearly_whole = mapping["wording_of_splinters"], mapping["wording_of_nearly_whole"]

    chain_html, chain_numbers = cheap_chain_section(HERE, paper["test_objects"])
    metric_html, metric_numbers, head_to_head = slot_pipeline_and_metric_sections(HERE)
    numbers = {
        **chain_numbers, **metric_numbers,
        "retrieval": f'{vn(100 * paper["retrieval_top1"]["prediction_1"], 1)}–{vn(100 * paper["retrieval_top1"]["reference_1"], 1)}%',
        "fixed_sentences": sets["true_class"]["different_captions"], "fixed_ref_text": vn(sets["true_class"]["ref_text"], 3),
        "paper_ref_text": vn(sets["paper_model"]["ref_text"], 3), "images_ref_text": vn(paper["ref_text"]["six_images"], 3),
        "unique_images": pct(paper["unique"]["six_images"], 1), "unique_disks": pct(paper["unique"]["curvature_disks"], 1),
        "upright": vn(upright["lean_to_upper"]["ranks_upper_first"]), "side_view": vn(side["lean_to_upper"]["ranks_upper_first"]),
        "network_thousands": count(round(network_weights / 1000)), "network_points": vn(unseen["test"]["points_average_precision"]),
        "ratings_2_or_3": pct(scores["share_2_or_3"]), "ratings": count(scores["ratings"]), "corrected": pct(paper["captions_corrected_share"], 2),
        "same_type": pct(labels["same_type"] / labels["pieces"]), "human_cider": vn(human["cider_r"], 3, True), "human_ref_text": vn(human["ref_text"], 3, True),
    }

    def lean(key: str) -> str:
        return vn(conditions[key]["lean_to_upper"]["ranks_upper_first"])

    def lean_row(key: str, label: str, **style) -> str:
        row = conditions[key]["lean_to_upper"]
        return bar_row(label, row["ranks_upper_first"], row["ranks_upper_first_95"], **style)

    small_network = networks["objects unseen in training"]
    trial = HERE / "results/teacher-test-trial"
    shots = [("piece1-as_stored-overview.png", "Giữ nguyên trục của dữ liệu, camera của tác giả: cái bát nằm nghiêng."),
             ("piece1-upright-overview.png", "Cùng mảnh đó sau khi xoay cho đứng thẳng."),
             ("piece1-side_view-overview.png", "Ảnh dễ nhất: đứng thẳng, nhìn ngang từ phía bị vỡ.")]
    figures = "".join(f'<figure><img src="{picture(trial / name)}" alt="{text}"><figcaption>{text}</figcaption></figure>' for name, text in shots)
    score_rows = "".join([
        share_row("0–1: gọi sai loại vật", scores["share_by_score"][0] + scores["share_by_score"][1], muted=True),
        share_row("2: đúng loại vật, sai chỗ vỡ", scores["share_by_score"][2]),
        share_row("3: đúng loại vật, chỗ vỡ đúng một phần", scores["share_by_score"][3]),
        share_row("4: đúng cả hai, còn thiếu sót nhỏ", scores["share_by_score"][4]),
        share_row("5: đúng và đủ", scores["share_by_score"][5])])

    def network_cell(key: str) -> str:
        return f'<td class="n">{vn(unseen["test"][key])}</td>'

    page = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Soi bài báo chú thích vết vỡ 3D</title>
<meta name="claude:search" content="Báo cáo kiểm tra một bài báo về việc dùng model AI viết câu mô tả vết vỡ của đồ vật 3D. Trang viết cho người ngoài ngành, gồm biểu đồ thanh, bảng và ảnh minh hoạ. Người đọc xem phần đã kiểm được chắc (cách chia bộ thử, điểm người chấm, số liệu trong bài, thí nghiệm hỏi thẳng model Qwen2.5-VL, một mạng nhỏ), phần chưa kết luận được, đánh giá, giới hạn và câu hỏi còn mở. Còn gọi là fracture captioning review, replication check, paper review.">
<style>{STYLE}{QUOTE_STYLE}{QUESTION_STYLE}{EXAMPLE_STYLE}</style>
</head>
<body>
<main>
<h1>Soi bài báo chú thích vết vỡ 3D</h1>
<p class="lede">Một bài báo dạy máy viết một câu tả chỗ vỡ của đồ vật 3D, kiểu “vành trên của cái bình bị vỡ”. Trang này đọc toàn văn bài báo, rồi dùng chính dữ liệu tác giả công bố để xem kết quả trong bài chắc tới đâu.</p>
<p class="cap">Bài: “3D fracture captioning from curvature disks with vision-language models”, Pattern Recognition Letters 212 (2027) 105–111. Đã đọc toàn văn; dữ liệu và code lấy từ repo công khai của tác giả. Thực hiện ngày 26–28/12/2026. Code và kết quả để chạy lại: <a href="https://github.com/loveless2001/fracture-caption-paper-check">github.com/loveless2001/fracture-caption-paper-check</a>.</p>

{head_to_head}
<div class="tiers">
  <div class="tier"><div class="step">Kiểm được</div><div class="name">Máy có được thử trên vật mới?</div>
    <div class="num">{split["test_objects_with_pieces_outside"]}/{split["test_objects"]}</div>
    <div class="what">vật trong bộ thử cũng có mảnh nằm ngoài bộ thử, trái với lời bài viết</div>
    <div class="status bad"><i>✕</i>Không</div></div>
  <div class="tier"><div class="step">Kiểm được</div><div class="name">Người chấm thấy câu tả đúng chỗ vỡ?</div>
    <div class="num">{pct(scores["share_4_or_5"])}</div>
    <div class="what">lượt chấm cho là đúng; {pct(scores["share_2_or_3"])} cho là sai hoặc chỉ đúng một phần</div>
    <div class="status mid"><i>!</i>Khoảng 6 trên 10</div></div>
  <div class="tier"><div class="step">Chưa kết luận được</div><div class="name">Câu tả có khớp chỗ vỡ thật?</div>
    <div class="num">?</div>
    <div class="what">phép đo của trang này dựa vào một giả định chưa kiểm được</div>
    <div class="status mid"><i>!</i>Chưa biết</div></div>
</div>

<h2>Bài báo làm gì</h2>
<p>Dữ liệu là bộ Breaking Bad: đồ vật thường ngày như bình, bát, cốc, ấm được máy tính mô phỏng cho vỡ ra. Bài muốn máy nhận hình dạng của một mảnh vỡ rồi viết một câu tiếng Anh tả nó vỡ ở đâu và vỡ kiểu gì.</p>
<div class="flow">
  <div><b>1. Dựng ảnh</b>Vật nguyên đặt cạnh mảnh vỡ, mặt vỡ được tô sẵn màu cam</div>
  <div><b>2. Viết câu mẫu</b>Một model AI có sẵn (Qwen2.5-VL, 7 tỉ tham số) xem 6 ảnh rồi viết câu tả</div>
  <div><b>3. Người soát</b>Bài viết mỗi câu mẫu có một người đối chiếu với ảnh; {pct(paper["captions_corrected_share"], 2)} bị sửa</div>
  <div><b>4. Dạy model của bài</b>Một bản khác của cùng model học viết câu giống câu mẫu, nhưng chỉ nhận số đo hình dạng, không xem ảnh</div>
</div>
<p>Số đo hình dạng ở bước 4 là đóng góp chính của bài. Máy lấy 1.024 điểm trên bề mặt mảnh; quanh mỗi điểm, nó ghi lại bề mặt cong ra sao thành một ô 32×32, gọi là “đĩa độ cong”.</p>
<p>Trang này dùng ba tên. <b>Câu mẫu</b> là câu ở bước 2 và 3. <b>Model viết mẫu</b> là model ở bước 2. <b>Model của bài</b> là model ở bước 4.</p>
<p>Bài chấm kết quả bằng hai cách: máy đo xem câu của model giống câu mẫu tới đâu, và {paper["participants"]} người chấm điểm từ 0 đến 5.</p>

<h2>Phần 1. Những điều kiểm được chắc</h2>
<p class="cap">Các mục dưới đây chỉ dùng số in trong bài báo, hai bảng công khai của tác giả, hoặc thí nghiệm do trang này tự dựng từ đầu đến cuối.</p>

<h3>1.1. Bộ thử không phải vật mới</h3>
<p>Muốn biết máy học được thật hay chỉ thuộc bài, phải thử nó trên vật nó chưa từng gặp. Bài viết rằng đã làm vậy: mọi mảnh vỡ của cùng một vật gốc nằm trọn trong một phần, hoặc phần để dạy, hoặc phần để thử.</p>
<p>File công khai cho thấy điều ngược lại. Bộ thử có {count(split["test_pieces"])} mảnh thuộc {split["test_objects"]} vật. Cả {split["test_objects_with_pieces_outside"]} vật đó đều có mảnh khác nằm ngoài bộ thử. Trong {count(split["pieces_outside"])} mảnh nằm ngoài bộ thử, chỉ {split["pieces_outside_of_objects_not_in_test"]} mảnh thuộc vật không có mặt trong bộ thử.</p>
<p class="cap">Bộ thử ở đây là {count(split["test_pieces"])} mảnh có điểm người chấm. Đó đúng là bộ thử của bài: số lượt chấm, số điểm và điểm trung bình trong file khớp với bài từng con số. File không tách phần dạy với phần kiểm giữa chừng; nếu phần kiểm chiếm một phần mười như bài viết thì ít nhất khoảng {count(taught_at_least)} mảnh cùng vật với bộ thử đã được dùng để dạy.</p>

<h3>1.2. Số in trong chính bài báo</h3>
<div class="card scroll">
<table>
  <tr><th>Phép đo trong bài</th><th>Kết quả</th><th>Nghĩa là gì</th></tr>
  <tr><td>Đưa một câu tả, bắt máy tìm đúng vật của nó trong {count(paper["test_objects"])} vật</td><td>Trúng {vn(100 * paper["retrieval_top1"]["prediction_1"], 1)}–{vn(100 * paper["retrieval_top1"]["reference_1"], 1)}% số lần, với cả câu mẫu lẫn câu của model</td><td>Câu tả gần như không đủ riêng để nhận ra vật của nó</td></tr>
  <tr><td>Câu của model giống câu mẫu tới đâu (thang 0–1)</td><td>Đĩa độ cong {vn(paper["ref_text"]["curvature_disks"], 3)}<br>Điểm rời {vn(paper["ref_text"]["pointwise_curvature"], 3)}<br>Đưa thẳng 6 ảnh {vn(paper["ref_text"]["six_images"], 3)}</td><td>Ba cách đưa hình dạng vào cho kết quả như nhau</td></tr>
  <tr><td>Hai câu mẫu của cùng một mảnh giống nhau tới đâu</td><td>{vn(paper["ref_text"]["reference_to_reference"], 3)}</td><td>Câu của model giống câu mẫu hơn cả hai câu mẫu giống nhau</td></tr>
  <tr><td>Tỉ lệ câu không lặp lại giữa các mảnh</td><td>Đĩa độ cong {vn(paper["unique"]["curvature_disks"], 3)}<br>Điểm rời {vn(paper["unique"]["pointwise_curvature"], 3)}<br>Đưa thẳng 6 ảnh {vn(paper["unique"]["six_images"], 3)}</td><td>Chỗ duy nhất cách làm của bài hơn hẳn</td></tr>
</table>
</div>
<p>Điểm mạnh mà bài nêu là câu ít lặp lại. Nhưng ít lặp không có nghĩa là đúng. Một model có sẵn mà bài đem ra so (LLaVA-3D) viết câu còn ít lặp hơn ({vn(paper["unique"]["llava_3d"], 3)}) trong khi giống câu mẫu kém nhất ({vn(paper["ref_text_other_methods"]["llava_3d"], 3)}). Bài cũng cho biết lúc dạy phải thêm một thành phần ép các mảnh cho ra kết quả khác nhau; bỏ nó đi thì model viết gần như cùng một câu cho mọi mảnh.</p>
<p class="cap">Ở dòng đầu, đoán mò sẽ trúng {vn(100 / paper["test_objects"], 2)}%. Bài không bình luận con số này, dù nêu tra cứu là một ứng dụng.</p>

<h3>1.3. Người chấm nói gì</h3>
<p>Thang điểm của bài: 0–1 là gọi sai loại vật; 2–3 là đúng loại vật nhưng chỗ vỡ sai hoặc chỉ đúng một phần; 4–5 là đúng cả hai.</p>
<div class="card chart">
  <h3>{count(scores["ratings"])} điểm người chấm cho câu của model của bài</h3>
  {score_rows}
</div>
<ul>
  <li><b>Khoảng 4 trên 10 lượt chấm thấy chỗ vỡ chưa đúng.</b> {pct(scores["share_2_or_3"])} số điểm là 2 hoặc 3. Điểm trung bình {vn(scores["mean"])} trên 5.</li>
  <li><b>Không có điểm 0 hay 1 nào.</b> Model của bài không được cho biết loại vật, vậy mà không lần nào bị chấm là gọi sai. Có thể form chấm không có nút 0–1, cũng có thể model đã gặp chính những vật này lúc học (mục 1.1). File không cho biết là trường hợp nào.</li>
  <li><b>Chỉ câu của model của bài được chấm.</b> Câu mẫu và các cách làm khác không được người chấm, nên không có gì để so.</li>
  <li><b>Điểm máy không đi theo điểm người.</b> Mảnh nào có câu giống câu mẫu hơn cũng không được người chấm cao hơn: độ liên quan là {vn(human["cider_r"], 3, True)} và {vn(human["ref_text"], 3, True)} trên thang mà 0 là không liên quan, 1 là đi cùng nhau hoàn toàn ({count(human["pieces"])} mảnh). Bài không báo con số này.</li>
</ul>

<h3>1.4. Một câu cố định cho mỗi loại vật cũng đạt điểm máy ngang model của bài</h3>
<div class="card scroll">
<table>
  <tr><th>Cách viết câu, chấm bằng code của tác giả</th><th class="n">Trùng chữ với câu mẫu<br><small>CIDEr-R</small></th><th class="n">Giống nghĩa câu mẫu<br><small>Ref-Text</small></th><th class="n">Số câu khác nhau</th></tr>
  <tr><td>Model của bài</td><td class="n">{vn(sets["paper_model"]["cider_r"], 3)}</td><td class="n">{vn(sets["paper_model"]["ref_text"], 3)}</td><td class="n">{count(sets["paper_model"]["different_captions"])}</td></tr>
  <tr><td>Một câu cố định cho mỗi loại vật, biết trước loại vật</td><td class="n">{vn(sets["true_class"]["cider_r"], 3)}</td><td class="n">{vn(sets["true_class"]["ref_text"], 3)}</td><td class="n">{sets["true_class"]["different_captions"]}</td></tr>
  <tr><td>Mạng nhỏ tự đoán loại vật rồi chọn câu cố định, vật chưa gặp <small>(bản soát code chạy)</small></td><td class="n">0,475</td><td class="n">0,801</td><td class="n">–</td></tr>
  <tr><td>Một câu mẫu bốc ngẫu nhiên của cùng loại vật <small>(bản soát code chạy)</small></td><td class="n">0,37–0,39</td><td class="n">–</td><td class="n">–</td></tr>
</table>
</div>
<p>Điểm máy của bài thưởng cho việc nói đúng loại vật và viết đúng giọng của câu mẫu. Không cần nhìn vết vỡ cũng đạt được mức của model 7 tỉ tham số. {sets["true_class"]["different_captions"]} câu cố định thắng nhờ biết trước loại vật và nhờ chọn câu điển hình nhất; khi phải tự đoán loại vật trên vật chưa gặp thì chỉ ngang model của bài.</p>

<h3>1.5. Model viết mẫu có nhìn ra chỗ vỡ không</h3>
<p>Thử thẳng: dựng ảnh bằng chính code dựng ảnh của tác giả cho {teacher["pieces"]} mảnh chỉ mất một phần nhỏ, rồi hỏi model viết mẫu đúng một câu: mặt vỡ màu cam nằm ở nửa trên hay nửa dưới của vật? Đáp án lấy từ dữ liệu, nơi ghi rõ mặt nào là mặt vỡ. (<a href="#cau-hoi-teacher">xem nguyên văn câu hỏi</a>)</p>
<div class="shots">{figures}</div>
<div class="card chart">
  <h3>Hỏi thẳng “vỡ ở nửa trên hay nửa dưới”, {teacher["pieces"]} mảnh</h3>
  <div class="legend"><span style="--c:var(--series-1)">Model viết mẫu (Qwen2.5-VL 7 tỉ tham số)</span><span style="--c:var(--series-2)">Mạng nhỏ ở mục 1.6</span><span class="mark">khoảng dao động 95%</span></div>
  {lean_row("as_stored, small", "Vật nằm nghiêng, 6 ảnh kiểu của bài")}
  {lean_row("upright, small", "Vật dựng đứng, 6 ảnh kiểu của bài")}
  {lean_row("side_view, large", "Vật dựng đứng, 1 ảnh nhìn ngang")}
  {bar_row("Mạng nhỏ, vật chưa gặp", small_network["ranks_upper_first"], small_network["ranks_upper_first_95"], second_series=True, gap=True)}
  {SCALE}
  <p class="cap">Cách đọc: lấy một mảnh vỡ ở nửa trên và một mảnh vỡ ở nửa dưới. Thanh cho biết trong bao nhiêu phần số cặp như vậy, model nghiêng về “trên” nhiều hơn cho đúng mảnh vỡ ở trên. 1 là luôn đúng, 0,5 là đoán mò. Chỉ cần biết loại vật đã được {vn(teacher["class_mean_height_alone"]["ranks_upper_first"])}.</p>
</div>
<ul>
  <li><b>Hướng đặt vật quyết định.</b> Vật nằm nghiêng: {lean("as_stored, small")}, ngang mức chỉ biết loại vật. Dựng đứng: {lean("upright, small")}. Ảnh nhìn ngang: {lean("side_view, large")}.</li>
  <li><b>Ảnh to hay nhỏ không đổi kết quả.</b> Phóng ảnh to gần gấp đôi mỗi chiều vẫn ra {lean("as_stored, large")} khi vật nằm nghiêng và {lean("upright, large")} khi dựng đứng.</li>
  <li><b>Khi vật nằm nghiêng, model trả lời theo chiều “trên” của bức ảnh</b> chứ không theo chiều trên của vật.</li>
  <li><b>Bắt chọn một chữ thì nó gần như luôn chọn LOWER</b> ({stored["said_lower"]}/{teacher["pieces"]} mảnh khi vật nằm nghiêng). Thông tin nằm ở chỗ nó nghiêng về chữ nào nhiều hơn, không nằm ở chữ nó chọn.</li>
</ul>
<div class="takeaway">Model viết mẫu nhìn ra chỗ vỡ khi vật đứng thẳng trong ảnh, và gần như không khi vật nằm nghiêng. Code dựng ảnh của tác giả lấy một trục khác với trục chiều cao của dữ liệu làm chiều “trên”; bài không nói có xoay vật trước khi dựng ảnh hay không.</div>
<p class="cap">Ảnh ở mục này do trang này dựng từ các mảnh của bộ dữ liệu gốc, có thể khác các mảnh tác giả đã dùng (xem Phần 2). Kết quả cho biết model làm được gì, không cho biết nó đã thấy gì lúc viết câu mẫu.</p>

<h3>1.6. Một mạng nhỏ học thẳng từ dữ liệu</h3>
<p>Dữ liệu đã ghi sẵn mặt nào là mặt vỡ. Thay vì đi vòng qua câu chữ, có thể dạy thẳng một mạng nhỏ đoán chỗ vỡ từ 1.024 điểm trên bề mặt mảnh. Mạng này có {count(round(network_weights / 1000))} nghìn tham số, nhỏ hơn model của bài khoảng {count(round(7e9 / network_weights / 1000))} nghìn lần, dạy mất chừng 2 phút.</p>
<p>Mạng được thử trên vật mới đúng nghĩa: 288 vật chia làm 3 nhóm, mỗi mảnh do một mạng chưa từng gặp mảnh nào của vật đó đoán.</p>
<div class="card scroll">
<table>
  <tr><th>Việc</th><th class="n">Mạng nhỏ</th></tr>
  <tr><td>Xếp đúng mảnh vỡ cao với mảnh vỡ thấp, cùng phép đo ở mục 1.5 (0,5 là đoán mò)</td><td class="n">{vn(small_network["ranks_upper_first"])}</td></tr>
  <tr><td>Chỉ ra điểm nào nằm trên mặt vỡ (1 là hoàn hảo; chỉ bừa được khoảng {vn(unseen["test"]["points_on_fracture_share"])})</td>{network_cell("points_average_precision")}</tr>
  <tr><td>Sai số khi đoán chiều cao chỗ vỡ (đoán theo trung bình của loại vật: {vn(unseen["test"]["height_error_when_guessing_the_class_mean"])})</td>{network_cell("height_error_mean")}</tr>
  <tr><td>Đoán đúng loại vật trong 11 loại</td>{network_cell("class_accuracy")}</tr>
</table>
</div>
<p>Mạng nhỏ lấy ra được một phần vị trí vết vỡ từ hình dạng, nhưng chưa giỏi: sai số chiều cao chỉ nhỉnh hơn đoán theo loại vật, và nó kém model viết mẫu khi model đó được xem ảnh vật đứng thẳng có tô sẵn mặt vỡ. Hai bên không cùng điều kiện: mạng nhỏ phải tự tìm mặt vỡ.</p>

{chain_html}
{metric_html}
<h2>Phần 2. Điều chưa kết luận được: câu tả có khớp chỗ vỡ thật không</h2>
<p>Bản trước của trang này kết luận rằng câu mẫu và câu của model gần như không nói đúng chỗ vỡ. Sau khi đọc toàn văn, kết luận đó phải lùi về mức “chưa biết”.</p>
<h3>Phép đo</h3>
<p>Câu có chữ rim, neck, top được coi là nói “vỡ ở trên”; câu có base, bottom, foot là “vỡ ở dưới”. Sau đó xem mảnh được gọi “trên” có thật sự vỡ cao hơn mảnh được gọi “dưới” không, sau khi trừ đi chiều cao vỡ trung bình của loại vật. Kết quả trên bộ thử: câu mẫu {vn(words_all["reference_1"]["separation_beyond_class"])} và {vn(words_all["reference_2"]["separation_beyond_class"])}, model của bài {vn(words_all["paper_model"]["separation_beyond_class"])}, trong khi 0,5 là đoán mò.</p>
<h3>Chỗ hổng của phép đo</h3>
<p>Tác giả không công bố các mảnh 3D họ dùng, chỉ công bố tên file. Trang này coi file tên <code>fractured_11/piece_0.obj</code> là mảnh cùng tên trong bộ Breaking Bad gốc, rồi tính chỗ vỡ thật từ mảnh đó. Toàn văn cho thấy giả định này có thể sai.</p>
<ul>
  <li>Bài viết bộ dữ liệu của họ chỉ gồm những lần vỡ làm hai mảnh. Theo giả định của trang này, chỉ {pct(mapping["from_a_break_into_two"])} số mảnh đến từ lần vỡ làm hai, và {pct(mapping["keeps_under_a_fifth_of_the_object"])} là mảnh vụn giữ chưa tới một phần năm vỏ của vật.</li>
  <li>Câu mẫu viết y như nhau cho mảnh vụn và cho mảnh gần nguyên. Tỉ lệ xếp loại “vỡ ở mép” là {pct(splinters["boundary"])} và {pct(nearly_whole["boundary"])}; tỉ lệ model tự nhận chắc chắn là {pct(splinters["high_confidence"])} và {pct(nearly_whole["high_confidence"])}. Nếu model thật sự được xem một mảnh vụn bé tí, khó mà nó viết giống hệt lúc xem một cái bình chỉ sứt một miếng.</li>
</ul>
<p>Cách giải thích hợp lý nhất: tác giả tự ghép lại thành “phần thân lớn và một mảnh rời” rồi giữ tên file cũ. Khi đó chỗ vỡ thật mà trang này tính là của một mảnh khác.</p>
<p>Có một nhóm ít bị ảnh hưởng: {count(round(mapping["from_a_break_into_two"] * mapping["pieces_with_facts"]))} mảnh đến từ lần vỡ làm hai. Hai mảnh của một lần vỡ như vậy chung một mặt vỡ, nên lấy mảnh nào cũng ra cùng một chỗ vỡ. Trên nhóm này câu mẫu vẫn ra {vn(mapping["two_piece_breaks"]["separation_beyond_class"])} ({count(mapping["two_piece_breaks"]["claims"])} câu). Con số đó chỉ có nghĩa nếu thư mục của tác giả ứng đúng với thư mục cùng tên trong bộ gốc, điều cũng chưa kiểm được.</p>
<div class="takeaway">Muốn trả lời câu này cần các mảnh 3D mà tác giả đã dùng. Bài báo cũng không tự trả lời: không phép đo nào trong bài đối chiếu câu tả với mặt vỡ đã ghi sẵn trong dữ liệu.</div>

{existing_solutions()}

{reviewer_questions(numbers)}

<h2>Đánh giá bài báo</h2>
<h3>Những gì đã được làm sẵn trước khi model chạy</h3>
<ol>
  <li><b>Vết vỡ được chỉ sẵn.</b> Mặt vỡ được tô cam từ thông tin của dữ liệu, và 5 trong 6 camera chĩa thẳng vào tâm mặt vỡ (<a href="#dung-anh">xem code dựng ảnh</a>).</li>
  <li><b>Vật nguyên đặt ngay bên cạnh.</b> Model viết mẫu chỉ việc so hai hình.</li>
  <li><b>Lời dặn ghi sẵn loại vật và định nghĩa hai kiểu vỡ.</b> Model của bài không được cho biết loại vật, nhưng câu mẫu mà nó học theo đã mang thông tin đó (<a href="#prompt-viet-nhan">xem lời dặn</a>).</li>
  <li><b>“Đúng” nghĩa là “giống câu mẫu”.</b> Câu mẫu do cùng loại model viết ra. Hai câu mẫu của cùng một mảnh chỉ thống nhất kiểu vỡ ở {pct(labels["same_type"] / labels["pieces"])} số mảnh.</li>
  <li><b>“Ít lặp lại” được ép lúc dạy</b> bằng một thành phần riêng, rồi được dùng làm bằng chứng chính.</li>
  <li><b>Hình dạng sạch từ mô phỏng.</b> Không có bước chụp hay quét, nên bài chưa nói gì về vật thật.</li>
  <li><b>Bộ thử gồm vật đã gặp lúc dạy</b> (mục 1.1).</li>
</ol>


<div class="takeaway"><b>Nhận định.</b> Bài có một ý đáng làm: model viết mẫu cần vật nguyên, mặt vỡ tô sẵn và tên loại vật, còn model của bài chỉ cần hình dạng của mảnh vỡ, và chưa thấy công cụ sẵn có nào làm trọn việc đó. Bài làm kỹ về kỹ thuật, công khai đủ code, câu mẫu và điểm người chấm để người ngoài kiểm lại được, và tự nêu một số giới hạn. Nhưng bài chưa chứng minh điều kiện nào để ý đó thành giá trị: bộ thử gồm vật đã gặp, chưa ai đo câu tả với mặt vỡ thật, khoảng 4 trên 10 lượt người chấm thấy chỗ vỡ chưa đúng, và chưa thử trên vật thật. Bằng chứng chính của bài là “câu ít lặp lại”, một thứ không đo điều cần đo; điểm giống câu mẫu tính trên cả bộ thử thì gần như không đổi khi chỗ vỡ trong mọi câu bị đổi sang đầu bên kia (mục 1.9), nên nó không chứng minh model tả đúng chỗ vỡ. Bài cũng không so với cách ghép các công cụ sẵn có, và không báo chi phí: một chuỗi hai mạng nhỏ (mục 1.7) đạt điểm máy ngang trên vật đã gặp với thời gian dạy ít hơn khoảng {chain_numbers["training_time_ratio"]} lần, dù câu của nó lặp nhiều và cũng chưa cho thấy bám chỗ vỡ thật.</div>
<p class="cap">Trang này không chứng minh được rằng câu mẫu sai về chỗ vỡ (Phần 2), và chuỗi ghép ở mục 1.7 mới là bản rút gọn, chưa dùng các công cụ sẵn có.</p>

<h3>Cần bổ sung gì để thuyết phục</h3>
<ul>
  <li>Thử trên vật chưa gặp, đúng như bài mô tả.</li>
  <li>Một phép đo đối chiếu câu tả với mặt vỡ ghi sẵn trong dữ liệu.</li>
  <li>So với ba cách rẻ hơn: một câu cố định cho mỗi loại vật; một mạng nhỏ đoán thẳng chỗ vỡ; và chuỗi ghép công cụ sẵn có (tìm mặt vỡ, gọi tên bộ phận, điền câu khuôn).</li>
  <li>Cho người chấm cả câu mẫu và câu của các cách làm khác.</li>
  <li>Thử trên mảnh quét từ vật thật, ví dụ bộ Fantastic Breaks.</li>
  <li>Báo thời gian dạy, thời gian chạy và bộ nhớ cần dùng.</li>
  <li>Công bố các mảnh 3D đã dùng.</li>
</ul>

<h2>Giới hạn</h2>
<ul>
  <li>Không có các mảnh 3D của tác giả. Vì vậy Phần 2 chưa kết luận được, và ảnh ở mục 1.5 có thể khác ảnh tác giả đã dựng.</li>
  <li>Không biết tác giả có xoay vật đứng thẳng trước khi dựng ảnh hay không.</li>
  <li>Bảng câu mẫu công khai chỉ đánh dấu {reviewed["marked"]} trên {count(reviewed["rows"])} dòng là đã có người soát, tất cả thuộc một loại vật và không dòng nào nằm trong bộ thử; bài thì viết mọi câu đã được soát. Không biết bảng công khai là bản trước hay sau khi soát.</li>
  <li>File lời dặn còn hai bản cũ; không biết bản nào đã sinh ra câu mẫu công khai (<a href="#prompt-viet-nhan">xem lời dặn</a>).</li>
  <li>Hỏi thẳng một câu (mục 1.5) khác với viết câu tả tự do.</li>
  <li>Phép đo trên/dưới chỉ có một trục. Chiều “trên” của dữ liệu chưa được kiểm cho loại đồ chơi (ToyFigure); bỏ loại này thì kết quả gần như không đổi.</li>
  <li>Khoảng dao động 95% được tính bằng cách lấy mẫu lại theo vật. Độ nghiêng của model viết mẫu bị làm tròn theo bước 0,125 vì model chạy ở độ chính xác thấp.</li>
  <li>Hai dòng ghi “bản soát code chạy” ở mục 1.4 lấy từ báo cáo soát code, chưa được chạy lại.</li>
  <li>Chi phí của model của bài ở mục 1.7 là ước tính: đo thời gian mỗi bước bằng code của tác giả trên một GPU khác GPU của họ, với đầu vào ngẫu nhiên, rồi nhân lên. Mỗi bên chỉ đo một lần.</li>
  <li>Bảng công cụ sẵn có là kết quả tìm nhanh, chỉ đọc phần tóm tắt của các bài; có thể còn sót công cụ làm được nhiều hơn.</li>
</ul>

<h2>Câu hỏi về các file công khai</h2>
<ol>
  <li>Các mảnh 3D tác giả dùng được tạo ra thế nào từ bộ Breaking Bad gốc?</li>
  <li>Vì sao bộ thử công khai gồm vật có mảnh ở ngoài, trong khi bài viết chia theo vật gốc?</li>
  <li>Vật có được xoay đứng thẳng trước khi dựng ảnh cho model viết mẫu không?</li>
  <li>Form chấm điểm có nút 0–1 không?</li>
  <li>Bảng câu mẫu công khai đã là bản được người soát chưa?</li>
</ol>
{quoted_prompts_and_code(HERE)}

<p class="cap">Dữ liệu: bộ Breaking Bad (everyday) và repo NoodleGodz/Curvebased_Captioning, commit f9ca4d1. Số của trang này đọc từ thư mục <code>results/</code> của <a href="https://github.com/loveless2001/fracture-caption-paper-check">repo kèm theo</a> và hai bảng công khai của tác giả; số ghi là của bài báo được chép từ Bảng 2, Bảng 5 và các mục 4.1, 4.3, 5.6 của bài.</p>
</main>
</body>
</html>
"""
    out = HERE / "docs/summary-of-fracture-caption-check.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(out, f"{len(page) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
