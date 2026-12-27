"""Two sections of the HTML summary: the slot-filling pipeline, and what the paper's metrics can and cannot tell apart,
with example sentences and their scores.

Result files read:
- results/slot-filled-caption-pipeline.json, ...-on-unseen-objects.json   (the pipeline's sentences and scores)
- results/paper-model-captions-with-location-words-swapped.json             (the paper model's captions with the break moved)
- results/baseline-against-paper-model.json                                 (one fixed sentence per object class)
- results/location-claims-against-true-fracture-surface.json                (do upper / lower words follow the true break height)
"""

import html
import json
from collections import Counter
from pathlib import Path

import numpy as np

from fracture_baseline_lib.caption_scoring_with_paper_metrics import paired_difference
from fracture_baseline_lib.caption_table_and_split import load_reference_captions
from fracture_baseline_lib.html_summary_page_parts import SCALE, bar_row, count, vn
from fracture_baseline_lib.upper_lower_separation_measure import height_claim

EXAMPLE_STYLE = """
  .examples td:first-child { white-space: nowrap; color: var(--ink-2); }
  .examples tr.piece td { border-bottom: none; padding-top: 14px; font-weight: 600; color: var(--ink); }
  .examples mark { background: none; color: inherit; font-weight: 700; text-decoration: underline; text-decoration-thickness: 2px; text-underline-offset: 3px; }
"""
EXAMPLE_CLASSES = 3          # one example piece from each of the classes with the most test pieces


def scores_by_path(result: dict, name: str) -> dict:
    per_piece = result["scores"]["per_piece"][name]
    return {p: (per_piece["cider_r"][i], per_piece["ref_text"][i]) for i, p in enumerate(result["scores"]["paths"])}


def slot_pipeline_and_metric_sections(here: Path) -> tuple[str, dict, str]:
    """-> (the HTML of both sections, ready-to-print numbers that other parts of the page quote,
    the HTML of the head-to-head chart shown at the top of the page)."""
    load = lambda name: json.loads((here / "results" / name).read_text())   # noqa: E731
    seen, unseen = load("slot-filled-caption-pipeline.json"), load("slot-filled-caption-pipeline-on-unseen-objects.json")
    swap, baseline = load("paper-model-captions-with-location-words-swapped.json"), load("baseline-against-paper-model.json")
    claim_tables = load("location-claims-against-true-fracture-surface.json")["test"]
    claims, same_pieces = claim_tables["all | all words"], claim_tables["where_paper_model_claims | all words"]

    def pipeline_row(label: str, run: dict, name: str, claim_key: str) -> str:
        scores, follows = run["scores"]["sets"][name], claims[claim_key]
        low, high = follows["separation_beyond_class_95"]
        return (f'<tr><td>{label}</td><td class="n">{vn(scores["cider_r"], 3)}</td><td class="n">{vn(scores["ref_text"], 3)}</td>'
                f'<td class="n">{vn(100 * scores["captions_that_occur_once"], 1)}%</td>'
                f'<td class="n">{count(run["different_contents"][name]) if name in run["different_contents"] else "–"}</td>'
                f'<td class="n">{vn(follows["separation_beyond_class"])} <small>[{vn(low)}–{vn(high)}]</small></td></tr>')

    rows = [pipeline_row("<b>Model của bài</b> <small>(cột cuối chịu giả định ở Phần 2)</small>", seen, "paper_model", "paper_model"),
            pipeline_row("Ghép ô, bộ phận theo hình dạng, vật đã gặp", seen, "slots_geometry", "slots_geometry"),
            pipeline_row("Ghép ô, bộ phận theo hình dạng, vật chưa gặp", unseen, "slots_geometry", "slots_geometry_unseen_objects"),
            pipeline_row("Như trên, mọi câu phải nói trên hoặc dưới, vật đã gặp", seen, "slots_geometry_every_piece_claims", "slots_geometry_every_piece_claims"),
            pipeline_row("Như trên, mọi câu phải nói trên hoặc dưới, vật chưa gặp", unseen, "slots_geometry_every_piece_claims",
                         "slots_geometry_every_piece_claims_unseen_objects"),
            pipeline_row("Ghép ô, bộ phận học từ câu mẫu, vật đã gặp", seen, "slots_labels", "slots_labels"),
            pipeline_row("Ghép ô, bộ phận học từ câu mẫu, vật chưa gặp", unseen, "slots_labels", "slots_labels_unseen_objects")]
    geometry, n_test = unseen["scores"]["sets"]["slots_geometry"], unseen["scores"]["n_test_pieces"]

    # the paper model's captions with the break moved to the other end of the object
    paths = swap["scores"]["paths"]
    original, swapped = swap["caption_sets"]["paper_model"], swap["caption_sets"]["paper_model_location_swapped"]
    changed = np.array([original[p] != swapped[p] for p in paths])
    per_piece = swap["scores"]["per_piece"]
    drop = {m: paired_difference(np.array(per_piece["paper_model_location_swapped"][m])[changed], np.array(per_piece["paper_model"][m])[changed])
            for m in ("cider_r", "ref_text")}
    not_lower = float((np.array(per_piece["paper_model_location_swapped"]["ref_text"])[changed]
                       >= np.array(per_piece["paper_model"]["ref_text"])[changed]).mean())
    # does the model's upper / lower word agree with the references, and what does the swap do in each case
    pieces = load_reference_captions(here / "data")
    model = [height_claim(original[p], "all") for p in paths]
    refs = [[height_claim(c, "all") for c in pieces[p]["captions"]] for p in paths]

    def agree(first: list, second: list) -> tuple[float, float]:
        """-> (share of pieces where both make a claim and it is the same, the share expected if the two were unrelated)."""
        pairs = [(a, b) for a, b in zip(first, second) if a and b]
        up_a, up_b = (np.mean([pair[k] == "upper" for pair in pairs]) for k in (0, 1))
        return float(np.mean([a == b for a, b in pairs])), float(up_a * up_b + (1 - up_a) * (1 - up_b))

    with_reference = [agree(model, [r[k] for r in refs]) for k in (0, 1)]
    between_references = agree([r[0] for r in refs], [r[1] for r in refs])
    agreement = {"model_reference": sorted(x[0] for x in with_reference), "model_reference_if_unrelated": float(np.mean([x[1] for x in with_reference])),
                 "references": between_references[0], "references_if_unrelated": between_references[1]}
    kind = np.array(["" if not (m and r[0] and r[1]) else "both_agree" if r[0] == m == r[1] else "both_disagree" if m not in r else "split"
                     for m, r in zip(model, refs)])
    change = {m: np.array(per_piece["paper_model_location_swapped"][m]) - np.array(per_piece["paper_model"][m]) for m in ("cider_r", "ref_text")}
    groups = {name: {"n": int((kind == name).sum()), **{m: float(change[m][kind == name].mean()) for m in change}}
              for name in ("both_agree", "both_disagree")}
    fixed = baseline["scores"]["sets"]["true_class"]
    paper_scores = baseline["scores"]["sets"]["paper_model"]

    # example pieces: the first caption that the swap changes, in file order, of the classes with the most test pieces
    tables = {"Model của bài": (original, scores_by_path(swap, "paper_model")),
              "Model của bài, đổi chỗ vỡ": (swapped, scores_by_path(swap, "paper_model_location_swapped")),
              "Câu cố định của loại vật": (baseline["caption_sets"]["true_class"], scores_by_path(baseline, "true_class")),
              "Ghép ô, vật chưa gặp": (unseen["caption_sets"]["slots_geometry_unseen_objects"], scores_by_path(unseen, "slots_geometry"))}
    usable = [p for i, p in enumerate(paths) if changed[i] and all(p in captions for captions, _ in tables.values())]
    classes = [name for name, _ in Counter(p.split("/")[2] for p in paths).most_common(EXAMPLE_CLASSES)]
    example_rows = []
    for name in classes:
        path = next(p for p in usable if p.split("/")[2] == name)
        references = baseline["references"][path]
        example_rows.append(f'<tr class="piece"><td colspan="4">Mảnh {html.escape("/".join(path.split("/")[2:]))}</td></tr>')
        example_rows += [f'<tr><td>Câu mẫu {i + 1}</td><td>{html.escape(text)}</td><td class="n">–</td><td class="n">–</td></tr>'
                         for i, text in enumerate(references)]
        for label, (captions, scores) in tables.items():
            text = html.escape(captions[path])
            if label.endswith("đổi chỗ vỡ"):               # mark the words that the swap changed
                text = " ".join(f"<mark>{b}</mark>" if a != b else b for a, b in zip(html.escape(original[path]).split(" "), text.split(" ")))
            example_rows.append(f'<tr><td>{label}</td><td>{text}</td><td class="n">{vn(scores[path][0], 2)}</td><td class="n">{vn(scores[path][1], 3)}</td></tr>')

    numbers = {"swap_changed": count(int(changed.sum())), "swap_ref_text_drop": vn(-drop["ref_text"]["mean"], 3),
               "fixed_cider": vn(fixed["cider_r"], 2), "paper_cider": vn(paper_scores["cider_r"], 2),
               "slots_unique": vn(100 * geometry["captions_that_occur_once"], 0), "slots_contents": count(unseen["different_contents"]["slots_geometry"]),
               "model_reference_agree": "–".join(vn(100 * x, 0) for x in agreement["model_reference"]),
               "model_reference_if_unrelated": vn(100 * agreement["model_reference_if_unrelated"], 0)}
    page = f"""<h3 id="ghep-o">1.8. Một pipeline độc lập: ghép câu theo ô</h3>
<p>Mục 1.7 chọn nguyên câu mẫu nên câu lặp nhiều. Ở đây câu được <b>ghép</b> từ bốn ô, không chép câu nào: loại vật, bộ phận bị vỡ, mặt vỡ lớn hay nhỏ, mặt vỡ phẳng hay gồ ghề. Mạng tìm mặt vỡ quyết định nội dung từng ô; từ ngữ lấy từ câu mẫu của tập dạy (ví dụ với bình là neck, shoulder, body, base); tám khung câu do trang này tự viết và được bốc ngẫu nhiên. Ví dụ: “{html.escape(next(iter(unseen["caption_sets"]["slots_geometry_unseen_objects"].values())))}”</p>
<div class="card scroll">
<table>
  <tr><th>Cách viết câu, {count(n_test)} mảnh thử</th><th class="n">Trùng chữ<br>với câu mẫu<br><small>CIDEr-R</small></th><th class="n">Giống nghĩa<br>câu mẫu<br><small>Ref-Text</small></th><th class="n">Câu<br>không lặp</th><th class="n">Nội dung<br>khác nhau</th><th class="n">Từ trên/dưới<br>khớp độ cao vỡ thật<br><small>0,5 = đoán mò</small></th></tr>
  {"".join(rows)}
</table>
</div>
<ul>
  <li><b>Câu không lặp là thứ rẻ.</b> Chỉ nhờ ghép ô và bốc ngẫu nhiên khung câu, {numbers["slots_unique"]}% câu của bản theo hình dạng (vật chưa gặp) đã không lặp. Nhưng nội dung thật sự khác nhau chỉ có {numbers["slots_contents"]} bộ trên {count(n_test)} mảnh: phần lớn sự đa dạng nằm ở chữ.</li>
  <li><b>Câu ghép bám chỗ vỡ thật</b> của mảnh nó nhận, kể cả trên vật chưa gặp. Hai dòng “theo hình dạng” chỉ tính các câu có từ trên/dưới, tức khoảng một nửa số mảnh, là những mảnh mà mạng đoán là vỡ cao nhất và thấp nhất trong loại vật của nó. Hai dòng “mọi câu phải nói trên hoặc dưới” bỏ lựa chọn “ở giữa” và tính trên cả {count(n_test)} mảnh: mức bám còn {vn(claims["slots_geometry_every_piece_claims"]["separation_beyond_class"])} trên vật đã gặp và {vn(claims["slots_geometry_every_piece_claims_unseen_objects"]["separation_beyond_class"])} trên vật chưa gặp. Mạng ở mục 1.6, khi cũng bị buộc nói trên hoặc dưới và chấm bằng phép đo của cột này, được {vn(claims["network_taught_true_location"]["separation_beyond_class"])} và {vn(claims["network_taught_true_location_unseen_objects"]["separation_beyond_class"])}; con số 0,73 ghi ở mục 1.6 là của một phép đo khác. Mạng được dạy thẳng độ cao chỗ vỡ từ dữ liệu, nên đây là kết quả của việc học có đáp án.</li>
  <li><b>So trên đúng cùng những mảnh thì kết quả không đổi.</b> Model của bài tự chọn câu nào có từ trên/dưới, nên các dòng trong bảng không tính trên cùng một tập mảnh. Chỉ lấy {count(same_pieces["paper_model"]["claims"])} mảnh mà câu của model của bài có nói trên hoặc dưới: model của bài {vn(same_pieces["paper_model"]["separation_beyond_class"])}, bản “mọi câu phải nói trên hoặc dưới” {vn(same_pieces["slots_geometry_every_piece_claims"]["separation_beyond_class"])} trên vật đã gặp và {vn(same_pieces["slots_geometry_every_piece_claims_unseen_objects"]["separation_beyond_class"])} trên vật chưa gặp. Con số của model của bài vẫn chịu giả định ở Phần 2.</li>
  <li><b>Đổi nguồn của ô bộ phận sang “học từ câu mẫu” thì mức bám tụt hẳn</b>, còn yếu trên vật đã gặp và về mức đoán mò trên vật chưa gặp. Cùng mạng, cùng các ô còn lại, chỉ khác ở chỗ từ bộ phận do một bộ phân loại học từ câu mẫu chọn. Kết quả này chịu cùng giả định chưa kiểm được ở Phần 2.</li>
  <li><b>Điểm giống câu mẫu thấp hơn model của bài</b>, vì câu ghép không bắt chước giọng của câu mẫu.</li>
</ul>
<p class="cap">Ô bộ phận chỉ dựa vào độ cao chỗ vỡ, nên chưa nói được quai hay vòi, và kém nghĩa với đĩa hay đồ chơi. Khung câu tiếng Anh viết tay, chưa có người chấm độ tự nhiên. Mỗi kiểu chia chỉ chạy một lần. Dòng “mặt vỡ thật” không đưa vào bảng vì khi đó từ ngữ sinh ra từ chính con số dùng để chấm.</p>

<h3 id="diem-va-cho-vo">1.9. Điểm của bài nói được gì về chỗ vỡ</h3>
<p>Phép thử: lấy câu của chính model của bài, đổi chỗ vỡ sang đầu bên kia (rim thành base, bottom thành top), giữ nguyên mọi chữ khác, rồi chấm lại bằng code của tác giả.</p>
<ul>
  <li><b>Điểm tổng gần như y nguyên.</b> Trong {numbers["swap_changed"]} câu có đổi, điểm giống nghĩa câu mẫu chỉ giảm {numbers["swap_ref_text_drop"]} (khoảng 95% từ {vn(-drop["ref_text"]["high"], 3)} tới {vn(-drop["ref_text"]["low"], 3)}), điểm trùng chữ giảm {vn(-drop["cider_r"]["mean"], 3)}. {vn(100 * not_lower, 0)}% số câu sau khi đổi có điểm giống nghĩa bằng hoặc cao hơn trước.</li>
  <li><b>Lý do không phải là thước hoàn toàn mù.</b> Ở {count(groups["both_agree"]["n"])} câu mà cả hai câu mẫu cùng nói trên/dưới như model, đổi chỗ vỡ làm điểm trùng chữ giảm {vn(-groups["both_agree"]["cider_r"], 2)} và điểm giống nghĩa giảm {vn(-groups["both_agree"]["ref_text"], 3)}. Ở {count(groups["both_disagree"]["n"])} câu mà cả hai câu mẫu nói ngược model, đổi lại làm điểm tăng ({vn(groups["both_disagree"]["cider_r"], 2, True)} và {vn(groups["both_disagree"]["ref_text"], 3, True)}). Thước trùng chữ nhận ra chỗ vỡ khi câu mẫu nhất quán; thước giống nghĩa thì gần như không.</li>
  <li><b>Lý do là model và câu mẫu ít khi khớp nhau về chỗ vỡ.</b> Từ trên/dưới của model trùng với câu mẫu ở {vn(100 * agreement["model_reference"][0], 0)}–{vn(100 * agreement["model_reference"][1], 0)}% số câu, trong khi hai bên nói độc lập với nhau cũng đã trùng khoảng {vn(100 * agreement["model_reference_if_unrelated"], 0)}%. Hai câu mẫu của cùng một mảnh cũng chỉ trùng nhau {vn(100 * agreement["references"], 0)}% (độc lập: {vn(100 * agreement["references_if_unrelated"], 0)}%). Vì vậy đổi chỗ vỡ thì được ở mảnh này, mất ở mảnh kia.</li>
</ul>
<p>Hai thước còn lại: một câu cố định cho mỗi loại vật thắng model của bài về điểm trùng chữ ({numbers["fixed_cider"]} so với {numbers["paper_cider"]}, mục 1.4), dù nó chỉ được biết loại vật; và “câu ít lặp” đạt được bằng cách đổi chữ (mục 1.8).</p>
<div class="card scroll">
<table class="examples">
  <tr><th>Ai viết</th><th>Câu</th><th class="n">Trùng chữ</th><th class="n">Giống nghĩa</th></tr>
  {"".join(example_rows)}
</table>
</div>
<p class="cap">Mẫu câu được lấy theo quy tắc cố định, không chọn theo điểm: với {EXAMPLE_CLASSES} loại vật có nhiều mảnh thử nhất, lấy mảnh đầu tiên theo thứ tự tên file mà phép đổi chỗ vỡ có làm thay đổi câu và trang này có dữ liệu 3D. Chữ gạch chân là chữ đã bị đổi. Điểm của từng câu do code của tác giả tính, so với hai câu mẫu của mảnh đó.</p>
<div class="takeaway">Điểm tổng của bài sẽ gần như y nguyên nếu model nói ngược chỗ vỡ ở mọi câu. Con số đó vì vậy không phải bằng chứng rằng model tả đúng chỗ vỡ, kể cả khi lấy câu mẫu làm chuẩn. Còn câu mẫu có khớp mặt vỡ thật hay không thì vẫn là câu hỏi chưa trả lời được ở Phần 2. Dữ liệu gốc ghi sẵn mặt nào là mặt vỡ, nhưng không phép đo nào trong bài dùng tới nó.</div>
"""
    # the head-to-head at the top of the page: the same test pieces for every row
    def same_row(label: str, key: str, second: bool) -> str:
        return bar_row(label, same_pieces[key]["separation_beyond_class"], same_pieces[key]["separation_beyond_class_95"], second_series=second)

    forced_seen, forced_unseen = (run["scores"]["sets"]["slots_geometry_every_piece_claims"] for run in (seen, unseen))
    paper_set = seen["scores"]["sets"]["paper_model"]
    head_to_head = f"""<div class="card chart">
  <h3>So trực tiếp trên bộ thử: câu tả có nói đúng chỗ vỡ cao hay thấp không</h3>
  <div class="legend"><span style="--c:var(--series-1)">Model của bài (7 tỉ tham số)</span><span style="--c:var(--series-2)">Cách rẻ của trang này: mạng nhỏ tìm mặt vỡ rồi ghép câu (<a href="#ghep-o">mục 1.8</a>)</span><span class="mark">khoảng dao động 95%</span></div>
  {same_row("Model của bài", "paper_model", False)}
  {same_row("Cách rẻ, vật đã gặp lúc dạy", "slots_geometry_every_piece_claims", True)}
  {same_row("Cách rẻ, vật chưa gặp", "slots_geometry_every_piece_claims_unseen_objects", True)}
  {SCALE}
  <p class="cap">Cùng {count(same_pieces["paper_model"]["claims"])} mảnh thử cho cả ba dòng: những mảnh mà câu của model của bài có nói trên hoặc dưới. Con số là khả năng một mảnh được tả là vỡ ở trên thật sự vỡ cao hơn một mảnh được tả là vỡ ở dưới, sau khi đã trừ phần biết được nhờ loại vật. Đáp án là mặt vỡ ghi sẵn trong dữ liệu gốc.</p>
  <p class="cap">Ba điều cần biết khi đọc biểu đồ. Con số của model của bài dựa vào một giả định chưa kiểm được (Phần 2); con số của cách rẻ thì không. Mạng nhỏ được dạy thẳng chỗ vỡ từ dữ liệu, còn model của bài chỉ được dạy bằng câu mẫu. Biểu đồ chỉ đo một việc là trên hay dưới: theo thước của chính bài báo thì model của bài cao hơn (trùng chữ {vn(paper_set["cider_r"], 2)} so với {vn(forced_seen["cider_r"], 2)} và {vn(forced_unseen["cider_r"], 2)}; giống nghĩa {vn(paper_set["ref_text"], 2)} so với {vn(forced_seen["ref_text"], 2)} và {vn(forced_unseen["ref_text"], 2)}), và <a href="#diem-va-cho-vo">mục 1.9</a> giải thích vì sao thước đó không cho biết câu tả đúng chỗ vỡ hay không.</p>
</div>
"""
    return page, numbers, head_to_head
