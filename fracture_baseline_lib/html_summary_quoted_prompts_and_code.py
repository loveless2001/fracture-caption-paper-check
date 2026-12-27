"""The appendix of the HTML summary page: the prompts and the pieces of code the check rests on, quoted word for word.

Nothing is retyped here. The paper's two prompts are read out of its caption script as Python
strings, the question to the teacher comes from the saved answers file (the text that was sent),
and every code excerpt is cut from the file it lives in by its first and last line.
"""

import ast
import html
import json
import textwrap
from pathlib import Path

PAPER = "data/paper-repo-files-at-commit-f9ca4d1"

QUOTE_STYLE = """
  .quote { margin: 14px 0; }
  .quote .src { font-size: 0.82rem; color: var(--ink-2); margin-bottom: 4px; overflow-wrap: anywhere; }
  .quote pre { margin: 0; padding: 10px 12px; border: 1px solid var(--border); border-left: 3px solid var(--axis); border-radius: 8px;
               background: var(--surface); font: 0.82rem/1.5 ui-monospace, "Cascadia Mono", Menlo, Consolas, monospace;
               white-space: pre-wrap; overflow-wrap: anywhere; max-height: 420px; overflow-y: auto; }
  .quote.whole pre { max-height: none; }
  .quote.theirs pre { border-left-color: var(--series-1); }
  .quote.ours pre { border-left-color: var(--series-2); }
  a { color: var(--series-1); }
"""


def cut(path: Path, first: str, last: str) -> str:
    """The lines of a file from the first one containing `first` to the next one containing `last`, left margin removed."""
    lines = path.read_text(encoding="utf-8").split("\n")
    start = next(i for i, line in enumerate(lines) if first in line)
    stop = next(i for i in range(start, len(lines)) if last in lines[i])
    return textwrap.dedent("\n".join(lines[start:stop + 1]))


def string_assigned_to(path: Path, name: str) -> str:
    """The value of the last `name = "..."` at the top of a Python file, without running the file."""
    values = [node.value for node in ast.parse(path.read_text(encoding="utf-8")).body
              if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name]
    return ast.literal_eval(values[-1])


def block(source: str, text: str, theirs: bool, whole: bool = False) -> str:
    """One quoted piece; `whole` shows all of it instead of a scrolling box."""
    return (f'<div class="quote {"theirs" if theirs else "ours"}{" whole" if whole else ""}"><div class="src">{html.escape(source)}</div>'
            f'<pre>{html.escape(text.strip(chr(10)))}</pre></div>')


def quoted_prompts_and_code(here: Path) -> str:
    """The whole appendix section as HTML."""
    paper, lib = here / PAPER, here / "fracture_baseline_lib"
    caption_script, render_script = paper / "caption_fractures.py", paper / "render_multiview.py"
    ask_script = here / "run-teacher-vlm-fracture-location-test-on-modal.py"
    network_script = here / "run-fracture-location-network-on-modal.py"
    label_prompt = string_assigned_to(caption_script, "USER_PROMPT_TEMPLATE").replace("{{", "{").replace("}}", "}")
    questions = {run["condition"]["placement"]: run["question"]
                 for run in json.loads((here / "results/teacher-fracture-location-answers.json").read_text())["runs"]}
    theirs, ours = f"Repo của bài báo, commit f9ca4d1 · {{}}", "Project này · {}"
    return "\n".join([
        '<h2 id="trich-dan">Phụ lục: lời dặn (prompt) và code đã dùng</h2>',
        '<p>Mọi đoạn dưới đây được trích nguyên văn từ file. Viền xanh là của repo bài báo, viền cam là của trang kiểm tra này.</p>',

        '<h3 id="prompt-viet-nhan">Lời dặn của bài báo cho model viết mẫu</h3>',
        '<p>Đây là thứ model viết mẫu nhận kèm 6 ảnh ghép khi viết câu mẫu. Lời dặn cho biết loại vật, nói sẵn bên phải là phần thân lớn còn lại, định nghĩa hai loại vỡ, và yêu cầu tả vị trí theo bộ phận của vật với các ví dụ như “at the base”, “on the rim”. File còn hai bản lời dặn cũ đã bị tắt; không biết bản nào đã sinh ra câu mẫu công khai.</p>',
        block(theirs.format("scripts/caption_fractures.py, SYSTEM_PROMPT"), string_assigned_to(caption_script, "SYSTEM_PROMPT"), True),
        block(theirs.format("scripts/caption_fractures.py, USER_PROMPT_TEMPLATE"), label_prompt, True, whole=True),

        '<h3 id="dung-anh">Cách bài báo dựng ảnh cho model viết mẫu</h3>',
        '<p>Màu cam lấy từ thông tin mặt vỡ ghi sẵn trong dữ liệu. Ảnh đầu nhìn cả vật; các ảnh còn lại đặt camera trên nửa cầu quanh pháp tuyến mặt vỡ và ngắm vào tâm mặt vỡ. Hàm <code>look_at</code> lấy trục y làm chiều “trên”. Trước khi đưa cho model, mỗi ảnh ghép bị thu về 560×280.</p>',
        block(theirs.format("tools/render_views/render_multiview.py, bảng màu"), cut(render_script, "NORMAL_COLOUR   =", "BASE_COLOUR     ="), True),
        block(theirs.format("tools/render_views/render_multiview.py, render_pair"), cut(render_script, "# ── Build camera list", "cameras.append((f\"frac{i:02d}\""), True),
        block(theirs.format("tools/render_views/render_multiview.py, look_at"), cut(render_script, "def look_at(", "return M"), True),
        block(theirs.format("scripts/caption_fractures.py, load_and_resize"), cut(caption_script, "def load_and_resize(", "return img.resize("), True),

        '<h3 id="cau-hoi-teacher">Câu hỏi trang này gửi cho model viết mẫu</h3>',
        '<p>Cùng model Qwen2.5-VL-7B-Instruct, cùng kiểu ảnh, nhưng chỉ hỏi một điều và bắt trả lời một từ. Bản thứ hai dùng cho ảnh đối chứng nhìn ngang.</p>',
        block(ours.format("câu hỏi kèm 6 ảnh theo kiểu của bài báo"), questions["as_stored"], False),
        block(ours.format("câu hỏi kèm 1 ảnh đối chứng nhìn ngang"), questions["side_view"], False),
        '<p>Câu trả lời lấy theo cách chọn chắc nhất, không lấy mẫu. Độ nghiêng về UPPER là hiệu giữa điểm của chữ UPPER và chữ LOWER ở bước sinh đầu tiên.</p>',
        block(ours.format(ask_script.name + ", ask_teacher"), cut(ask_script, "upper_token, lower_token =", "assert upper_token != lower_token") + "\n...\n"
              + cut(ask_script, "messages = [{\"role\": \"user\"", "lean[piece[\"path\"]] ="), False),

        '<h3 id="mat-vo-that">Mặt vỡ thật lấy từ đâu</h3>',
        '<p>Trong bộ Breaking Bad, vật nguyên là một khối gồm nhiều ô nhỏ, vách giữa hai ô là hai mặt trùng nhau. Mặt không có mặt trùng nằm ở vỏ ngoài. Mặt có mặt trùng thuộc mảnh khác là mặt vỡ.</p>',
        block(ours.format("fracture_baseline_lib/fracture_surface_facts_from_compressed_mesh.py"),
              cut(lib / "fracture_surface_facts_from_compressed_mesh.py", "partner = coincident_partner(", "partner = coincident_partner(") + "\n"
              + cut(lib / "fracture_surface_facts_from_compressed_mesh.py", "outside = partner < 0", "outside = partner < 0") + "\n...\n"
              + cut(lib / "fracture_surface_facts_from_compressed_mesh.py", "piece_of_cell = np.load(", "broken = ~outside"), False),

        '<h3 id="thuoc-do">Thước đo</h3>',
        '<p>Danh sách từ được chốt trước khi chấm bất kỳ bộ câu tả nào trên bộ thử. Câu dùng cả từ “trên” lẫn từ “dưới” thì không tính.</p>',
        block(ours.format("fracture_baseline_lib/upper_lower_separation_measure.py, danh sách từ"), cut(lib / "upper_lower_separation_measure.py", "WORDS = {", "return \"upper\" if upper"), False),
        block(ours.format("fracture_baseline_lib/upper_lower_separation_measure.py"), cut(lib / "upper_lower_separation_measure.py", "def separation(", "rankdata(values)"), False),

        '<h3 id="network-nho">Mạng nhỏ</h3>',
        '<p>Đầu vào là 1.024 điểm trên bề mặt mảnh, mỗi điểm 6 số (vị trí và pháp tuyến). Mạng không được thấy cờ “điểm này nằm trên mặt vỡ”; đó là thứ nó phải đoán. Vật được chia nhóm để mỗi mảnh thử do một mạng chưa gặp vật đó dự đoán.</p>',
        block(ours.format("fracture_baseline_lib/small_point_network_for_fracture_location.py"),
              cut(lib / "small_point_network_for_fracture_location.py", "class FractureLocationNetwork", "return self.point_out(") + "\n...\n"
              + cut(lib / "small_point_network_for_fracture_location.py", "losses = (nn.functional", "loss = losses[0]"), False),
        block(ours.format(network_script.name + ", train_and_measure"),
              cut(network_script, "objects = sorted({base_object", "group = np.array(") + "\n...\n" + cut(network_script, "for held in range(", "rows = np.flatnonzero("), False),
    ])
