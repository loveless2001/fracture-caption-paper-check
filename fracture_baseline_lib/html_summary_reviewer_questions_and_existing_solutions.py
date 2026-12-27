"""Two sections of the HTML summary page: what existing tools already do, and seven reviewer questions.

Each question is answered three ways: the strongest case FOR the paper, where that case does not
hold yet, and what the authors would need to answer. The numbers come in from the page builder
(`n`), so nothing is retyped here. The table of existing tools comes from a quick web search on
2026-12-27 (eight searches, abstracts and summaries only); the page says so.
"""

QUESTION_STYLE = """
  .q h3 { margin-top: 0; }
  .q p { margin: 6px 0; }
  .q .tag { display: block; color: var(--ink-2); font-size: 0.82rem; font-weight: 600; letter-spacing: 0.02em; text-transform: uppercase; }
"""

# name, address, year: the papers named in the table of existing tools
SOURCES = {
    "Jigsaw": ("https://arxiv.org/abs/2305.17975", 2023), "GARF": ("https://arxiv.org/abs/2504.05400", 2025),
    "Find3D": ("https://arxiv.org/abs/2411.13550", 2025), "SAMPart3D": ("https://arxiv.org/abs/2411.07184", 2024),
    "PartField": ("https://arxiv.org/abs/2504.11451", 2025), "PointAD": ("https://arxiv.org/abs/2410.00320", 2024),
    "PLANE": ("https://arxiv.org/abs/2502.11307", 2025), "Fantastic Breaks": ("https://arxiv.org/abs/2303.14152", 2023),
    "VaseVQA-3D": ("https://arxiv.org/abs/2510.04479", 2025),
}


def link(name: str) -> str:
    address, year = SOURCES[name]
    return f'<a href="{address}" target="_blank" rel="noopener">{name}</a> ({year})'


def existing_solutions() -> str:
    """The section that sets the paper next to tools that already exist."""
    rows = [
        ("Tìm mặt vỡ trên một mảnh", f"{link('Jigsaw')}, {link('GARF')}",
         "Jigsaw có một bước tách mặt vỡ khỏi mặt nguyên, làm trên chính bộ Breaking Bad. GARF học việc này trên 1,9 triệu mảnh rồi thử trên mảnh quét từ vật thật.",
         "Cho ra điểm nào thuộc mặt vỡ, không cho ra chữ."),
        ("Gọi tên bộ phận của vật", f"{link('Find3D')}; {link('SAMPart3D')}, {link('PartField')}",
         "Find3D tìm bộ phận theo tên gõ vào, ví dụ “handle”, trên vật bất kỳ. Hai công cụ sau chia vật thành bộ phận nhưng không đặt tên.",
         "Làm trên vật nguyên. Chưa thấy ai thử trên mảnh vỡ."),
        ("Viết câu tả một vật 3D", "Cap3D, PointLLM, LLaVA-3D",
         "Tả loại vật và hình dáng chung.", "Bài báo đã so với hai trong số này: chúng tả vật, ít nói tới vết vỡ."),
        ("Tìm chỗ bất thường trên vật 3D", f"{link('PointAD')}, {link('PLANE')}",
         "Chỉ ra vùng lỗi trên sản phẩm công nghiệp, kể cả với loại vật chưa gặp.",
         "Không viết câu tả. Chưa thấy ai thử trên vật vỡ."),
        ("Dữ liệu về vật vỡ thật", f"{link('Fantastic Breaks')}, Fractura (trong bài GARF)",
         "Vật vỡ thật được quét 3D. Fantastic Breaks kèm vật nguyên và đường viền chỗ vỡ do người đánh dấu.", "Không có câu tả."),
        ("Hỏi đáp về hiện vật 3D", link("VaseVQA-3D"),
         "Bộ câu hỏi thử model trên bình gốm Hy Lạp cổ.", "Hỏi về kiểu dáng và niên đại, không hỏi về hư hại."),
    ]
    body = "".join(f"<tr><td>{job}</td><td>{tools}</td><td>{does}</td><td>{lacks}</td></tr>" for job, tools, does, lacks in rows)
    return f"""<h2 id="san-co">Những thứ đã có sẵn làm được tới đâu</h2>
<p>Trước khi hỏi bài báo hơn kém ra sao, cần biết ngoài kia đã có gì cho cùng yêu cầu: nhận một mảnh vỡ, trả ra một câu tả chỗ vỡ.</p>
<div class="card scroll">
<table>
  <tr><th>Việc</th><th>Công cụ đã có</th><th>Làm được gì</th><th>Còn thiếu so với yêu cầu của bài</th></tr>
  {body}
</table>
</div>
<p><b>Chưa tìm thấy công cụ có sẵn nào làm trọn yêu cầu đó.</b> Ở điểm này bài báo đúng là làm một việc chưa ai làm.</p>
<p>Nhưng hai phần khó nhất đã có lời giải riêng: tìm mặt vỡ, và gọi tên bộ phận. Ghép hai thứ đó rồi điền vào một câu khuôn, kiểu “vỡ ở [bộ phận] của [loại vật]”, là cách hiển nhiên để đem ra so. Bài không so với cách này. Trang này đã chạy thử một bản rút gọn ở <a href="#chuoi-ghep">mục 1.7</a>: mạng tự dạy thay cho công cụ tìm mặt vỡ, và chọn câu mẫu thay cho bước gọi tên bộ phận. Chuỗi dùng đúng các công cụ trong bảng thì chưa chạy.</p>
<p class="cap">Bảng trên là kết quả tìm nhanh ngày 27/12/2026, chỉ đọc phần tóm tắt của các bài. Mô tả “làm được gì” là lời của chính tác giả các bài đó, chưa được kiểm lại, và đây không phải một cuộc rà soát đầy đủ.</p>"""


def question(number: int, title: str, case_for: str, not_yet: str, ask: str) -> str:
    return (f'<div class="card q"><h3>{number}. {title}</h3>'
            f'<p><span class="tag">Lý lẽ mạnh nhất bênh bài</span>{case_for}</p>'
            f'<p><span class="tag">Chỗ chưa đứng được</span>{not_yet}</p>'
            f'<p><span class="tag">Cần tác giả trả lời</span>{ask}</p></div>')


def reviewer_questions(n: dict) -> str:
    """The seven questions. `n` holds ready-to-print numbers from the page builder."""
    cards = [
        question(1, "Ai cần một câu tả vết vỡ, và dùng nó làm gì?",
                 "Kho hiện vật số hoá ngày càng lớn, mà một mô hình 3D không tự nói ra nó vỡ ở đâu. Câu chữ thì người đọc được, tìm kiếm được, không cần mở phần mềm xem 3D, và khớp với cách giới lưu trữ vẫn ghi hồ sơ.",
                 f"Không ứng dụng nào được thử. Dữ liệu là đồ gia dụng vỡ do máy tính mô phỏng. Phép tra cứu duy nhất trong bài chỉ trúng {n['retrieval']} số lần.",
                 "Có việc nào, như tìm mảnh theo mô tả hay gợi ý ghép mảnh, mà có câu tả thì làm tốt hơn không có?"),
        question(2, "Tại sao phải là một model ngôn ngữ 7 tỉ tham số?",
                 "Ngôn ngữ thì mở: không phải định nghĩa trước danh sách bộ phận cho từng loại vật. Model có sẵn vốn từ như vòi, quai, vành, và viết câu trôi chảy. Ghép số đo hình dạng vào một model ngôn ngữ là hướng đi chung của lĩnh vực, sau này mở rộng sang hỏi đáp được.",
                 f"Câu sinh ra rất khuôn mẫu: {n['fixed_sentences']} câu cố định đạt độ giống câu mẫu {n['fixed_ref_text']}, model của bài {n['paper_ref_text']} (mục 1.4). Vốn từ của model vốn gắn với ảnh; ở đây nó nhận số đo độ cong, nên phải học lại cách nối từ khoảng mười nghìn mẫu.",
                 "Câu nào model viết được mà cách “phân loại rồi điền vào câu khuôn” không viết được?"),
        question(3, "So với việc cho model nhìn ảnh thì hơn ở chỗ nào?",
                 f"Ảnh phụ thuộc góc nhìn, vết vỡ nhỏ có thể bị khuất, và model dễ viết theo hiểu biết chung về loại vật thay vì nhìn vật cụ thể. Số đo hình dạng không phụ thuộc góc nhìn hay ánh sáng. Trong bài, đưa thẳng 6 ảnh thì {n['unique_images']} câu không lặp, còn đĩa độ cong là {n['unique_disks']}.",
                 f"Câu mẫu do chính cách nhìn ảnh viết ra, nên bài lấy thứ nó chê làm chuẩn. Độ giống câu mẫu của bản 6 ảnh là {n['images_ref_text']}, không kém. Khác biệt chỉ nằm ở “ít lặp”, thứ được ép lúc dạy. Ở mục 1.5, khi vật được dựng đứng trong ảnh, model nhìn ảnh xếp đúng chỗ vỡ cao hay thấp ở mức {n['upright']}–{n['side_view']}.",
                 "Bản 6 ảnh có được dạy với cùng thành phần ép các mảnh khác nhau không? Bài không nói."),
        question(4, "So với việc ghép các công cụ sẵn có thì hơn kém và tốn kém ra sao?",
                 "Toạ độ của mặt vỡ chưa phải thứ người dùng đọc được. Một câu thì gói được cả loại vật, bộ phận và kiểu vỡ. Vật quét ngoài đời cũng không có sẵn thông tin mặt vỡ như dữ liệu mô phỏng.",
                 f"Tìm mặt vỡ và gọi tên bộ phận đều đã có công cụ (<a href=\"#san-co\">xem bảng</a>); bài không so với cách ghép chúng, và không báo thời gian dạy hay thời gian chạy. Đo bằng code của bài (<a href=\"#chuoi-ghep\">mục 1.7</a>): ít nhất {n['paper_training_hours']} giờ GPU để dạy và {n['paper_seconds_per_piece']} giây cho mỗi mảnh. Một chuỗi hai mạng nhỏ dạy trong {n['chain_training_minutes']} phút đạt điểm máy ngang model của bài trên vật đã gặp, dù câu lặp nhiều hơn hẳn.",
                 "Chuỗi “tìm mặt vỡ, gọi tên bộ phận, điền vào câu khuôn” đạt bao nhiêu trên cùng thước đo và cùng người chấm?"),
        question(5, "Trong điều kiện nào thì model của bài thật sự có giá trị?",
                 "Đây là điểm mạnh nhất của bài. Model viết mẫu cần vật nguyên đặt bên cạnh, mặt vỡ tô sẵn và tên loại vật. Model của bài chỉ cần hình dạng của mảnh vỡ. Tức bài gói một quy trình cần nhiều thông tin cho sẵn thành một model chạy được trong đúng tình huống của hiện vật thật, nơi không có vật nguyên để so.",
                 f"Giá trị đó cần ba điều kiện, và cả ba đều chưa có. Thử trên vật chưa gặp: file công khai cho thấy không (mục 1.1). Câu tả đúng chỗ vỡ: chưa ai đo với mặt vỡ thật, và {n['ratings_2_or_3']} lượt người chấm thấy chưa đúng. Chịu được hình dạng quét từ vật thật, vốn có nhiễu: không thử.",
                 "Kết quả trên vật chưa gặp, và trên mảnh quét từ vật thật, là bao nhiêu?"),
        question(6, "Câu mẫu có đủ tin để làm chuẩn không?",
                 f"Theo bài, mọi câu mẫu đều có người soát, {n['corrected']} bị sửa, và mỗi mảnh có hai câu. Tự viết tay 25 nghìn câu là quá sức một nhóm nhỏ. Bài cũng tự nêu giới hạn này.",
                 f"Mỗi câu chỉ có một người soát, không đo mức đồng thuận giữa người với người, và người soát nhìn chính những ảnh model đã xem. Hai câu mẫu của cùng một mảnh chỉ thống nhất kiểu vỡ ở {n['same_type']} số mảnh. Dữ liệu ghi sẵn mặt vỡ, nhưng không ai đem ra đối chiếu.",
                 "Bao nhiêu phần câu mẫu chỉ đúng vùng chứa mặt vỡ thật?"),
        question(7, "Giống câu mẫu cộng với không lặp có chứng minh được là tả đúng từng mảnh không?",
                 f"Mục tiêu của bài hợp lý: câu tả vừa đúng vừa không rập khuôn. Bài đo cả hai vế: mức giống câu mẫu (trùng chữ và giống nghĩa) và tỉ lệ câu không lặp ({n['unique_disks']}); lúc dạy, model còn bị phạt nếu viết các câu giống nhau. Bài cũng có {n['ratings']} điểm của người chấm, nhiều hơn mức thường thấy.",
                 f"Hai vế cộng lại vẫn chưa ra “đúng cho từng mảnh”, vì không thước nào kiểm xem chỗ khác nhau giữa các câu có đi theo mảnh hay không (<a href=\"#diem-va-cho-vo\">mục 1.9</a>). "
                 f"<b>Vế không lặp</b> chỉ đếm chuỗi chữ khác nhau: bốc ngẫu nhiên khung câu đã cho {n['slots_unique']}% câu không lặp với chỉ {n['slots_contents']} nội dung khác nhau (<a href=\"#ghep-o\">mục 1.8</a>). "
                 f"<b>Vế giống câu mẫu</b> thưởng cho việc đúng loại vật và đúng giọng văn: một câu cố định cho mỗi loại vật được {n['fixed_cider']} điểm trùng chữ, model của bài {n['paper_cider']}. "
                 f"<b>Chỗ vỡ</b> gần như không ảnh hưởng điểm tổng: đổi chỗ vỡ trong {n['swap_changed']} câu của model sang đầu bên kia, điểm giống nghĩa chỉ giảm {n['swap_ref_text_drop']}, vì từ chỉ chỗ vỡ của model trùng câu mẫu ở {n['model_reference_agree']}% số câu, trong khi nói độc lập cũng đã trùng khoảng {n['model_reference_if_unrelated']}%. "
                 f"Điểm máy cũng không đi theo điểm người ({n['human_cider']} và {n['human_ref_text']}; 0 là không liên quan), và người chỉ chấm model chính. Dữ liệu ghi sẵn mặt nào là mặt vỡ nhưng không phép đo nào dùng tới.",
                 "Câu tả khớp mặt vỡ ghi trong dữ liệu ở bao nhiêu phần trăm số mảnh? Trong các câu không lặp, có bao nhiêu nội dung thật sự khác nhau? Người chấm cho câu mẫu, và cho câu của các cách làm khác, bao nhiêu điểm?"),
    ]
    return f"""<h2>Bảy câu hỏi cho bài báo</h2>
<p>Mỗi câu hỏi dưới đây được trả lời theo ba bước: nêu lý lẽ mạnh nhất có thể để bênh bài, rồi chỉ ra chỗ lý lẽ đó chưa đứng được, rồi nêu điều cần tác giả trả lời.</p>
{"".join(cards)}"""
