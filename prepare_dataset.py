"""
prepare_dataset.py — Tạo ~155 samples cho 9 bệnh YOLO
Chạy: python prepare_dataset.py
Kết quả: dataset/dental_train.json  → upload Kaggle train
"""

import os, json, re, time
from pathlib import Path
from typing import Optional

try:
    from pypdf import PdfReader
except ImportError:
    os.system("pip install pypdf -q")
    from pypdf import PdfReader

try:
    from groq import Groq
except ImportError:
    os.system("pip install groq -q")
    from groq import Groq

GROQ_API_KEY = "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"
PDF_DIR      = "./documents"
OUTPUT_DIR   = "./dataset"
OUTPUT_RAW   = f"{OUTPUT_DIR}/dental_train_raw.json"
OUTPUT_TRAIN = f"{OUTPUT_DIR}/dental_train.json"

SYSTEM_PROMPT = """Bạn là DentAIbot - trợ lý AI chuyên về nha khoa.
Bạn phân tích kết quả X-quang nha khoa và tư vấn điều trị dựa trên tài liệu y tế.
Khi trả lời, luôn trích dẫn nguồn tài liệu cụ thể theo định dạng: Theo [tên tài liệu], trang [số]...
Trả lời bằng tiếng Việt, rõ ràng và chuyên nghiệp.
Luôn nhắc bệnh nhân gặp nha sĩ để được chẩn đoán chính xác."""

DISEASES = {
    "Caries": {
        "ten_viet": "Sâu răng",
        "keywords": ["caries", "cavity", "tooth decay", "dental decay", "sâu răng", "decay"],
        "questions": [
            "Ảnh X-quang vừa phát hiện Caries (Sâu răng) với độ tin cậy 83%. Bệnh này nghiêm trọng không?",
            "AI phát hiện sâu răng trong X-quang của tôi. Tôi cần làm gì ngay bây giờ?",
            "Triệu chứng của sâu răng bao gồm những gì?",
            "Sâu răng giai đoạn đầu có dấu hiệu nhận biết thế nào?",
            "Tại sao sâu răng đôi khi không đau mà X-quang vẫn phát hiện được?",
            "Nguyên nhân chính gây sâu răng là gì?",
            "Tại sao trẻ em hay bị sâu răng hơn người lớn?",
            "Sâu răng có di truyền không?",
            "Sâu răng (Caries) cần điều trị như thế nào?",
            "Sâu răng giai đoạn đầu có thể điều trị không cần khoan không?",
            "Sâu răng độ 1, 2, 3 khác nhau và cách điều trị từng giai đoạn?",
            "Sâu răng lan đến tủy thì có cần lấy tủy không?",
            "Làm sao phòng ngừa sâu răng hiệu quả nhất?",
            "Fluoride có tác dụng gì trong việc ngăn sâu răng?",
            "Nên khám răng định kỳ bao lâu một lần để phát hiện sâu răng sớm?",
        ]
    },
    "Crown": {
        "ten_viet": "Mão răng",
        "keywords": ["crown", "dental crown", "porcelain crown", "mão răng", "bọc răng"],
        "questions": [
            "Ảnh X-quang phát hiện mão răng (Crown). Mão răng là gì và tại sao cần làm?",
            "AI phát hiện Crown trong X-quang. Mão răng này có vấn đề gì không?",
            "Khi nào cần làm mão răng?",
            "Các loại mão răng phổ biến hiện nay là gì?",
            "Mão sứ toàn phần và mão kim loại bọc sứ khác nhau thế nào?",
            "Quy trình làm mão răng gồm những bước nào?",
            "Làm mão răng có đau không?",
            "Mão răng bị hỏng hoặc rơi ra cần làm gì?",
            "Tuổi thọ của mão răng sứ là bao lâu?",
            "Chăm sóc mão răng sứ hàng ngày như thế nào?",
            "Sau khi làm mão răng cần kiêng ăn gì?",
            "Mão răng bị đen viền nướu là do đâu và xử lý thế nào?",
            "Răng đã lấy tủy có bắt buộc làm mão không?",
            "Mão răng tạm và mão răng vĩnh viễn khác nhau thế nào?",
            "Khi nào cần thay mão răng cũ?",
        ]
    },
    "Filling": {
        "ten_viet": "Trám răng",
        "keywords": ["filling", "dental filling", "composite", "amalgam", "restoration", "trám răng"],
        "questions": [
            "Ảnh X-quang phát hiện Filling (Trám răng). Đây là tình trạng bình thường không?",
            "AI phát hiện vết trám răng cũ trong X-quang. Tôi cần kiểm tra gì?",
            "Trám răng là gì và khi nào cần trám?",
            "Có những loại vật liệu trám răng nào hiện nay?",
            "Trám composite và trám amalgam khác nhau thế nào?",
            "Quy trình trám răng diễn ra như thế nào?",
            "Trám răng có đau không?",
            "Sau khi trám răng bị ê buốt là bình thường không?",
            "Miếng trám bị vỡ hoặc rơi ra cần xử lý thế nào?",
            "Vết trám răng tốt kéo dài được bao lâu?",
            "Sau khi trám răng cần kiêng ăn gì và trong bao lâu?",
            "Sâu răng tái phát dưới miếng trám có dấu hiệu gì?",
            "Khi nào miếng trám cần thay mới?",
            "Trám răng trẻ em có gì khác người lớn không?",
            "Trám răng inlay và onlay là gì?",
        ]
    },
    "Impacted tooth": {
        "ten_viet": "Răng mọc lệch / Răng ngầm",
        "keywords": ["impacted", "impaction", "wisdom tooth", "third molar", "răng khôn", "răng mọc lệch", "răng ngầm"],
        "questions": [
            "Ảnh X-quang phát hiện răng mọc lệch (Impacted tooth). Tôi có cần nhổ không?",
            "AI phát hiện Impacted tooth trong X-quang. Đây là bệnh gì?",
            "Răng mọc lệch hay răng ngầm là gì?",
            "Tại sao răng khôn hay bị mọc lệch?",
            "Răng mọc lệch có gây đau không và triệu chứng thế nào?",
            "Răng khôn mọc lệch không nhổ sẽ có biến chứng gì?",
            "Tất cả răng khôn mọc lệch đều phải nhổ không?",
            "Phẫu thuật nhổ răng khôn mọc lệch diễn ra như thế nào?",
            "Nhổ răng khôn có đau không và mất bao lâu?",
            "Sau nhổ răng khôn hồi phục mất bao lâu?",
            "Chăm sóc sau nhổ răng khôn như thế nào?",
            "Sau nhổ răng khôn bị sưng và đau bao lâu là bình thường?",
            "Răng khôn mọc lệch có thể ảnh hưởng đến các răng bên cạnh không?",
            "Có nên nhổ răng khôn khi chưa đau không?",
            "Khô ổ răng sau nhổ răng khôn là gì và xử lý thế nào?",
        ]
    },
    "Implant": {
        "ten_viet": "Trụ implant",
        "keywords": ["implant", "dental implant", "titanium", "osseointegration", "cấy ghép răng", "trụ implant"],
        "questions": [
            "Ảnh X-quang phát hiện implant nha khoa. Implant trông như thế nào trên X-quang?",
            "AI phát hiện Implant trong X-quang. Tôi cần theo dõi những gì?",
            "Implant nha khoa là gì và hoạt động như thế nào?",
            "Ai phù hợp để cấy ghép implant?",
            "Ai không nên cấy implant?",
            "Quy trình cấy ghép implant gồm mấy bước?",
            "Cấy implant có đau không?",
            "Sau cấy implant cần bao lâu để tích hợp xương hoàn toàn?",
            "Implant bị lung lay hoặc đau là dấu hiệu của vấn đề gì?",
            "Implant có thể thất bại không và nguyên nhân là gì?",
            "Dấu hiệu nhận biết viêm quanh implant (peri-implantitis)?",
            "Chăm sóc implant hàng ngày như thế nào?",
            "Implant có bền hơn cầu răng không?",
            "Hút thuốc lá ảnh hưởng thế nào đến implant?",
            "Sau cấy implant cần kiêng gì và chăm sóc thế nào?",
        ]
    },
    "Missing teeth": {
        "ten_viet": "Mất răng",
        "keywords": ["missing tooth", "missing teeth", "edentulous", "tooth loss", "mất răng", "thiếu răng"],
        "questions": [
            "Ảnh X-quang phát hiện Missing teeth (mất răng). Tôi có những lựa chọn phục hồi nào?",
            "AI phát hiện vị trí mất răng trong X-quang. Cần làm gì tiếp theo?",
            "Mất răng lâu ngày không phục hồi sẽ gây hậu quả gì?",
            "Tiêu xương hàm sau khi mất răng xảy ra như thế nào?",
            "Có những phương pháp nào để thay thế răng đã mất?",
            "Implant, cầu răng và hàm giả tháo lắp: phương pháp nào tốt nhất?",
            "Hàm giả tháo lắp có ưu nhược điểm gì?",
            "Cầu răng sứ là gì và khi nào nên chọn?",
            "Mất răng bao lâu thì nên làm phục hồi để tránh tiêu xương?",
            "Mất nhiều răng cùng lúc có những giải pháp nào?",
            "Mất răng cửa ảnh hưởng đến phát âm và thẩm mỹ thế nào?",
            "Mất răng hàm ảnh hưởng đến chức năng ăn nhai thế nào?",
            "Trẻ em mất răng sữa sớm có ảnh hưởng đến răng vĩnh viễn không?",
            "Sau khi nhổ răng bao lâu có thể làm implant?",
            "Ghép xương hàm trước khi làm implant là gì?",
        ]
    },
    "Periapical lesion": {
        "ten_viet": "Viêm quanh chóp răng",
        "keywords": ["periapical", "apical lesion", "abscess", "granuloma", "cyst", "viêm chóp", "áp xe chóp"],
        "questions": [
            "Ảnh X-quang phát hiện Periapical lesion (viêm quanh chóp). Bệnh này nghiêm trọng không?",
            "AI phát hiện Periapical lesion 64% trong X-quang. Tôi cần làm gì ngay?",
            "Viêm quanh chóp răng là gì?",
            "Nguyên nhân nào gây ra viêm quanh chóp?",
            "Triệu chứng của viêm quanh chóp răng là gì?",
            "Viêm quanh chóp có thể tự khỏi không?",
            "Viêm quanh chóp nếu không điều trị có thể lây lan không?",
            "Điều trị viêm quanh chóp gồm những bước nào?",
            "Phẫu thuật cắt chóp răng là gì và khi nào cần?",
            "Sau điều trị tủy vẫn còn viêm quanh chóp thì xử lý thế nào?",
            "Viêm quanh chóp và áp xe răng khác nhau thế nào?",
            "U hạt quanh chóp và nang răng khác nhau như thế nào?",
            "Uống kháng sinh có chữa khỏi viêm quanh chóp không?",
            "Sau điều trị viêm quanh chóp bao lâu thì lành trên X-quang?",
            "Viêm quanh chóp có ảnh hưởng đến xương hàm không?",
        ]
    },
    "Root Canal Treatment": {
        "ten_viet": "Điều trị tủy răng",
        "keywords": ["root canal", "endodontic", "pulp treatment", "pulpitis", "điều trị tủy", "lấy tủy"],
        "questions": [
            "Ảnh X-quang cho thấy răng đã điều trị tủy (Root Canal Treatment). Cần theo dõi những gì?",
            "AI phát hiện Root Canal Treatment trong X-quang. Điều này có nghĩa là gì?",
            "Điều trị tủy răng là gì và khi nào cần?",
            "Tủy răng bị viêm có những triệu chứng gì?",
            "Quy trình điều trị tủy răng diễn ra như thế nào?",
            "Điều trị tủy răng có đau không?",
            "Điều trị tủy cần mấy lần hẹn?",
            "Sau điều trị tủy có cần làm mão răng không? Tại sao?",
            "Điều trị tủy xong bao lâu thì ăn uống bình thường được?",
            "Dấu hiệu điều trị tủy thành công là gì?",
            "Điều trị tủy thất bại có biểu hiện gì?",
            "Răng đã điều trị tủy có thể bị sâu lại không?",
            "Điều trị tủy lại (re-treatment) là gì và khi nào cần?",
            "Răng đã lấy tủy còn cảm giác đau không?",
            "Sự khác biệt giữa điều trị tủy 1 ống và nhiều ống?",
        ]
    },
    "Root Piece": {
        "ten_viet": "Chân răng còn sót",
        "keywords": ["root piece", "root fragment", "retained root", "chân răng sót", "mảnh chân răng"],
        "questions": [
            "Ảnh X-quang phát hiện Root Piece (chân răng còn sót). Có nguy hiểm không?",
            "AI phát hiện chân răng sót trong xương hàm. Tôi cần làm gì?",
            "Chân răng còn sót trong xương hàm là gì?",
            "Nguyên nhân nào gây ra tình trạng chân răng còn sót?",
            "Chân răng sót có gây đau không?",
            "Chân răng sót trong xương lâu ngày có biến chứng gì?",
            "Chân răng sót có thể tự tiêu không?",
            "Khi nào cần phẫu thuật lấy chân răng sót?",
            "Khi nào có thể để chân răng sót và theo dõi?",
            "Phẫu thuật lấy chân răng sót diễn ra như thế nào?",
            "Sau phẫu thuật lấy chân răng hồi phục mất bao lâu?",
            "Chân răng sót ảnh hưởng đến việc làm implant sau này không?",
            "Chân răng sót có thể gây viêm nhiễm lan rộng không?",
            "Làm sao phòng tránh tình trạng sót chân răng sau nhổ?",
            "X-quang có phát hiện chân răng sót chính xác không?",
        ]
    },
}

COMBO_QUESTIONS = [
    {"q": "X-quang phát hiện Caries 83% và Periapical lesion 64% trên cùng một răng. Hai bệnh có liên quan không?",        "d": ["Caries", "Periapical lesion"]},
    {"q": "Sâu răng lan đến tủy gây viêm quanh chóp thì cần điều trị thế nào?",                                            "d": ["Caries", "Periapical lesion"]},
    {"q": "X-quang thấy sâu răng nặng và dấu hiệu viêm tủy. Có cần lấy tủy không?",                                       "d": ["Caries", "Root Canal Treatment"]},
    {"q": "Caries 71% phát hiện gần vùng đã điều trị tủy trước đây. Tôi cần lo không?",                                    "d": ["Caries", "Root Canal Treatment"]},
    {"q": "Phát hiện viêm quanh chóp trên răng đã điều trị tủy cũ. Tiên lượng thế nào?",                                   "d": ["Root Canal Treatment", "Periapical lesion"]},
    {"q": "Răng đã lấy tủy 3 năm trước nhưng X-quang vẫn thấy Periapical lesion. Cần điều trị lại không?",                 "d": ["Root Canal Treatment", "Periapical lesion"]},
    {"q": "X-quang thấy Root Canal Treatment và Crown cùng răng nhưng đang đau. Nguyên nhân là gì?",                        "d": ["Root Canal Treatment", "Crown"]},
    {"q": "Răng đã điều trị tủy và làm mão nhưng vùng chóp vẫn có tổn thương. Cần làm gì?",                                "d": ["Root Canal Treatment", "Crown", "Periapical lesion"]},
    {"q": "Phát hiện Missing teeth và Implant trong cùng ảnh X-quang. Implant có đang tích hợp tốt không?",                 "d": ["Missing teeth", "Implant"]},
    {"q": "X-quang thấy mất răng và có implant vùng bên cạnh. Có nên làm implant cho răng còn thiếu không?",                "d": ["Missing teeth", "Implant"]},
    {"q": "Phát hiện răng khôn mọc lệch và sâu răng cạnh đó. Hai vấn đề có liên quan không?",                              "d": ["Impacted tooth", "Caries"]},
    {"q": "Răng khôn mọc lệch gây sâu răng số 7 bên cạnh. Nên nhổ răng nào trước?",                                       "d": ["Impacted tooth", "Caries"]},
    {"q": "Ảnh X-quang thấy Root Piece và Periapical lesion gần nhau. Có cần phẫu thuật không?",                            "d": ["Root Piece", "Periapical lesion"]},
    {"q": "Chân răng sót gây viêm quanh chóp. Điều trị thế nào và có ảnh hưởng đến implant sau này không?",                "d": ["Root Piece", "Periapical lesion", "Implant"]},
    {"q": "X-quang phát hiện Filling cũ và Caries mới cạnh nhau. Xử lý thế nào?",                                          "d": ["Filling", "Caries"]},
    {"q": "Sâu răng tái phát dưới miếng trám cũ. Cần thay trám hay phải làm mão?",                                         "d": ["Filling", "Caries", "Crown"]},
    {"q": "Phát hiện Crown và Periapical lesion dưới mão răng. Có cần tháo mão để điều trị không?",                         "d": ["Crown", "Periapical lesion"]},
    {"q": "Kết quả X-quang: Caries 83%, Filling cũ 71%, Periapical lesion 60%. Thứ tự điều trị ưu tiên là gì?",            "d": ["Caries", "Filling", "Periapical lesion"]},
    {"q": "X-quang phát hiện nhiều vấn đề: sâu răng, viêm chóp, và chân răng sót. Bắt đầu điều trị từ đâu?",              "d": ["Caries", "Periapical lesion", "Root Piece"]},
    {"q": "Tôi vừa upload X-quang và AI phát hiện nhiều bệnh. Kết quả AI có đáng tin không? Tôi cần gặp nha sĩ không?",    "d": ["Caries", "Periapical lesion"]},
]

# ============================================================
def read_pdfs(pdf_dir):
    chunks = []
    for pdf_path in Path(pdf_dir).glob("*.pdf"):
        print(f"  {pdf_path.name}...", end=" ")
        try:
            reader  = PdfReader(str(pdf_path))
            total   = len(reader.pages)
            step    = max(1, total // 25)
            indices = list(range(0, total, step))[:25]
            n = 0
            for i in indices:
                try:
                    text = reader.pages[i].extract_text() or ""
                    text = re.sub(r'\s+', ' ', text).strip()
                    if len(text) > 120:
                        chunks.append({"text": text[:1200], "source": pdf_path.name, "page": i+1})
                        n += 1
                except Exception:
                    continue
            print(f"{n} trang")
        except Exception as e:
            print(f"loi: {e}")
    return chunks


def find_chunks(chunks, keywords, top_k=3):
    scored = [(sum(1 for kw in keywords if kw.lower() in c["text"].lower()), c)
              for c in chunks]
    scored = [(s, c) for s, c in scored if s > 0]
    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:top_k]]


def ask_groq(question, context_chunks, client):
    ctx = "\n\n".join([f"[{c['source']}, trang {c['page']}]\n{c['text'][:500]}"
                       for c in context_chunks]) if context_chunks else "(khong co PDF lien quan)"
    prompt = (
        f"Cau hoi: {question}\n\n"
        f"Tai lieu:\n{ctx}\n\n"
        "Tra loi bang tieng Viet, 5-6 cau, co trich dan 'Theo [file], trang [so]...' neu co tai lieu, "
        "ket thuc bang khuyen gap nha si."
    )
    for _ in range(3):
        try:
            time.sleep(0.5)
            resp = client.chat.completions.create(
                model    = "llama-3.1-8b-instant",
                messages = [
                    {"role": "system", "content": "Ban la bac si nha khoa tu van bang tieng Viet."},
                    {"role": "user",   "content": prompt},
                ],
                temperature=0.4, max_tokens=600,
            )
            ans = resp.choices[0].message.content.strip()
            if len(ans) > 100:
                return ans
        except Exception as e:
            if "rate_limit" in str(e).lower():
                print(" [rate limit 20s]", end="")
                time.sleep(20)
            else:
                time.sleep(2)
    return None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not list(Path(PDF_DIR).glob("*.pdf")):
        print(f"Khong co PDF trong {PDF_DIR}/")
        return

    client = Groq(api_key=GROQ_API_KEY)
    print("Doc PDF...")
    chunks = read_pdfs(PDF_DIR)
    print(f"Tong: {len(chunks)} chunks\n")

    total_q = sum(len(d["questions"]) for d in DISEASES.values()) + len(COMBO_QUESTIONS)
    print(f"Tao {total_q} Q&A...\n")

    all_samples, done = [], 0

    for disease_key, info in DISEASES.items():
        print(f"[{disease_key}]")
        rel = find_chunks(chunks, info["keywords"], top_k=3)
        src  = rel[0]["source"] if rel else "disease_info.json"
        page = rel[0]["page"]   if rel else 0

        for q in info["questions"]:
            done += 1
            print(f"  [{done}/{total_q}] {q[:55]}...", end=" ", flush=True)
            ans = ask_groq(q, rel, client)
            if ans:
                all_samples.append({"instruction": q, "input": "", "output": ans,
                                    "source": src, "page": page, "disease": disease_key})
                print("OK")
            else:
                print("skip")

    print("\n[Combo questions]")
    for item in COMBO_QUESTIONS:
        done += 1
        q = item["q"]
        kw = []
        for d in item["d"]:
            kw.extend(DISEASES[d]["keywords"])
        rel  = find_chunks(chunks, kw, top_k=3)
        src  = rel[0]["source"] if rel else "disease_info.json"
        page = rel[0]["page"]   if rel else 0

        print(f"  [{done}/{total_q}] {q[:55]}...", end=" ", flush=True)
        ans = ask_groq(q, rel, client)
        if ans:
            all_samples.append({"instruction": q, "input": "", "output": ans,
                                 "source": src, "page": page,
                                 "disease": "+".join(item["d"])})
            print("OK")
        else:
            print("skip")

    # Luu
    with open(OUTPUT_RAW, 'w', encoding='utf-8') as f:
        json.dump(all_samples, f, ensure_ascii=False, indent=2)

    def fmt(s):
        return (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{s['instruction']}<|im_end|>\n"
                f"<|im_start|>assistant\n{s['output']}<|im_end|>")

    with open(OUTPUT_TRAIN, 'w', encoding='utf-8') as f:
        json.dump([{"text": fmt(s)} for s in all_samples], f, ensure_ascii=False, indent=2)

    print(f"\nTong: {len(all_samples)} samples")
    print(f"  Don benh : {sum(1 for s in all_samples if '+' not in s['disease'])}")
    print(f"  Ket hop  : {sum(1 for s in all_samples if '+' in s['disease'])}")
    print(f"\nUpload dataset/dental_train.json len Kaggle!")


if __name__ == "__main__":
    main()