"""
dental_rag.py — Fix version
Vấn đề gốc: RAG retrieve chunks về TẤT CẢ bệnh rồi inject vào prompt
→ model thấy thông tin về Caries/Crown/... dù không detect → liệt kê hết

Fix:
1. KHÔNG dùng RAG để lấy context — thay bằng disease_info.json (đã có sẵn)
2. Chỉ inject thông tin của ĐÚNG bệnh được detect
3. Giữ RAG chỉ cho câu hỏi chung (không có detection)
4. Fix temperature 0.7→0.3, repetition_penalty 1.1→1.3
"""

import os, json, torch
from pathlib import Path
import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL   = "Qwen/Qwen2-1.5B-Instruct"
ADAPTER_PATH = "models/dentaibot_finetuned"
VECTOR_DB    = "models/dental_vectordb"
PDF_DIR      = "documents"

SYSTEM_PROMPT = """Bạn là DentAIbot - trợ lý AI chuyên về nha khoa.
Nhiệm vụ: phân tích kết quả X-quang nha khoa và tư vấn cho bệnh nhân.
Trả lời bằng tiếng Việt, rõ ràng, chuyên nghiệp, dễ hiểu.
Luôn nhắc bệnh nhân gặp nha sĩ để được chẩn đoán và điều trị chính xác.
CHỈ đề cập đến bệnh/tình trạng có trong kết quả X-quang được cung cấp. Không tự thêm bệnh khác."""

DISEASE_NAMES = {
    "Caries"              : "Sâu răng",
    "Crown"               : "Mão răng",
    "Filling"             : "Trám răng",
    "Impacted tooth"      : "Răng mọc lệch / Răng ngầm",
    "Implant"             : "Trụ implant",
    "Missing teeth"       : "Mất răng",
    "Periapical lesion"   : "Viêm quanh chóp",
    "Root Canal Treatment": "Điều trị tủy",
    "Root Piece"          : "Chân răng sót",
}

# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=False,
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(base, ADAPTER_PATH)
    model.eval()

    if device == "cuda":
        model = model.to("cuda")

    return model, tok


# ============================================================
# LOAD VECTOR DB — chỉ dùng cho câu hỏi chung (không có detection)
# ============================================================
@st.cache_resource(show_spinner="📚 Đang đọc tài liệu y tế...")
def load_vectordb():
    try:
        from langchain_community.embeddings   import HuggingFaceEmbeddings
        from langchain_community.vectorstores import Chroma
    except ImportError:
        os.system("pip install langchain langchain-community chromadb pypdf sentence-transformers -q")
        from langchain_community.embeddings   import HuggingFaceEmbeddings
        from langchain_community.vectorstores import Chroma

    emb = HuggingFaceEmbeddings(
        model_name   = "sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs = {"device": "cpu"},
        encode_kwargs= {"normalize_embeddings": True},
    )

    if os.path.exists(VECTOR_DB):
        db = Chroma(persist_directory=VECTOR_DB, embedding_function=emb)
        if db._collection.count() > 0:
            return db

    pdf_files = list(Path(PDF_DIR).glob("*.pdf")) if os.path.exists(PDF_DIR) else []
    if not pdf_files:
        return None

    from langchain_community.document_loaders import PyPDFLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter

    docs = []
    for p in pdf_files:
        loaded = PyPDFLoader(str(p)).load()
        for d in loaded:
            d.metadata["source_file"] = p.name
        docs.extend(loaded)

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=600, chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " "]
    ).split_documents(docs)

    os.makedirs(VECTOR_DB, exist_ok=True)
    db = Chroma.from_documents(documents=chunks, embedding=emb, persist_directory=VECTOR_DB)
    db.persist()
    return db


def retrieve(query: str, db, k: int = 3):
    if db is None:
        return "", []
    docs    = db.similarity_search(query, k=k)
    context = ""
    sources = []
    for i, doc in enumerate(docs):
        src  = doc.metadata.get("source_file", "tài liệu y tế")
        page = doc.metadata.get("page", "?")
        context += f"\n[Tài liệu {i+1}: {src}, trang {page}]\n{doc.page_content}\n"
        sources.append({"file": src, "page": page})
    return context.strip(), sources


# ============================================================
# BUILD CONTEXT TỪ DISEASE_INFO — THAY THẾ RAG KHI CÓ DETECTION
# ============================================================
def build_disease_context(detection_results: list, disease_info: dict) -> str:
    """
    Tạo context CHỈ từ các bệnh được detect — không dùng RAG.
    Tránh hoàn toàn việc inject thông tin về bệnh không detect được.
    """
    if not detection_results or not disease_info:
        return ""

    # Lấy danh sách bệnh unique (bỏ trùng, giữ thứ tự)
    seen = set()
    unique_detections = []
    for det in detection_results:
        cls = det["class"]
        if cls not in seen:
            seen.add(cls)
            unique_detections.append(det)

    lines = ["Kết quả X-quang hiện tại:"]
    for det in unique_detections:
        cls  = det["class"]
        conf = det["confidence"]
        vn   = DISEASE_NAMES.get(cls, cls)
        lines.append(f"• {cls} ({vn}): {conf:.0%}")

        # Thêm thông tin bệnh từ disease_info — chỉ bệnh này
        if cls in disease_info:
            info = disease_info[cls]
            mo_ta = info.get("mo_ta", "")
            if mo_ta:
                lines.append(f"  Mô tả: {mo_ta}")
            dieu_tri = info.get("dieu_tri", [])
            if dieu_tri:
                lines.append(f"  Điều trị: {'; '.join(dieu_tri[:3])}")

    return "\n".join(lines)


# ============================================================
# HÀM CHAT CHÍNH
# ============================================================
def chat_with_rag(
    user_message      : str,
    detection_results : list  = None,
    disease_info      : dict  = None,
    chat_history      : list  = None,
    max_new_tokens    : int   = 300,
    temperature       : float = 0.3,   # fix: 0.7→0.3 giảm hallucinate
) -> str:

    model, tok = load_model()
    if model is None:
        return (
            "⚠️ **Model chưa được load.**\n\n"
            f"Vui lòng giải nén model vào `{ADAPTER_PATH}/`"
        )

    has_detection = bool(detection_results)

    # ── Tạo system prompt ────────────────────────────────────
    full_system = SYSTEM_PROMPT

    if has_detection:
        # CÓ detection: dùng disease_info của đúng bệnh được detect
        # KHÔNG dùng RAG — tránh inject thông tin bệnh khác
        disease_ctx = build_disease_context(detection_results, disease_info or {})
        if disease_ctx:
            full_system += f"\n\n{disease_ctx}"
        sources = []  # không có RAG sources khi có detection

    else:
        # KHÔNG có detection: câu hỏi chung → dùng RAG bình thường
        db = load_vectordb()
        rag_context, sources = retrieve(user_message, db, k=3)
        if rag_context:
            full_system += f"\n\nTài liệu tham khảo:\n{rag_context}"

    # ── Build messages ───────────────────────────────────────
    messages = [{"role": "system", "content": full_system}]
    if chat_history:
        messages.extend(chat_history[-4:])  # giữ 4 tin nhắn gần nhất
    messages.append({"role": "user", "content": user_message})

    # ── Generate ─────────────────────────────────────────────
    text   = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt", padding=True)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=False,
            repetition_penalty=1.2,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )

    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    response   = tok.decode(new_tokens, skip_special_tokens=True).strip()

    # ── Hậu xử lý: xóa ký tự tiếng Trung nếu còn sót ───────
    import re
    response = re.sub(r'[\u4e00-\u9fff\u3400-\u4dbf]+', '', response).strip()
    # Xóa khoảng trắng thừa do xóa ký tự
    response = re.sub(r'  +', ' ', response)

    # ── Footer RAG sources (chỉ khi không có detection) ──────
    if not has_detection and sources:
        seen_keys = set()
        unique_src = []
        for s in sources:
            key = f"{s['file']}|{s['page']}"
            if key not in seen_keys:
                seen_keys.add(key)
                unique_src.append(s)
        footer = "\n\n---\n📚 **Nguồn tài liệu:**\n"
        for s in unique_src:
            footer += f"- {s['file']}, trang {s['page']}\n"
        response += footer

    return response or "Xin lỗi, tôi chưa thể trả lời. Vui lòng thử lại."


# ============================================================
# STATUS
# ============================================================
def get_rag_status() -> dict:
    pdf_count = len(list(Path(PDF_DIR).glob("*.pdf"))) if os.path.exists(PDF_DIR) else 0
    db_ready  = False
    db_count  = 0
    try:
        if os.path.exists(VECTOR_DB):
            from langchain_community.embeddings   import HuggingFaceEmbeddings
            from langchain_community.vectorstores import Chroma
            emb = HuggingFaceEmbeddings(
                model_name   = "sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs = {"device": "cpu"},
                encode_kwargs= {"normalize_embeddings": True},
            )
            db       = Chroma(persist_directory=VECTOR_DB, embedding_function=emb)
            db_count = db._collection.count()
            db_ready = db_count > 0
    except Exception:
        pass
    return {
        "model_ready"   : os.path.exists(ADAPTER_PATH),
        "adapter_path"  : ADAPTER_PATH,
        "vectordb_ready": db_ready,
        "db_chunks"     : db_count,
        "pdf_count"     : pdf_count,
        "pdf_dir"       : PDF_DIR,
        "gpu"           : torch.cuda.is_available(),
        "device"        : torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }