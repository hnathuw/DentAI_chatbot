# DentAIbot — Hệ Thống Phân Tích Ảnh X-Quang Răng Bằng YOLOv11 Kết Hợp Chatbot Khuyến Nghị Điều Trị

> Đồ án môn học Thị Giác Máy Tính — Trường Đại học Văn Lang  
> Lớp: 252_71ITAI40603_01 | GVHD: TS. Đỗ Hữu Quân

---

## Thành Viên Nhóm

| Họ và Tên | MSSV |
|---|---|
| Huỳnh Ngọc Anh Thư | 2374802010492 |
| Hoàng Văn Minh | 2374802010309 |
| Huỳnh Nguyễn Gia Huy | 2274802010304 |

---

## Giới Thiệu

**DentAIbot** là hệ thống AI kết hợp thị giác máy tính và xử lý ngôn ngữ tự nhiên để:

- **Phát hiện tự động** 9 loại bệnh/tình trạng nha khoa trên ảnh X-quang bằng **YOLOv11**
- **Tư vấn điều trị** bằng tiếng Việt thông qua **Qwen2-1.5B** được finetune với kỹ thuật **QLoRA**
- **Truy xuất thông tin** từ tài liệu y khoa chuyên ngành qua kiến trúc **RAG + ChromaDB**
- **Giao diện web** trực quan, dark mode, không yêu cầu kiến thức kỹ thuật

> **Lưu ý:** Hệ thống chỉ mang tính hỗ trợ tham khảo, không thay thế chẩn đoán của bác sĩ chuyên khoa.

---

## Kiến Trúc Hệ Thống

```
[Ảnh X-quang]
      │
      ▼
[Tiền xử lý: Grayscale → CLAHE → Gaussian Blur → RGB]
      │
      ▼
[YOLOv11 Detector] ──► Bounding Box + Nhãn bệnh + Confidence
      │
      ▼
[build_disease_context()] ──► disease_info.json
      │                              │
      │                   [ChromaDB RAG] ──► 6 PDF y khoa
      │
      ▼
[Qwen2-1.5B Finetuned (QLoRA)] ──► Câu trả lời tiếng Việt
      │
      ▼
[Streamlit UI] ──► Hiển thị kết quả, chatbot, xuất CSV
```

---

## 9 Lớp Bệnh Nha Khoa Được Nhận Diện

| Tên tiếng Anh | Tên tiếng Việt |
|---|---|
| Caries | Sâu răng |
| Crown | Mão răng |
| Filling | Trám răng |
| Impacted tooth | Răng mọc lệch |
| Implant | Trụ implant |
| Missing teeth | Mất răng |
| Periapical lesion | Viêm quanh chóp |
| Root Canal Treatment | Điều trị tủy |
| Root Piece | Chân răng sót |

---

## Công Nghệ Sử Dụng

| Thành phần | Công nghệ | Vai trò |
|---|---|---|
| Object Detection | YOLOv11n (Ultralytics) | Phát hiện 9 lớp bệnh nha khoa |
| LLM | Qwen2-1.5B-Instruct (Alibaba) | Sinh câu trả lời tư vấn |
| Fine-tuning | QLoRA (r=16, lora_alpha=32) | Tinh chỉnh LLM cho nha khoa tiếng Việt |
| RAG | ChromaDB + sentence-transformers | Truy xuất kiến thức từ PDF y khoa |
| Embedding | all-MiniLM-L6-v2 | Tạo vector embedding cho semantic search |
| Frontend | Streamlit | Giao diện web tương tác |
| Image Processing | OpenCV (CLAHE) | Tiền xử lý ảnh X-quang |
| Training Platform | Kaggle GPU T4 x2 | Huấn luyện YOLOv11 + finetune Qwen2 |

---

## Cấu Trúc Dự Án

```
DentAI_chatbot/
├── app.py                          # Streamlit UI + YOLO detect pipeline
├── dental_rag.py                   # Pipeline RAG: LLM finetuned + ChromaDB
├── prepare_dataset.py              # Tạo 116 Q&A => dental_train.json
├── dental-finetune.ipynb           # Finetune Qwen2-1.5B QLoRA trên Kaggle
├── dentai-chatbot-yolov11.ipynb    # Huấn luyện YOLOv11 trên Kaggle
├── disease_info.json               # Tri thức bệnh học (9 bệnh, tiếng Việt)
├── requirements.txt
├── models/
│   ├── best.pt                     # Trọng số YOLOv11 đã huấn luyện
│   ├── dentaibot_finetuned/        # LoRA adapter Qwen2-1.5B (~35MB)
│   └── dental_vectordb/            # ChromaDB persistent storage
├── documents/                      # 6 file PDF tài liệu y khoa nha khoa
└── dataset/                        # Dataset training YOLOv11
```

---

## Cài Đặt & Chạy Dự Án

### Yêu cầu hệ thống

- Python 3.9+
- RAM tối thiểu **8GB** (để load Qwen2-1.5B)
- GPU khuyến nghị để inference nhanh hơn (CPU vẫn hoạt động được)

### 1. Clone repository

```bash
git clone https://github.com/hnathuw/DentAI_chatbot.git
cd DentAI_chatbot
```

### 2. Tạo môi trường ảo và cài thư viện

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
# hoặc: venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

### 3. Chuẩn bị model

**YOLOv11:** Đặt file `best.pt` vào thư mục `models/`

**Qwen2-1.5B LoRA adapter:** Giải nén vào `models/dentaibot_finetuned/`

Cấu trúc sau khi giải nén:
```
models/dentaibot_finetuned/
├── adapter_config.json
├── adapter_model.safetensors
└── tokenizer/
```

### 4. Thêm tài liệu PDF (tùy chọn)

Đặt các file PDF tài liệu y khoa nha khoa vào thư mục `documents/`.  
ChromaDB sẽ tự động index khi khởi động lần đầu (~2–3 phút).

### 5. Chạy ứng dụng

```bash
python -m streamlit run app.py
```

Trình duyệt tự mở tại: **http://localhost:8501**

---

## Hướng Dẫn Sử Dụng

| Bước | Thao tác | Mô tả |
|---|---|---|
| 1 | Load Model | Nhấn "Load Model" ở Sidebar. Chờ ~5–10 giây |
| 2 | Điều chỉnh ngưỡng | Kéo Confidence Threshold (mặc định 0.5) |
| 3 | Upload ảnh | Kéo-thả ảnh X-quang JPG/PNG (tối đa 200MB) |
| 4 | Phân tích | Nhấn nút "Phân tích X-quang". Chờ 15–20 giây |
| 5 | Xem chi tiết | Click các expander để xem triệu chứng, điều trị |
| 6 | Xuất CSV | Nhấn "Tải file CSV" để lưu kết quả |
| 7 | Hỏi chatbot | Gõ câu hỏi hoặc dùng 3 nút câu hỏi nhanh. Chờ 1–2 phút |

**Ngưỡng confidence gợi ý:**
- `< 0.4` — Phát hiện nhiều (dễ có false positive)
- `0.4–0.7` — **Cân bằng (khuyến nghị)**
- `> 0.7` — Chỉ khi rất chắc chắn

---

## Kết Quả Huấn Luyện

### YOLOv11 (13.590 ảnh, 59 epoch, Kaggle T4 x2)

| Chỉ số | Giá trị (Epoch 54 - Best) |
|---|---|
| Precision | 0.597 |
| Recall | 0.553 |
| mAP@0.5 | **0.518** |
| mAP@[0.5:0.95] | 0.261 |
| Thời gian/epoch | ~8.5 giây |
| Tổng thời gian | ~2.4 giờ |

### Hiệu năng theo lớp (từ Confusion Matrix)

| Lớp | TP Rate | Nhận xét |
|---|---|---|
| Impacted tooth | 0.87 | Tốt — hình thái đặc trưng |
| Implant | 0.87 | Tốt — kim loại cản quang mạnh |
| Crown | 0.83 | Tốt |
| Root Canal Treatment | 0.66 | Khá |
| Root Piece | 0.55 | Trung bình — ít mẫu |
| Filling | 0.57 | Trung bình |
| Missing teeth | 0.53 | Trung bình |

### Qwen2-1.5B Finetune (QLoRA)

- Dataset: **116 cặp Q&A** viết tay chuyên ngành nha khoa
- Kỹ thuật: QLoRA với `r=16`, `lora_alpha=32`, 7 target modules
- Tham số cần học: ~3.4M / 1.5B = **0.22%** tổng tham số
- Số epoch: 10 | Learning rate: 1e-4 | Effective batch: 16

---

## Chi Tiết Kỹ Thuật

### Tiền xử lý ảnh (`preprocess_xray`)

```python
# 1. Chuyển về grayscale
# 2. CLAHE: clipLimit=2.0, tileGridSize=(8,8)
# 3. Gaussian Blur: kernel (3,3)
# 4. Chuyển về RGB 3 kênh cho YOLO
```

### Cơ chế tránh Hallucination

Khi có kết quả detect từ YOLO, hệ thống **CHỈ** inject thông tin của đúng bệnh được phát hiện vào context — không sử dụng RAG để tránh nhiễu thông tin bệnh khác:

```python
if has_detection:
    # Chỉ dùng disease_info của bệnh được detect
    disease_ctx = build_disease_context(detection_results, disease_info)
else:
    # Câu hỏi chung → dùng RAG + ChromaDB
    rag_context, sources = retrieve(user_message, db, k=3)
```

### RAG Pipeline

- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (384 chiều)
- **Vector DB:** ChromaDB — 1.029 chunks từ 6 PDF y khoa
- **Similarity search:** Cosine distance, top-k=3
- **Build time:** ~2–3 phút lần đầu, cache disk các lần sau

---

## Hiệu Năng Thực Nghiệm

| Tiêu chí | Kết quả |
|---|---|
| Thời gian YOLO inference (CPU) | 15–20 giây/ảnh |
| Thời gian LLM sinh text (CPU) | 1–2 phút/câu |
| ChromaDB build lần đầu | ~2–3 phút |
| RAM tối thiểu | 8 GB |
| Hoạt động offline | ✅ Hoàn toàn |

---

## Huấn Luyện Lại (Tùy Chọn)

### Train YOLOv11 trên Kaggle

Mở notebook `dentai-chatbot-yolov11.ipynb` trên Kaggle GPU T4 x2.  
Dataset: upload lên Kaggle với tên `Dental-Xray-yolov11`.

### Finetune Qwen2-1.5B trên Kaggle

Mở notebook `dental-finetune.ipynb` trên Kaggle GPU T4 x2.  
Input: `dentai-dataset` chứa `dental_train.json` (116 Q&A).

Tạo lại dataset Q&A:
```bash
python prepare_dataset.py
```

---

## requirements.txt Chính

```
ultralytics
torch>=2.0
transformers>=4.44
peft>=0.12
langchain-community
chromadb
sentence-transformers
streamlit>=1.0
opencv-python
pillow
numpy
pandas
bitsandbytes
trl
```

---

## Định Hướng Phát Triển

- [ ] Bổ sung augmentation (flip, rotate, brightness) để tăng mAP@0.5
- [ ] Nâng cấp lên Qwen2-7B khi có GPU mạnh hơn
- [ ] Thêm tài liệu PDF tiếng Việt vào ChromaDB
- [ ] Triển khai GPU inference để giảm thời gian phản hồi
- [ ] Deploy lên HuggingFace Spaces / Render
- [ ] Hỗ trợ giao diện mobile
- [ ] Tích hợp instance segmentation (SAM) thay bounding box
- [ ] Hỗ trợ ảnh CT/CBCT 3D

---

## Tài Liệu Tham Khảo

1. G. Jocher et al., "YOLO by Ultralytics," 2024. https://github.com/ultralytics/ultralytics
2. Alibaba Cloud, "Qwen2 Technical Report," arXiv:2407.10671, 2024.
3. E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," ICLR 2022.
4. T. Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs," NeurIPS 2023.
5. P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," NeurIPS 2020.
6. N. Reimers and I. Gurevych, "Sentence-BERT," EMNLP 2019.
7. ChromaDB Team, https://github.com/chroma-core/chroma
8. Roboflow Universe, https://universe.roboflow.com/

