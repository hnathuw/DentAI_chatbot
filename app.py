import streamlit as st
import cv2
import numpy as np
from PIL import Image
import pandas as pd
import json
import os
from datetime import datetime
import io
from ultralytics import YOLO
from dental_rag import chat_with_rag, get_rag_status

from dental_rag import load_model

# ====================
# CONFIGURATION
# ====================
st.set_page_config(
    page_title="DentAIbot - Chẩn đoán X-quang Nha khoa",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = 'models/best.pt'

st.markdown("""
<style>
    /* Main Header */
    .main-header {
        font-size: 3.5rem;
        font-weight: 800;
        text-align: center;
        padding: 2rem 0 1rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -1px;
    }
    
    .sub-header {
        font-size: 1.4rem;
        color: #546E7A;
        text-align: center;
        padding-bottom: 2rem;
        font-weight: 500;
    }
    
    /* Chat Messages - CHỮ LỚN HƠN */
    .chat-message {
        padding: 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        font-size: 1.1rem;  
        line-height: 1.6;
    }
    
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
        margin-left: 15%;
        border-bottom-right-radius: 4px;
    }
    
    .assistant-message {
        background-color: #f8f9fa;
        color: #212529 !important;
        margin-right: 15%;
        border-bottom-left-radius: 4px;
        border-left: 4px solid #667eea;
        font-size: 1.15rem;  
    }
    
    /* Text trong chat phải đen và lớn */
    .assistant-message p,
    .assistant-message span,
    .assistant-message div {
        color: #212529 !important;
        font-size: 1.15rem !important;
    }
    
    /* Buttons */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.7rem 1rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* Quick buttons - Nổi bật hơn */
    .stButton[data-testid="baseButton-secondary"] > button {
        background-color: #f8f9fa;
        border: 2px solid #667eea;
        color: #667eea;
        font-weight: 600;
    }
    
    .stButton[data-testid="baseButton-secondary"] > button:hover {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-color: transparent;
    }
    
    /* Section Headers */
    h2 {
        color: #667eea;
        font-weight: 700;
        padding-top: 1rem;
        font-size: 1.8rem;
    }
    
    h3 {
        color: #764ba2;
        font-weight: 600;
        font-size: 1.4rem;
    }
    
    /* Info boxes */
    .stAlert {
        border-radius: 10px;
        border-left: 4px solid #667eea;
    }
</style>
""", unsafe_allow_html=True)

# ====================
# INITIALIZE SESSION STATE
# ====================
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'detection_results' not in st.session_state:
    st.session_state.detection_results = None
if 'annotated_image' not in st.session_state:
    st.session_state.annotated_image = None
if 'original_image' not in st.session_state:
    st.session_state.original_image = None
if 'yolo_model' not in st.session_state:
    st.session_state.yolo_model = None

# ====================
# LOAD DISEASE INFO
# ====================
@st.cache_data
def load_disease_info():
    """Load disease information for RAG"""
    try:
        with open('disease_info.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        st.error("Không tìm thấy file disease_info.json!")
        return {}

disease_info = load_disease_info()

# ====================
# LOAD YOLOV11 MODEL
# ====================
@st.cache_resource
def load_yolo_model(model_path):
    """Load YOLOv11 model - cached"""
    try:
        if not os.path.exists(model_path):
            return None
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.error(f"Lỗi khi load model: {str(e)}")
        return None

# ====================
# X-RAY PREPROCESSING (CLAHE + Gaussian blur)
# ====================
def preprocess_xray(image: Image.Image):
    """
    Tiền xử lý ảnh X-quang để YOLO nhận dạng ổn định hơn.
    - Convert grayscale
    - CLAHE: tăng tương phản cục bộ
    - Gaussian blur: giảm nhiễu nhẹ
    - Trả về ảnh 3 kênh RGB (YOLO cần 3 channels)
    """
    import cv2
    import numpy as np

    # 1) về grayscale (ảnh X-quang vốn 1 kênh)
    g = np.array(image.convert("L"))

    # 2) CLAHE (tăng tương phản cục bộ, tránh bệt vùng sáng/tối)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(g)

    # 3) Giảm nhiễu nhẹ
    g = cv2.GaussianBlur(g, (3, 3), 0)

    # 4) Chuyển lại 3 kênh để YOLO đọc
    rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    return rgb

# ====================
# YOLOV11 DETECTION
# ====================
def detect_dental_issues(image, confidence_threshold=0.5):
    """YOLOv11 detection"""
    if st.session_state.yolo_model is None:
        st.session_state.yolo_model = load_yolo_model(MODEL_PATH)
    
    model = st.session_state.yolo_model
    
    if model is None:
        st.warning("⚠️ Model chưa sẵn sàng")
        return [], image
    
    img_array = preprocess_xray(image)   
    results = model(img_array, conf=confidence_threshold)
  
    detections = []
    for result in results:
        boxes = result.boxes
        
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            class_id = int(box.cls[0].cpu().numpy())
            class_name = model.names[class_id]
            confidence = float(box.conf[0].cpu().numpy())
            
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            
            detection = {
                'class': class_name,
                'confidence': confidence,
                'bbox': [x1, y1, x2, y2],
                'center': (center_x, center_y)
            }
            detections.append(detection)
    
    annotated_img = results[0].plot()
    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    annotated_image = Image.fromarray(annotated_img)
    
    return detections, annotated_image

# ====================
# CSV EXPORT
# ====================
def create_detection_csv(detections):
    """Create CSV from detections"""
    df = pd.DataFrame([{
        'STT': idx + 1,
        'Loại bệnh': det['class'],
        'Tên tiếng Việt': disease_info.get(det['class'], {}).get('ten_tieng_viet', det['class']),
        'Độ tin cậy': f"{det['confidence']:.2%}",
        'Vị trí (x, y)': f"({det['center'][0]}, {det['center'][1]})",
        'Thời gian phát hiện': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    } for idx, det in enumerate(detections)])
    
    return df

# ====================
# RAG FUNCTIONS
# ====================
def get_disease_context(disease_name):
    """Get disease info for RAG"""
    info = disease_info.get(disease_name, {})
    if not info:
        return f"Không tìm thấy thông tin về {disease_name}"
    
    context = f"""
Thông tin về {info.get('ten_tieng_viet', disease_name)}:

Mô tả: {info.get('mo_ta', 'Không có thông tin')}

Nguyên nhân:
{chr(10).join('- ' + nc for nc in info.get('nguyen_nhan', ['Không có thông tin']))}

Triệu chứng:
{chr(10).join('- ' + tc for tc in info.get('trieu_chung', ['Không có thông tin']))}

Điều trị:
{chr(10).join('- ' + dt for dt in info.get('dieu_tri', ['Không có thông tin']))}
"""
    return context

def chat_with_groq(user_message, detection_results=None):
    """Chat dùng finetuned LLM + RAG từ PDF"""
    return chat_with_rag(
        user_message      = user_message,
        detection_results = detection_results,
        disease_info      = disease_info,
        chat_history      = st.session_state.chat_history[-6:],
    )

# ====================
# QUICK QUESTION HANDLER - FIX LOGIC
# ====================
def handle_quick_question(question):
    """Handle quick question button click"""
    # Add to chat history
    st.session_state.chat_history.append({"role": "user", "content": question})
    
    # Get response
    with st.spinner("🤔 Đang suy nghĩ..."):
        response = chat_with_groq(question, st.session_state.detection_results)
    
    if response:
        st.session_state.chat_history.append({"role": "assistant", "content": response})

# ====================
# MAIN APP
# ====================
def main():
    # Header
    st.markdown('<h1 class="main-header">🦷 DentAIbot (YOLOv11)</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Hệ thống Chẩn đoán X-quang Nha khoa với AI</p>', 
        unsafe_allow_html=True
    )
    
    # Sidebar
    with st.sidebar:
        st.title("⚙️ Cài đặt")
        
        # Model status
        st.subheader("🤖 YOLOv11 Model")
        if os.path.exists(MODEL_PATH):
            st.success(f"✅ Model: {MODEL_PATH}")
            if st.session_state.yolo_model is None:
                if st.button("🔄 Load Model"):
                    st.session_state.yolo_model = load_yolo_model(MODEL_PATH)
                    st.rerun()
        else:
            st.error(f"❌ Model chưa có")
            st.info("Train model:\n```\npython train_yolo_simple.py\n```")
        
        st.divider()
        
        # LLM + RAG status
        st.subheader("🧠 LLM (Finetuned)")
        s = get_rag_status()
        if s["model_ready"]:
            st.success("✅ Model finetune sẵn sàng")
        else:
            st.error("❌ Chưa có model")
            st.caption(f"Giải nén vào: {s['adapter_path']}/")
        if s["vectordb_ready"]:
            st.success(f"✅ Vector DB: {s['db_chunks']} chunks")
        elif s["pdf_count"] > 0:
            st.warning(f"⏳ {s['pdf_count']} PDF — sẽ build lần đầu chạy")
        else:
            st.error(f"❌ Chưa có PDF trong {s['pdf_dir']}/")
        st.caption(f"💻 {s['device']}")
        
        st.divider()
        
        # Confidence threshold
        st.subheader("🎚️ Confidence Threshold")
        confidence = st.slider(
            "Ngưỡng tin cậy",
            min_value=0.1,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Ngưỡng tối thiểu để hiển thị detection"
        )
        
        # Giải thích
        if confidence < 0.4:
            st.info("🔍 Chế độ: Phát hiện nhiều")
        elif confidence < 0.7:
            st.success("✅ Chế độ: Cân bằng (khuyến nghị)")
        else:
            st.warning("🎯 Chế độ: Chỉ khi rất chắc")
        
        st.divider()
        st.info("💡 Kết quả mang tính tham khảo")
    
    # Main content
    st.subheader("📤 Upload và Phân tích")
    
    uploaded_file = st.file_uploader(
        "Chọn ảnh X-quang",
        type=['jpg', 'jpeg', 'png'],
        help="Upload ảnh X-quang nha khoa"
    )
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.session_state.original_image = image
        
        # 2 cột ngang nhau
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📸 Ảnh Gốc")
            st.image(image)
        
        with col2:
            st.markdown("### 📊 Kết Quả Phân Tích")
            if st.session_state.annotated_image:
                st.image(st.session_state.annotated_image)
            else:
                st.info("👆 Click 'Phân tích' để xem kết quả")
        
        # Analyze button
        if st.button("🔍 Phân tích X-quang", type="primary"):
            with st.spinner("🤖 Đang phân tích với YOLOv11..."):
                detections, annotated_img = detect_dental_issues(image, confidence)
                
                st.session_state.detection_results = detections
                st.session_state.annotated_image = annotated_img
                
                st.success(f"✅ Phát hiện {len(detections)} vùng bất thường!")
                st.rerun()
    
    # Results section
    if st.session_state.detection_results:
        st.divider()
        st.subheader("📋 Chi tiết Kết quả")
        
        df = create_detection_csv(st.session_state.detection_results)
        st.dataframe(df)
        
        # Download CSV
        csv = df.to_csv(index=False, encoding='utf-8-sig')
        st.download_button(
            "⬇️ Tải file CSV",
            data=csv,
            file_name=f"dental_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
        
        # Disease info
        st.divider()
        st.subheader("📖 Thông tin Chi tiết")

        # Group theo loại bệnh — không lặp mỗi bounding box
        grouped = {}
        for det in st.session_state.detection_results:
            cls = det['class']
            if cls not in grouped:
                grouped[cls] = {'confidences': [], 'info': disease_info.get(cls, {})}
            grouped[cls]['confidences'].append(det['confidence'])

        for cls, data in grouped.items():
            info        = data['info']
            confs       = data['confidences']
            count       = len(confs)
            max_conf    = max(confs)
            ten_viet    = info.get('ten_tieng_viet', cls)
            count_label = f" · {count} vị trí" if count > 1 else ""

            with st.expander(f"🔍 {ten_viet} ({max_conf:.1%}){count_label}"):
                st.markdown(f"**Mô tả:** {info.get('mo_ta', 'N/A')}")
                if info.get('trieu_chung'):
                    st.markdown("**Triệu chứng:**")
                    for s in info['trieu_chung']:
                        st.markdown(f"- {s}")
                if info.get('dieu_tri'):
                    st.markdown("**Điều trị:**")
                    for t in info['dieu_tri']:
                        st.markdown(f"- {t}")
    
    # Chatbot section
    st.divider()
    st.subheader("💬 Tư vấn với DentAIbot")
    
    # Display chat với chữ lớn
    for msg in st.session_state.chat_history:
        if msg['role'] == 'user':
            st.markdown(
                f'<div class="chat-message user-message">👤 {msg["content"]}</div>', 
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="chat-message assistant-message">🤖 {msg["content"]}</div>', 
                unsafe_allow_html=True
            )
    
    # Input
    col1, col2 = st.columns([4, 1])
    with col1:
        user_input = st.text_input("Nhập câu hỏi...", key="chat_input", label_visibility="collapsed")
    with col2:
        send_button = st.button("📤 Gửi")
    
    if send_button and user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        
        with st.spinner("🤔 Đang suy nghĩ..."):
            response = chat_with_groq(user_input, st.session_state.detection_results)
        
        if response:
            st.session_state.chat_history.append({"role": "assistant", "content": response})
            st.rerun()
    
    # Quick questions - FIX: Dùng form để trigger rerun
    if st.session_state.detection_results:
        st.caption("Câu hỏi nhanh:")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("❓ Giải thích", key="btn_explain"):
                handle_quick_question("Giải thích kết quả phát hiện được?")
                st.rerun()
        
        with col2:
            if st.button("🏥 Làm gì?", key="btn_action"):
                handle_quick_question("Tôi nên làm gì tiếp theo?")
                st.rerun()
        
        with col3:
            if st.button("🛡️ Phòng ngừa?", key="btn_prevent"):
                handle_quick_question("Cách phòng ngừa hiệu quả?")
                st.rerun()

if __name__ == "__main__":
    main()