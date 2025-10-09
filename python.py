import streamlit as st
import pandas as pd
from google import genai
import json # Sử dụng để parse output của prompt nếu muốn cấu trúc hơn

# --- 1. Cấu hình & Khởi tạo AI ---
# Đảm bảo bạn đã đặt biến môi trường GEMINI_API_KEY
try:
    client = genai.Client()
except Exception as e:
    st.error(f"Lỗi kết nối Gemini API: Vui lòng kiểm tra GEMINI_API_KEY. Chi tiết: {e}")
    client = None

# Danh sách các chỉ tiêu cần thiết để kiểm tra (đơn giản hóa)
REQUIRED_INDICATORS = [
    "Tài sản ngắn hạn", "Tiền mặt", "Hàng tồn kho", "Khoản phải thu",
    "Nợ phải trả", "Nợ ngắn hạn", "Doanh thu", "Chi phí",
    "Tổng tài sản", "Tổng nguồn vốn"
]
# Các chỉ tiêu thuộc Tài sản và Nguồn vốn để tính Tỷ trọng
ASSET_INDICATORS = ["Tài sản ngắn hạn", "Tiền mặt", "Hàng tồn kho", "Khoản phải thu"]
CAPITAL_INDICATORS = ["Nợ phải trả", "Nợ ngắn hạn"] # Có thể mở rộng

# --- 2. Hàm Xử lý Dữ liệu và Tính toán ---

def calculate_financial_metrics(df_input):
    """Tính toán tăng trưởng, tỷ trọng và chỉ số tài chính."""
    df = df_input.copy()
    results = {}
    
    # Chuẩn bị dữ liệu (Lấy giá trị Năm trước và Năm sau theo Chỉ tiêu)
    data = df.set_index('Chỉ tiêu').T.to_dict('list')

    # 1. Tính Tăng trưởng (%)
    df['Tăng trưởng (%)'] = ((df['Năm sau'] - df['Năm trước']) / df['Năm trước']) * 100
    df['Tăng trưởng (%)'] = df['Tăng trưởng (%)'].apply(lambda x: f"{x:.2f}%" if pd.notnull(x) else "")
    
    # 2. Tính Tỷ trọng
    tong_tai_san_nam_sau = data.get("Tổng tài sản", [0, 0])[1]
    tong_nguon_von_nam_sau = data.get("Tổng nguồn vốn", [0, 0])[1]

    def calculate_weight(row):
        indicator = row['Chỉ tiêu']
        value = row['Năm sau']
        if indicator in ASSET_INDICATORS and tong_tai_san_nam_sau != 0:
            return (value / tong_tai_san_nam_sau) * 100
        elif indicator in CAPITAL_INDICATORS and tong_nguon_von_nam_sau != 0:
            return (value / tong_nguon_von_nam_sau) * 100
        return None

    df['Tỷ trọng Năm sau (%)'] = df.apply(calculate_weight, axis=1)
    df['Tỷ trọng Năm sau (%)'] = df['Tỷ trọng Năm sau (%)'].apply(lambda x: f"{x:.2f}%" if pd.notnull(x) else "")

    # 3. Tính Chỉ số Thanh toán Hiện hành (Liquidity Ratio)
    ts_ngan_han_nam_sau = data.get("Tài sản ngắn hạn", [0, 0])[1]
    no_ngan_han_nam_sau = data.get("Nợ ngắn hạn", [0, 0])[1]

    ty_so_thanh_toan = None
    if no_ngan_han_nam_sau != 0:
        ty_so_thanh_toan = ts_ngan_han_nam_sau / no_ngan_han_nam_sau
    
    # Tổng hợp kết quả
    results['calculated_df'] = df
    results['ratios'] = {
        "Tỷ số thanh toán hiện hành (Năm sau)": ty_so_thanh_toan
    }
    
    return results

# --- 3. Hàm Phân tích AI ---

@st.cache_data
def analyze_with_ai(calculated_df, ratios):
    """Sử dụng Gemini để phân tích kết quả tính toán."""
    if not client:
        return "⚠️ Không thể phân tích: Gemini API chưa được thiết lập."

    # Chuyển DataFrame và Ratios thành chuỗi để đưa vào Prompt
    df_string = calculated_df.to_string(index=False)
    ratios_string = "\n".join([f"{k}: {v:.2f}" if v is not None else f"{k}: N/A" for k, v in ratios.items()])
    
    # Xây dựng Prompt
    prompt = f"""
    Bạn là một chuyên gia phân tích tài chính doanh nghiệp.
    Hãy phân tích và đưa ra nhận định về năng lực tài chính của doanh nghiệp dựa trên các dữ liệu sau:

    1. Dữ liệu Tăng trưởng và Tỷ trọng:
    {df_string}

    2. Chỉ số Tài chính quan trọng:
    {ratios_string}

    Nhiệm vụ:
    - **Phân tích Tăng trưởng**: Chỉ ra các chỉ tiêu có mức tăng trưởng hoặc suy giảm đáng kể (ví dụ: Doanh thu, Hàng tồn kho, Nợ). Đánh giá xu hướng.
    - **Phân tích Tỷ trọng**: Nhận xét về sự thay đổi tỷ trọng của các yếu tố (ví dụ: Tài sản ngắn hạn chiếm bao nhiêu % Tổng tài sản).
    - **Phân tích Thanh toán**: Đánh giá Tỷ số thanh toán hiện hành (Tài sản ngắn hạn / Nợ ngắn hạn). Một tỷ lệ lý tưởng thường là 1.5 - 2.0.
    - **Tóm tắt & Khuyến nghị**: Đưa ra kết luận tổng thể về sức khỏe tài chính (Tốt, Ổn định, Cần cải thiện) và các khuyến nghị ngắn gọn cho doanh nghiệp.

    Trả lời bằng tiếng Việt, trình bày chuyên nghiệp dưới dạng các mục gạch đầu dòng và đoạn văn.
    """
    
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash', # Model phù hợp cho tác vụ phân tích và giải thích
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"⚠️ Lỗi trong quá trình gọi Gemini API: {e}"

# --- 4. Giao diện Streamlit ---

st.set_page_config(
    page_title="Phân tích Tài chính Doanh nghiệp (AI-Powered)",
    layout="wide"
)

st.title("💰 Phân tích Tài chính Doanh nghiệp - Tích hợp AI")
st.markdown("Công cụ tự động hóa việc tính toán các chỉ số và sử dụng AI để giải thích kết quả.")

# Sidebar - Nơi Tải Dữ liệu và Thiết lập
with st.sidebar:
    st.header("1. Tải Dữ liệu Báo cáo")
    uploaded_file = st.file_uploader(
        "Tải lên tệp CSV hoặc Excel (xlsx/xls)", 
        type=["csv", "xlsx", "xls"],
        help="Tệp phải có 3 cột: Chỉ tiêu, Năm trước, Năm sau."
    )
    
    st.markdown("---")
    st.caption("Ứng dụng này sử dụng **Gemini 2.5 Flash** để phân tích.")

if uploaded_file is not None:
    try:
        # Đọc dữ liệu
        if uploaded_file.name.endswith('.csv'):
            df_raw = pd.read_csv(uploaded_file)
        else: # Excel
            df_raw = pd.read_excel(uploaded_file)
        
        # Tiền xử lý và chuẩn hóa cột
        df_raw.columns = ['Chỉ tiêu', 'Năm trước', 'Năm sau'] # Giả định người dùng tuân thủ cấu trúc
        # Chuyển đổi các cột số sang dạng số (loại bỏ ký tự phân cách nếu có)
        df_raw['Năm trước'] = pd.to_numeric(df_raw['Năm trước'], errors='coerce')
        df_raw['Năm sau'] = pd.to_numeric(df_raw['Năm sau'], errors='coerce')
        
        # Kiểm tra sự tồn tại của các chỉ tiêu chính
        missing_indicators = [ind for ind in REQUIRED_INDICATORS if ind not in df_raw['Chỉ tiêu'].tolist()]
        
        if missing_indicators:
            st.warning(f"Dữ liệu có thể thiếu các chỉ tiêu quan trọng: {', '.join(missing_indicators)}. Vui lòng kiểm tra lại file tải lên.")
            
        # Thực hiện tính toán
        calculation_results = calculate_financial_metrics(df_raw)
        calculated_df = calculation_results['calculated_df']
        ratios = calculation_results['ratios']
        
        st.success("Tải lên và Tính toán thành công!")

        # --- 5. Kết quả Hiển thị (P) ---
        
        # Nút 1: Hiển thị Bảng Dữ liệu Gốc
        st.subheader("Bảng 1: Dữ liệu Báo cáo Tài chính Gốc")
        if st.button("Hiển thị Dữ liệu Gốc"):
             st.dataframe(df_raw, use_container_width=True)
        
        st.markdown("---")
        
        # Nút 2: Hiển thị Kết quả Phân tích Tăng trưởng, Tỷ trọng, Chỉ số
        st.subheader("Bảng 2: Kết quả Phân tích Tăng trưởng & Tỷ trọng")
        if st.button("Hiển thị Kết quả Tính toán"):
            st.dataframe(calculated_df, use_container_width=True)
            
            st.markdown("#### Các Chỉ số Tài chính Chính")
            ratios_df = pd.DataFrame(list(ratios.items()), columns=['Chỉ số', 'Giá trị'])
            # Định dạng giá trị
            ratios_df['Giá trị'] = ratios_df['Giá trị'].apply(lambda x: f"{x:.2f}" if x is not None else "N/A")
            st.table(ratios_df)
            
        st.markdown("---")

        # Nút 3: Hiển thị Kết quả AI Phân tích
        st.subheader("Bảng 3: Nhận định Chuyên sâu từ AI (Gemini)")
        if st.button("Nhận định AI"):
            with st.spinner('Đang yêu cầu Gemini phân tích dữ liệu...'):
                ai_analysis = analyze_with_ai(calculated_df, ratios)
                st.markdown(ai_analysis)

        st.markdown("---")
        st.caption("Kiểm tra kết quả: ✅ Lấy dữ liệu | ✅ Tính các phân tích | ✅ AI tạo ra kết quả")

    except Exception as e:
        st.error(f"Đã xảy ra lỗi khi xử lý tệp: {e}")
        st.info("Vui lòng đảm bảo tệp tải lên có cấu trúc 3 cột: **Chỉ tiêu, Năm trước, Năm sau**.")
else:
    st.info("Vui lòng tải lên một tệp Báo cáo Tài chính để bắt đầu phân tích.")
