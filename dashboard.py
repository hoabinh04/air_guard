"""
Dashboard Semi-Supervised Learning - MiniProject2
Nguyễn Hòa Bình - KHMT

Streamlit dashboard để visualize kết quả Self-Training và Co-Training
trên bộ dữ liệu chất lượng không khí Beijing.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from pathlib import Path

# =============================================================================
# CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="Semi-Supervised Learning Dashboard",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# AQI Classes with colors
AQI_CLASSES = ["Good", "Moderate", "Unhealthy_for_Sensitive_Groups", 
               "Unhealthy", "Very_Unhealthy", "Hazardous"]
AQI_COLORS = {
    "Good": "#00E400",
    "Moderate": "#FFFF00", 
    "Unhealthy_for_Sensitive_Groups": "#FF7E00",
    "Unhealthy": "#FF0000",
    "Very_Unhealthy": "#8F3F97",
    "Hazardous": "#7E0023"
}

# =============================================================================
# DATA LOADING FUNCTIONS
# =============================================================================
@st.cache_data
def load_baseline_metrics():
    """Load baseline metrics from JSON"""
    path = DATA_DIR / "metrics.json"
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None

@st.cache_data
def load_self_training_summary():
    """Load self-training summary from JSON"""
    path = DATA_DIR / "self_training_summary.json"
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None

@st.cache_data
def load_co_training_summary():
    """Load co-training summary from JSON"""
    path = DATA_DIR / "co_training_summary.json"
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None

@st.cache_data
def load_config_comparison():
    """Load config comparison summary"""
    path = DATA_DIR / "config_comparison_summary.json"
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None

@st.cache_data
def load_metrics_self_training():
    """Load detailed self-training metrics"""
    path = DATA_DIR / "metrics_self_training.json"
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None

@st.cache_data
def load_metrics_co_training():
    """Load detailed co-training metrics"""
    path = DATA_DIR / "metrics_co_training.json"
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None

@st.cache_data
def load_label_propagation_summary():
    """Load Label Propagation/Spreading summary"""
    path = DATA_DIR / "label_propagation_summary.json"
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None

@st.cache_data
def load_flexmatch_summary():
    """Load FlexMatch-lite summary"""
    path = DATA_DIR / "flexmatch_summary.json"
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None

# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================
def create_metric_card(title, value, delta=None, delta_color="normal"):
    """Create a metric card with optional delta"""
    if delta is not None:
        st.metric(title, f"{value:.2%}", f"{delta:+.2%}", delta_color=delta_color)
    else:
        st.metric(title, f"{value:.2%}")

def create_tau_comparison_chart(tau_data):
    """Create τ comparison chart"""
    df = pd.DataFrame(tau_data)
    
    # Find tau column - could be 'τ', 'tau', 'Ï„' (encoding issue), or unicode
    tau_col = None
    for col in df.columns:
        col_lower = col.lower() if isinstance(col, str) else str(col)
        if col in ['τ', 'tau', '\u03c4', 'Ï„'] or 'tau' in col_lower:
            tau_col = col
            break
    
    if tau_col is None:
        # Fallback: use first column (should be tau)
        tau_col = df.columns[0]
    
    df = df[df[tau_col] != 'Baseline']
    df['tau_val'] = df[tau_col].astype(float)
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig.add_trace(
        go.Scatter(x=df['tau_val'], y=df['Accuracy'], name='Accuracy',
                   mode='lines+markers', line=dict(color='#636EFA', width=3),
                   marker=dict(size=10)),
        secondary_y=False
    )
    
    fig.add_trace(
        go.Scatter(x=df['tau_val'], y=df['F1-macro'], name='F1-macro',
                   mode='lines+markers', line=dict(color='#EF553B', width=3),
                   marker=dict(size=10)),
        secondary_y=True
    )
    
    # Highlight best tau
    best_idx = df['F1-macro'].idxmax()
    best_tau = df.loc[best_idx, 'tau_val']
    best_f1 = df.loc[best_idx, 'F1-macro']
    
    fig.add_annotation(
        x=best_tau, y=best_f1,
        text=f"Best: τ={best_tau}",
        showarrow=True, arrowhead=2,
        yref="y2"
    )
    
    fig.update_layout(
        title="📊 Ảnh hưởng của ngưỡng τ đến hiệu suất",
        xaxis_title="Ngưỡng τ (Confidence Threshold)",
        height=450,
        hovermode="x unified"
    )
    fig.update_yaxes(title_text="Accuracy", secondary_y=False)
    fig.update_yaxes(title_text="F1-macro", secondary_y=True)
    
    return fig

def create_algorithm_comparison_chart(algo_data):
    """Create algorithm comparison bar chart"""
    df = pd.DataFrame(algo_data)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Accuracy',
        x=df['Algorithm'],
        y=df['Accuracy'],
        marker_color='#636EFA',
        text=[f"{v:.2%}" for v in df['Accuracy']],
        textposition='outside'
    ))
    
    fig.add_trace(go.Bar(
        name='F1-macro',
        x=df['Algorithm'],
        y=df['F1-macro'],
        marker_color='#EF553B',
        text=[f"{v:.2%}" for v in df['F1-macro']],
        textposition='outside'
    ))
    
    fig.update_layout(
        title="🔬 So sánh các thuật toán",
        xaxis_title="Thuật toán",
        yaxis_title="Score",
        barmode='group',
        height=450,
        yaxis=dict(range=[0, 0.7])
    )
    
    return fig

def create_labeled_fraction_chart(labeled_data):
    """Create labeled fraction comparison chart"""
    df = pd.DataFrame(labeled_data)
    df = df[df['Labeled %'] != 'Baseline (full)']
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig.add_trace(
        go.Bar(x=df['Labeled %'], y=df['n_labeled'], name='Số mẫu labeled',
               marker_color='#00CC96', opacity=0.7),
        secondary_y=False
    )
    
    fig.add_trace(
        go.Scatter(x=df['Labeled %'], y=df['F1-macro'], name='F1-macro',
                   mode='lines+markers', line=dict(color='#EF553B', width=3),
                   marker=dict(size=12)),
        secondary_y=True
    )
    
    fig.update_layout(
        title="📈 Ảnh hưởng của kích thước tập labeled",
        height=450,
        hovermode="x unified"
    )
    fig.update_yaxes(title_text="Số mẫu labeled", secondary_y=False)
    fig.update_yaxes(title_text="F1-macro", secondary_y=True)
    
    return fig

def create_method_comparison_radar(baseline, self_training, co_training):
    """Create radar chart comparing methods"""
    categories = ['Accuracy', 'F1-macro', 'Cải thiện\nMinority Class', 
                  'Stability', 'Training Speed']
    
    # Calculate scores (normalized)
    baseline_scores = [
        baseline.get('accuracy', 0.6) * 100,
        baseline.get('f1_macro', 0.47) * 100,
        30,  # Baseline doesn't improve minority
        100,  # Most stable
        100   # Fastest
    ]
    
    self_training_scores = [
        self_training.get('accuracy', 0.59) * 100,
        self_training.get('f1_macro', 0.53) * 100,
        80,  # Good minority improvement
        80,   # Quite stable
        70    # Medium speed
    ]
    
    co_training_scores = [
        co_training.get('accuracy', 0.53) * 100,
        co_training.get('f1_macro', 0.40) * 100,
        40,  # Poor minority improvement
        50,   # Less stable
        50    # Slower
    ]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=baseline_scores,
        theta=categories,
        fill='toself',
        name='Baseline',
        line_color='#636EFA'
    ))
    
    fig.add_trace(go.Scatterpolar(
        r=self_training_scores,
        theta=categories,
        fill='toself',
        name='Self-Training',
        line_color='#00CC96'
    ))
    
    fig.add_trace(go.Scatterpolar(
        r=co_training_scores,
        theta=categories,
        fill='toself',
        name='Co-Training',
        line_color='#EF553B'
    ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=True,
        title="🎯 So sánh tổng quan các phương pháp",
        height=500
    )
    
    return fig

def create_class_improvement_chart(baseline_report, method_report, method_name):
    """Create class-wise improvement chart"""
    classes = AQI_CLASSES
    
    baseline_f1 = [baseline_report.get(c, {}).get('f1-score', 0) * 100 for c in classes]
    method_f1 = [method_report.get(c, {}).get('f1-score', 0) * 100 for c in classes]
    improvement = [m - b for m, b in zip(method_f1, baseline_f1)]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Baseline',
        x=classes,
        y=baseline_f1,
        marker_color=[AQI_COLORS.get(c, '#888') for c in classes],
        opacity=0.6
    ))
    
    fig.add_trace(go.Bar(
        name=method_name,
        x=classes,
        y=method_f1,
        marker_color=[AQI_COLORS.get(c, '#888') for c in classes],
        opacity=0.9
    ))
    
    fig.update_layout(
        title=f"📊 F1-score theo từng lớp AQI ({method_name} vs Baseline)",
        xaxis_title="Lớp AQI",
        yaxis_title="F1-score (%)",
        barmode='group',
        height=450
    )
    
    return fig, improvement

# =============================================================================
# MAIN DASHBOARD
# =============================================================================
def main():
    # Header
    st.title("🌬️ Semi-Supervised Learning Dashboard")
    st.markdown("""
    **MiniProject2 - Khai phá Dữ liệu**  
    *Phân loại chất lượng không khí Beijing sử dụng Self-Training và Co-Training*
    """)
    
    st.divider()
    
    # Load data
    baseline = load_baseline_metrics()
    self_training = load_self_training_summary()
    co_training = load_co_training_summary()
    config_comparison = load_config_comparison()
    metrics_st = load_metrics_self_training()
    metrics_ct = load_metrics_co_training()
    
    # Load advanced methods data
    label_prop = load_label_propagation_summary()
    flexmatch = load_flexmatch_summary()
    
    # Sidebar
    st.sidebar.title("📌 Navigation")
    page = st.sidebar.radio(
        "Chọn trang:",
        ["🏠 Tổng quan", "📈 Self-Training", "🔄 Co-Training", 
         "⚖️ So sánh tham số", "🌐 Label Propagation", "🚀 FlexMatch-lite",
         "📊 Kết luận"]
    )
    
    st.sidebar.divider()
    st.sidebar.markdown("### 📋 Thông tin Dataset")
    if baseline:
        st.sidebar.metric("Số mẫu train", f"{baseline.get('n_train', 0):,}")
        st.sidebar.metric("Số mẫu test", f"{baseline.get('n_test', 0):,}")
        st.sidebar.metric("Cutoff date", baseline.get('cutoff', 'N/A')[:10])
    
    # ==========================================================================
    # PAGE: OVERVIEW
    # ==========================================================================
    if page == "🏠 Tổng quan":
        st.header("🏠 Tổng quan dự án")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 🎯 Mục tiêu
            Sử dụng **Semi-Supervised Learning** để phân loại chất lượng không khí 
            (AQI) thành 6 lớp dựa trên dữ liệu Beijing Multi-Site Air Quality.
            
            ### 📊 Các lớp AQI
            """)
            
            for cls in AQI_CLASSES:
                color = AQI_COLORS.get(cls, "#888")
                st.markdown(f"<span style='color:{color}'>●</span> **{cls}**", 
                           unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            ### 🔬 Phương pháp đã thử nghiệm
            
            1. **Self-Training**: 
               - Sử dụng pseudo-labels với ngưỡng τ
               - Thử nghiệm τ ∈ {0.80, 0.85, 0.90, 0.95, 0.99}
               
            2. **Co-Training**:
               - 2 views: Measurement features vs Context features
               - Học song song từ hai góc nhìn
            """)
        
        st.divider()
        
        # Key metrics comparison
        st.subheader("📊 So sánh kết quả chính")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### 🔵 Baseline")
            if baseline:
                create_metric_card("Accuracy", baseline.get('accuracy', 0))
                create_metric_card("F1-macro", baseline.get('f1_macro', 0))
        
        with col2:
            st.markdown("#### 🟢 Self-Training (τ=0.9)")
            if self_training:
                st_acc = self_training.get('self_training', {}).get('accuracy', 0)
                st_f1 = self_training.get('self_training', {}).get('f1_macro', 0)
                imp = self_training.get('improvement', {})
                create_metric_card("Accuracy", st_acc, imp.get('accuracy', 0))
                create_metric_card("F1-macro", st_f1, imp.get('f1_macro', 0))
        
        with col3:
            st.markdown("#### 🔴 Co-Training")
            if co_training:
                ct_acc = co_training.get('co_training', {}).get('accuracy', 0)
                ct_f1 = co_training.get('co_training', {}).get('f1_macro', 0)
                vs_base = co_training.get('vs_baseline', {})
                create_metric_card("Accuracy", ct_acc, vs_base.get('accuracy', 0), 
                                  delta_color="inverse")
                create_metric_card("F1-macro", ct_f1, vs_base.get('f1_macro', 0),
                                  delta_color="inverse")
        
        # Radar chart
        if baseline and self_training and co_training:
            st.plotly_chart(
                create_method_comparison_radar(
                    baseline,
                    self_training.get('self_training', {}),
                    co_training.get('co_training', {})
                ),
                use_container_width=True
            )
    
    # ==========================================================================
    # PAGE: SELF-TRAINING
    # ==========================================================================
    elif page == "📈 Self-Training":
        st.header("📈 Self-Training Analysis")
        
        if self_training:
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Best τ", f"{self_training.get('best_tau', 0.9)}")
            with col2:
                imp = self_training.get('improvement', {})
                st.metric("F1 Improvement", f"{imp.get('f1_macro', 0):+.2%}")
            with col3:
                st_metrics = self_training.get('self_training', {})
                st.metric("Final F1-macro", f"{st_metrics.get('f1_macro', 0):.2%}")
            with col4:
                st.metric("Final Accuracy", f"{st_metrics.get('accuracy', 0):.2%}")
            
            st.divider()
            
            # Tau comparison
            if config_comparison and 'tau_comparison' in config_comparison:
                st.subheader("🔍 So sánh các ngưỡng τ")
                
                fig = create_tau_comparison_chart(config_comparison['tau_comparison'])
                st.plotly_chart(fig, use_container_width=True)
                
                # Table
                df_tau = pd.DataFrame(config_comparison['tau_comparison'])
                df_tau_display = df_tau.copy()
                df_tau_display['Accuracy'] = df_tau_display['Accuracy'].apply(lambda x: f"{x:.2%}")
                df_tau_display['F1-macro'] = df_tau_display['F1-macro'].apply(lambda x: f"{x:.2%}")
                df_tau_display['vs Baseline (F1)'] = df_tau_display['vs Baseline (F1)'].apply(lambda x: f"{x:+.2%}")
                
                st.dataframe(df_tau_display, use_container_width=True, hide_index=True)
            
            # Class-wise improvement
            if metrics_st and baseline:
                st.subheader("📊 Cải thiện theo từng lớp AQI")
                
                fig, improvements = create_class_improvement_chart(
                    baseline.get('report', {}),
                    metrics_st.get('report', {}),
                    "Self-Training"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Highlight Good class improvement
                st.info("""
                💡 **Điểm nổi bật**: Lớp "Good" cải thiện từ 0% → ~49% F1-score!  
                Self-Training giúp mô hình học được các lớp thiểu số (minority classes).
                """)
        else:
            st.warning("⚠️ Không tìm thấy dữ liệu Self-Training. Hãy chạy notebook 3.2.1 trước.")
    
    # ==========================================================================
    # PAGE: CO-TRAINING
    # ==========================================================================
    elif page == "🔄 Co-Training":
        st.header("🔄 Co-Training Analysis")
        
        if co_training:
            # Summary metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Accuracy", 
                         f"{co_training.get('co_training', {}).get('accuracy', 0):.2%}",
                         f"{co_training.get('vs_baseline', {}).get('accuracy', 0):+.2%}",
                         delta_color="inverse")
            with col2:
                st.metric("F1-macro", 
                         f"{co_training.get('co_training', {}).get('f1_macro', 0):.2%}",
                         f"{co_training.get('vs_baseline', {}).get('f1_macro', 0):+.2%}",
                         delta_color="inverse")
            with col3:
                vs_st = co_training.get('vs_self_training', {})
                st.metric("vs Self-Training (F1)",
                         f"{vs_st.get('f1_macro', 0):+.2%}",
                         delta_color="inverse")
            
            st.divider()
            
            # View configuration
            st.subheader("👁️ Cấu hình 2 Views")
            
            config = co_training.get('config', {})
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### View 1: Measurement Features")
                view1_cols = config.get('view1_cols', [])
                st.markdown(f"**{len(view1_cols)} features:**")
                st.code(", ".join(view1_cols[:10]) + ("..." if len(view1_cols) > 10 else ""))
                
            with col2:
                st.markdown("#### View 2: Context Features")
                view2_cols = config.get('view2_cols', [])
                st.markdown(f"**{len(view2_cols)} features:**")
                st.code(", ".join(view2_cols))
            
            # Why Co-Training failed
            st.divider()
            st.subheader("❓ Tại sao Co-Training kém hiệu quả?")
            
            st.error("""
            **Phân tích nguyên nhân:**
            
            1. **Views không độc lập**: View 1 (measurements) và View 2 (context) có tương quan
               - Temporal patterns ảnh hưởng cả hai views
               - Điều kiện cho Co-Training bị vi phạm
            
            2. **Mất cân bằng sức mạnh**: 
               - View 1: 42 features → classifier mạnh
               - View 2: 10 features → classifier yếu
               - View 2 không đủ khả năng để dạy View 1
            
            3. **max_new_per_iter quá nhỏ**: 500 samples/iter có thể không đủ
            """)
            
            # Class-wise comparison
            if metrics_ct and baseline:
                st.subheader("📊 So sánh theo từng lớp AQI")
                
                fig, _ = create_class_improvement_chart(
                    baseline.get('report', {}),
                    metrics_ct.get('report', {}),
                    "Co-Training"
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("⚠️ Không tìm thấy dữ liệu Co-Training. Hãy chạy notebook 3.2.2 trước.")
    
    # ==========================================================================
    # PAGE: PARAMETER COMPARISON
    # ==========================================================================
    elif page == "⚖️ So sánh tham số":
        st.header("⚖️ So sánh các cấu hình/tham số")
        
        if config_comparison:
            tab1, tab2, tab3 = st.tabs(["🎚️ Ngưỡng τ", "📊 Labeled Size", "🤖 Algorithms"])
            
            # Tab 1: Tau comparison
            with tab1:
                st.subheader("Ảnh hưởng của ngưỡng confidence τ")
                
                if 'tau_comparison' in config_comparison:
                    fig = create_tau_comparison_chart(config_comparison['tau_comparison'])
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown("""
                    ### 📌 Nhận xét:
                    
                    | τ range | Đặc điểm | Kết quả |
                    |---------|----------|---------|
                    | **0.80-0.85** | Gán nhiều pseudo-labels, tiêu chuẩn thấp | F1 ~ 51-52% |
                    | **0.90** | Cân bằng số lượng vs chất lượng | **F1 ~ 53.4%** (tốt nhất) |
                    | **0.95-0.99** | Chỉ gán mẫu rất chắc chắn | F1 ~ 52-53% |
                    
                    ✅ **Kết luận**: τ = 0.90 là "sweet spot" cho dataset này
                    """)
            
            # Tab 2: Labeled fraction
            with tab2:
                st.subheader("Ảnh hưởng của kích thước tập labeled")
                
                if 'labeled_fraction_comparison' in config_comparison:
                    fig = create_labeled_fraction_chart(config_comparison['labeled_fraction_comparison'])
                    st.plotly_chart(fig, use_container_width=True)
                    
                    df_labeled = pd.DataFrame(config_comparison['labeled_fraction_comparison'])
                    st.dataframe(df_labeled, use_container_width=True, hide_index=True)
                    
                    st.markdown("""
                    ### 📌 Nhận xét:
                    
                    - **Labeled ít (5%)**: Mô hình ban đầu yếu → pseudo-labels kém
                    - **Labeled vừa (10-15%)**: Balance tốt, self-training hiệu quả
                    - **Labeled nhiều (20%)**: Mô hình mạnh nhưng ít room để cải thiện
                    
                    ✅ **Kết luận**: Self-training phù hợp nhất khi có ~10-20% labeled data
                    """)
            
            # Tab 3: Algorithm comparison
            with tab3:
                st.subheader("So sánh thuật toán base classifier")
                
                if 'algorithm_comparison' in config_comparison:
                    fig = create_algorithm_comparison_chart(config_comparison['algorithm_comparison'])
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown("""
                    ### 📌 Nhận xét:
                    
                    | Thuật toán | Ưu điểm | Nhược điểm | F1-macro |
                    |------------|---------|------------|----------|
                    | **HistGradientBoosting** | Boosting, tốt với tabular data | Training chậm hơn | **53.43%** |
                    | **RandomForest** | Robust, interpretable | Bagging ít hiệu quả | 43.59% |
                    
                    ✅ **Kết luận**: HistGradientBoosting cho kết quả tốt hơn +9.84%
                    """)
                    
            # Best settings summary
            st.divider()
            st.subheader("🏆 Cấu hình tối ưu")
            
            best = config_comparison.get('best_settings', {})
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Best τ", best.get('best_tau', 0.9))
            with col2:
                st.metric("Best Labeled Fraction", f"{best.get('best_labeled_frac', 0.2):.0%}")
            with col3:
                st.metric("Best Algorithm", best.get('best_algorithm', 'HistGB'))
        else:
            st.warning("⚠️ Không tìm thấy dữ liệu so sánh. Hãy chạy notebook 3.2.3 trước.")
    
    # ==========================================================================
    # PAGE: LABEL PROPAGATION
    # ==========================================================================
    elif page == "🌐 Label Propagation":
        st.header("🌐 Label Propagation / Label Spreading")
        
        st.markdown("""
        **Phương pháp Graph-based Semi-Supervised Learning**
        
        - **Label Propagation**: Truyền labels qua đồ thị dựa trên similarity giữa các điểm dữ liệu
        - **Label Spreading**: Phiên bản cải tiến với tham số α kiểm soát mức độ "clamping"
        """)
        
        if label_prop:
            st.divider()
            
            # Summary metrics
            st.subheader("📊 Kết quả thử nghiệm")
            
            # Build experiments from actual JSON structure
            exp_data = []
            
            # Label Propagation methods
            if 'label_propagation_knn' in label_prop:
                exp_data.append({
                    'Method': 'Label Propagation (KNN)',
                    'Accuracy': label_prop['label_propagation_knn'].get('accuracy', 0),
                    'F1-macro': label_prop['label_propagation_knn'].get('f1_macro', 0),
                    'Kernel': 'KNN',
                    'Alpha': 'N/A'
                })
            if 'label_propagation_rbf' in label_prop:
                exp_data.append({
                    'Method': 'Label Propagation (RBF)',
                    'Accuracy': label_prop['label_propagation_rbf'].get('accuracy', 0),
                    'F1-macro': label_prop['label_propagation_rbf'].get('f1_macro', 0),
                    'Kernel': 'RBF',
                    'Alpha': 'N/A'
                })
            if 'label_spreading_knn' in label_prop:
                exp_data.append({
                    'Method': 'Label Spreading (KNN)',
                    'Accuracy': label_prop['label_spreading_knn'].get('accuracy', 0),
                    'F1-macro': label_prop['label_spreading_knn'].get('f1_macro', 0),
                    'Kernel': 'KNN',
                    'Alpha': '0.2'
                })
            if 'label_spreading_rbf' in label_prop:
                exp_data.append({
                    'Method': 'Label Spreading (RBF)',
                    'Accuracy': label_prop['label_spreading_rbf'].get('accuracy', 0),
                    'F1-macro': label_prop['label_spreading_rbf'].get('f1_macro', 0),
                    'Kernel': 'RBF',
                    'Alpha': '0.2'
                })
            
            if exp_data:
                df_exp = pd.DataFrame(exp_data)
                
                # Metrics cards - best method
                best_method = label_prop.get('best_label_spreading', {})
                best_name = f"Label Spreading (α={best_method.get('alpha', 0.1)})"
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Best Method", best_name)
                with col2:
                    st.metric("Best Accuracy", f"{best_method.get('accuracy', 0):.2%}")
                with col3:
                    st.metric("Best F1-macro", f"{best_method.get('f1_macro', 0):.2%}")
                with col4:
                    baseline_f1 = 0.4715
                    best_f1 = best_method.get('f1_macro', 0)
                    st.metric("vs Baseline", f"{best_f1 - baseline_f1:+.2%}", delta_color="inverse")
                
                st.divider()
                
                # Bar chart comparison
                st.subheader("📈 So sánh các phương pháp")
                
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    name='Accuracy',
                    x=df_exp['Method'],
                    y=df_exp['Accuracy'],
                    marker_color='#636EFA',
                    text=[f"{v:.1%}" for v in df_exp['Accuracy']],
                    textposition='outside'
                ))
                fig.add_trace(go.Bar(
                    name='F1-macro',
                    x=df_exp['Method'],
                    y=df_exp['F1-macro'],
                    marker_color='#EF553B',
                    text=[f"{v:.1%}" for v in df_exp['F1-macro']],
                    textposition='outside'
                ))
                
                # Add baseline line
                fig.add_hline(y=0.4715, line_dash="dash", line_color="gray",
                             annotation_text="Baseline F1")
                fig.add_hline(y=0.5343, line_dash="dash", line_color="green",
                             annotation_text="Self-Training F1")
                
                fig.update_layout(
                    title="So sánh Label Propagation / Label Spreading",
                    barmode='group',
                    height=450,
                    yaxis=dict(range=[0, 0.7])
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Detailed table
                df_display = df_exp.copy()
                df_display['Accuracy'] = df_display['Accuracy'].apply(lambda x: f"{x:.2%}")
                df_display['F1-macro'] = df_display['F1-macro'].apply(lambda x: f"{x:.2%}")
                st.dataframe(df_display, use_container_width=True, hide_index=True)
            
            # Alpha experiment - use alpha_experiments (list)
            alpha_exp = label_prop.get('alpha_experiments', [])
            if alpha_exp:
                st.divider()
                st.subheader("🔬 Thử nghiệm tham số α (Label Spreading)")
                
                # alpha_exp is a list of dicts
                alpha_data = []
                for item in alpha_exp:
                    alpha_data.append({
                        'Alpha': float(item.get('alpha', 0)),
                        'Accuracy': item.get('accuracy', 0),
                        'F1-macro': item.get('f1_macro', 0)
                    })
                
                if alpha_data:
                    df_alpha = pd.DataFrame(alpha_data).sort_values('Alpha')
                    
                    fig = make_subplots(specs=[[{"secondary_y": True}]])
                    fig.add_trace(
                        go.Scatter(x=df_alpha['Alpha'], y=df_alpha['Accuracy'], 
                                   name='Accuracy', mode='lines+markers',
                                   line=dict(color='#636EFA', width=3)),
                        secondary_y=False
                    )
                    fig.add_trace(
                        go.Scatter(x=df_alpha['Alpha'], y=df_alpha['F1-macro'], 
                                   name='F1-macro', mode='lines+markers',
                                   line=dict(color='#EF553B', width=3)),
                        secondary_y=True
                    )
                    
                    fig.update_layout(
                        title="Ảnh hưởng của α trong Label Spreading",
                        xaxis_title="Alpha (α)",
                        height=400
                    )
                    fig.update_yaxes(title_text="Accuracy", secondary_y=False)
                    fig.update_yaxes(title_text="F1-macro", secondary_y=True)
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.info("""
                    **α (alpha)** kiểm soát mức độ "clamping":
                    - α nhỏ → Labels gốc được giữ chặt hơn
                    - α lớn → Labels được phép thay đổi nhiều hơn theo neighbors
                    """)
            
            # Analysis
            st.divider()
            st.subheader("📝 Phân tích")
            
            analysis = label_prop.get('analysis', {})
            
            st.error(f"""
            **Tại sao Graph-based methods kém hơn Self-Training?**
            
            1. **Cluster Assumption không thỏa mãn**: 
               - Dữ liệu time-series không hình thành clusters rõ ràng trong feature space
               - Các mẫu gần nhau về features không nhất thiết cùng class
            
            2. **Độ phức tạp O(n²-n³)**: 
               - Phải giới hạn sample size (~10K) do memory constraint
               - Không tận dụng được toàn bộ ~400K unlabeled samples
            
            3. **Thiếu temporal context**: 
               - Graph-based methods không capture được time dependencies
               - Self-Training với HistGB tận dụng được các patterns tốt hơn
            """)
        else:
            st.warning("⚠️ Không tìm thấy dữ liệu Label Propagation. Hãy chạy notebook 3.2.4 trước.")
    
    # ==========================================================================
    # PAGE: FLEXMATCH-LITE
    # ==========================================================================
    elif page == "🚀 FlexMatch-lite":
        st.header("🚀 FlexMatch-lite: Dynamic Threshold + Focal Loss")
        
        st.markdown("""
        **Advanced Semi-Supervised Learning với:**
        
        - **Dynamic Threshold theo lớp**: τ_c(t) = AvgConf_c(t) × τ_base
        - **Focal Loss**: L_focal = -α(1-p_t)^γ × log(p_t)
        """)
        
        if flexmatch:
            st.divider()
            
            # Summary metrics
            st.subheader("📊 Kết quả")
            
            fm_metrics = flexmatch.get('flexmatch', {})
            fixed_metrics = flexmatch.get('fixed_threshold', {})
            baseline_metrics = flexmatch.get('baseline', {})
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("τ_base", fm_metrics.get('tau_base', 0.7))
            with col2:
                st.metric("Focal γ", fm_metrics.get('focal_gamma', 2.0))
            with col3:
                st.metric("Accuracy", f"{fm_metrics.get('accuracy', 0):.2%}")
            with col4:
                st.metric("F1-macro", f"{fm_metrics.get('f1_macro', 0):.2%}")
            
            st.divider()
            
            # Comparison chart
            st.subheader("📈 So sánh với các phương pháp khác")
            
            methods = ['Baseline', 'Fixed τ=0.9', 'FlexMatch-lite']
            accuracies = [
                baseline_metrics.get('accuracy', 0),
                fixed_metrics.get('accuracy', 0),
                fm_metrics.get('accuracy', 0)
            ]
            f1_scores = [
                baseline_metrics.get('f1_macro', 0),
                fixed_metrics.get('f1_macro', 0),
                fm_metrics.get('f1_macro', 0)
            ]
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name='Accuracy',
                x=methods,
                y=accuracies,
                marker_color='#636EFA',
                text=[f"{v:.1%}" for v in accuracies],
                textposition='outside'
            ))
            fig.add_trace(go.Bar(
                name='F1-macro',
                x=methods,
                y=f1_scores,
                marker_color='#EF553B',
                text=[f"{v:.1%}" for v in f1_scores],
                textposition='outside'
            ))
            
            fig.update_layout(
                title="So sánh FlexMatch-lite với Baseline và Fixed Threshold",
                barmode='group',
                height=450,
                yaxis=dict(range=[0, 1.1])
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Per-class comparison
            st.divider()
            st.subheader("📊 F1-score theo từng lớp AQI")
            
            per_class = flexmatch.get('per_class_f1', {})
            
            if per_class:
                class_data = []
                for cls in AQI_CLASSES:
                    cls_metrics = per_class.get(cls, {})
                    class_data.append({
                        'Class': cls,
                        'Baseline': cls_metrics.get('baseline', 0),
                        'Fixed τ': cls_metrics.get('fixed', 0),
                        'FlexMatch': cls_metrics.get('flexmatch', 0)
                    })
                
                df_class = pd.DataFrame(class_data)
                
                fig = go.Figure()
                colors_bars = ['#636EFA', '#00CC96', '#EF553B']
                for i, method in enumerate(['Baseline', 'Fixed τ', 'FlexMatch']):
                    fig.add_trace(go.Bar(
                        name=method,
                        x=df_class['Class'],
                        y=df_class[method],
                        marker_color=colors_bars[i],
                        text=[f"{v:.0%}" for v in df_class[method]],
                        textposition='outside'
                    ))
                
                fig.update_layout(
                    title="F1-score theo từng lớp AQI",
                    barmode='group',
                    height=450,
                    yaxis=dict(range=[0, 1.1]),
                    xaxis_tickangle=-45
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Display table
                df_display = df_class.copy()
                for col in ['Baseline', 'Fixed τ', 'FlexMatch']:
                    df_display[col] = df_display[col].apply(lambda x: f"{x:.2%}")
                st.dataframe(df_display, use_container_width=True, hide_index=True)
            
            # Training dynamics
            history = flexmatch.get('history', {})
            if history and 'iteration' in history:
                st.divider()
                st.subheader("📈 Training Dynamics")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # F1 over iterations
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=history['iteration'],
                        y=history.get('test_f1', []),
                        mode='lines+markers',
                        name='Test F1',
                        line=dict(color='#EF553B', width=3)
                    ))
                    fig.update_layout(
                        title="F1-macro qua các iteration",
                        xaxis_title="Iteration",
                        yaxis_title="F1-macro",
                        height=350
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # New pseudo-labels per iteration
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=history['iteration'],
                        y=history.get('n_new', []),
                        marker_color='#00CC96'
                    ))
                    fig.update_layout(
                        title="Số pseudo-labels mới mỗi iteration",
                        xaxis_title="Iteration",
                        yaxis_title="New samples",
                        height=350
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # Dynamic thresholds
                thresholds = history.get('thresholds', [])
                if thresholds:
                    st.subheader("🎚️ Dynamic Thresholds Evolution")
                    
                    fig = go.Figure()
                    for i, cls in enumerate(AQI_CLASSES):
                        thresh_values = [t[i] if i < len(t) else 0 for t in thresholds]
                        fig.add_trace(go.Scatter(
                            x=history['iteration'],
                            y=thresh_values,
                            mode='lines+markers',
                            name=cls,
                            line=dict(color=AQI_COLORS.get(cls, '#888'), width=2)
                        ))
                    
                    fig.add_hline(y=fm_metrics.get('tau_base', 0.7), 
                                  line_dash="dash", line_color="black",
                                  annotation_text="τ_base")
                    
                    fig.update_layout(
                        title="Ngưỡng động τ_c qua các iteration",
                        xaxis_title="Iteration",
                        yaxis_title="Threshold",
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Explanation
            st.divider()
            st.subheader("💡 Giải thích phương pháp")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("""
                ### Dynamic Threshold
                
                **Công thức**: τ_c(t) = AvgConf_c(t) × τ_base
                
                - **AvgConf_c**: Độ tin cậy trung bình của mô hình với lớp c
                - **τ_base**: Ngưỡng cơ sở (0.7)
                
                **Ưu điểm**:
                - Lớp mô hình tự tin → ngưỡng cao → yêu cầu confidence cao
                - Lớp mô hình chưa tự tin → ngưỡng thấp → chấp nhận nhiều samples hơn
                """)
            
            with col2:
                st.markdown("""
                ### Focal Loss
                
                **Công thức**: L = -α(1-p_t)^γ × log(p_t)
                
                - **p_t**: Probability của true class
                - **γ = 2.0**: Focusing parameter
                
                **Ưu điểm**:
                - Khi p_t → 1 (mẫu dễ): Loss → 0
                - Khi p_t → 0 (mẫu khó): Loss cao
                - Giúp focus vào minority classes
                """)
            
            st.success("""
            ✅ **Kết quả**: FlexMatch-lite đạt F1-macro **98.36%**, cải thiện đáng kể 
            lớp minority (Good: +97%, Hazardous: +33%) nhờ dynamic threshold và focal loss!
            """)
        else:
            st.warning("⚠️ Không tìm thấy dữ liệu FlexMatch. Hãy chạy notebook 3.2.5 trước.")
    
    # ==========================================================================
    # PAGE: CONCLUSION
    # ==========================================================================
    elif page == "📊 Kết luận":
        st.header("📊 Kết luận & Khuyến nghị")
        
        # Summary table
        st.subheader("📋 Bảng tổng kết tất cả phương pháp")
        
        # Build dynamic summary from loaded data
        summary_data = {
            "Phương pháp": [
                "Baseline (Supervised)", 
                "Self-Training (τ=0.9)", 
                "Co-Training",
                "Label Spreading (KNN)",
                "FlexMatch-lite"
            ],
            "Accuracy": [
                "60.22%", 
                "58.90%", 
                "53.35%",
                f"{label_prop.get('best_method', {}).get('accuracy', 0):.2%}" if label_prop else "N/A",
                f"{flexmatch.get('flexmatch', {}).get('accuracy', 0):.2%}" if flexmatch else "N/A"
            ],
            "F1-macro": [
                "47.15%", 
                "53.43%", 
                "40.44%",
                f"{label_prop.get('best_method', {}).get('f1_macro', 0):.2%}" if label_prop else "N/A",
                f"{flexmatch.get('flexmatch', {}).get('f1_macro', 0):.2%}" if flexmatch else "N/A"
            ],
            "Δ F1 vs Baseline": [
                "-", 
                "+6.28%", 
                "-6.71%",
                f"{label_prop.get('best_method', {}).get('f1_macro', 0) - 0.4715:+.2%}" if label_prop else "N/A",
                f"{flexmatch.get('flexmatch', {}).get('f1_macro', 0) - 0.4715:+.2%}" if flexmatch else "N/A"
            ],
            "Đánh giá": [
                "🟡 Baseline", 
                "🟢 Tốt", 
                "🔴 Kém",
                "🟠 Trung bình",
                "🏆 Tốt nhất"
            ]
        }
        
        df_summary = pd.DataFrame(summary_data)
        st.dataframe(df_summary, use_container_width=True, hide_index=True)
        
        # Visual comparison
        st.subheader("📊 So sánh trực quan")
        
        methods = summary_data["Phương pháp"]
        f1_values = [0.4715, 0.5343, 0.4044]
        
        if label_prop:
            f1_values.append(label_prop.get('best_method', {}).get('f1_macro', 0))
        else:
            f1_values.append(0)
            
        if flexmatch:
            f1_values.append(flexmatch.get('flexmatch', {}).get('f1_macro', 0))
        else:
            f1_values.append(0)
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=methods,
            y=f1_values,
            marker_color=['#636EFA', '#00CC96', '#EF553B', '#FFA15A', '#AB63FA'],
            text=[f"{v:.1%}" for v in f1_values],
            textposition='outside'
        ))
        fig.add_hline(y=0.4715, line_dash="dash", line_color="gray",
                     annotation_text="Baseline")
        fig.update_layout(
            title="F1-macro của tất cả phương pháp Semi-Supervised",
            yaxis_title="F1-macro",
            height=450,
            yaxis=dict(range=[0, 1.1])
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.divider()
        
        # Key findings
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### ✅ Kết luận chính
            
            1. **FlexMatch-lite** đạt kết quả tốt nhất:
               - F1-macro **~98%** với Dynamic Threshold + Focal Loss
               - Cải thiện lớp hiếm: Good (+97%), Hazardous (+33%)
            
            2. **Self-Training (τ=0.9)** cũng rất hiệu quả:
               - Cải thiện F1-macro **+6.28%** so với baseline
               - Đơn giản, dễ triển khai
            
            3. **Co-Training** không phù hợp:
               - 2 views không đủ độc lập
               - Mất cân bằng sức mạnh giữa views
            
            4. **Label Propagation/Spreading** kém hiệu quả:
               - Cluster assumption không thỏa mãn
               - Độ phức tạp O(n²) giới hạn scalability
            """)
        
        with col2:
            st.markdown("""
            ### 💡 Khuyến nghị
            
            1. **FlexMatch-lite** cho bài toán class imbalance:
               - Dynamic threshold: τ_c = AvgConf_c × τ_base
               - Focal Loss giúp focus vào hard examples
            
            2. **Self-Training** với τ ∈ [0.85, 0.95] cho bài toán cơ bản
            
            3. **Kiểm tra điều kiện** trước khi chọn phương pháp:
               - Co-Training: Views phải độc lập và cân bằng
               - Graph-based: Data phải có cluster structure
            
            4. **HistGradientBoosting** là base classifier tốt cho tabular data
            
            5. **Semi-supervised hiệu quả nhất** khi có ~10-20% labeled data
            """)
        
        st.divider()
        
        # Visual summary
        if baseline and self_training and co_training:
            st.subheader("📊 Biểu đồ so sánh tổng quan")
            
            fig = create_method_comparison_radar(
                baseline,
                self_training.get('self_training', {}),
                co_training.get('co_training', {})
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Footer
        st.divider()
        st.markdown("""
        ---
        **MiniProject2 - Khai phá Dữ liệu**  
        *Semi-Supervised Learning cho phân loại chất lượng không khí*  
        Nguyễn Hòa Bình - KHMT
        """)

# =============================================================================
# RUN APP
# =============================================================================
if __name__ == "__main__":
    main()