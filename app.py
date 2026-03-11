import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import google.generativeai as genai
import io
import os

GEMINI_API_KEY = "AIzaSyBZt07bd18YDg6FSqGdpqgAEbkGx92Kl1o"

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Talking Rabbitt",
    page_icon="🐇",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Mono', monospace;
    background-color: #06090E;
    color: #E0EEE8;
}
.stApp { background-color: #06090E; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0D1620;
    border-right: 1px solid #1A2D3D;
}
[data-testid="stSidebar"] * { color: #E0EEE8 !important; }

/* Header */
.rabbitt-header {
    display: flex; align-items: center; gap: 14px;
    padding: 1.2rem 0 0.5rem;
}
.rabbitt-logo {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem; font-weight: 800;
    background: linear-gradient(90deg, #00E5A0, #00B4FF);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    letter-spacing: -0.03em;
}
.rabbitt-tag {
    font-size: 0.65rem; letter-spacing: 0.18em;
    text-transform: uppercase; color: #00E5A0;
    background: rgba(0,229,160,0.08);
    border: 1px solid rgba(0,229,160,0.22);
    padding: 4px 12px; border-radius: 2px;
}

/* Cards */
.stat-card {
    background: #0D1620; border: 1px solid #1A2D3D;
    border-radius: 6px; padding: 1rem 1.2rem;
    margin-bottom: 0.5rem;
}
.stat-label { font-size: 0.65rem; letter-spacing: 0.18em; text-transform: uppercase; color: #4A7A8A; }
.stat-value { font-family: 'Syne', sans-serif; font-size: 1.5rem; font-weight: 800; color: #00E5A0; }

/* Chat bubbles */
.chat-user {
    background: #0D1F2D; border: 1px solid #1A3A50;
    border-radius: 8px 8px 2px 8px;
    padding: 0.8rem 1.1rem; margin: 0.5rem 0;
    font-size: 0.85rem; color: #E0EEE8;
    max-width: 75%; margin-left: auto; text-align: right;
}
.chat-bot {
    background: #091812; border: 1px solid rgba(0,229,160,0.18);
    border-radius: 8px 8px 8px 2px;
    padding: 0.8rem 1.1rem; margin: 0.5rem 0;
    font-size: 0.85rem; color: #E0EEE8;
    max-width: 85%; border-left: 3px solid #00E5A0;
}
.bot-label {
    font-size: 0.6rem; color: #00E5A0;
    letter-spacing: 0.15em; text-transform: uppercase;
    margin-bottom: 4px;
}

/* Input area */
.stTextInput > div > div > input {
    background: #0D1620 !important;
    border: 1px solid #1A2D3D !important;
    color: #E0EEE8 !important;
    font-family: 'DM Mono', monospace !important;
    border-radius: 4px !important;
}
.stTextInput > div > div > input:focus {
    border-color: #00E5A0 !important;
    box-shadow: 0 0 0 2px rgba(0,229,160,0.15) !important;
}

/* Buttons */
.stButton > button {
    background: #00E5A0 !important; color: #000 !important;
    font-family: 'DM Mono', monospace !important;
    font-weight: 700 !important; font-size: 0.78rem !important;
    letter-spacing: 0.08em !important; text-transform: uppercase !important;
    border: none !important; border-radius: 3px !important;
    padding: 0.5rem 1.5rem !important;
    transition: all 0.2s !important;
}
.stButton > button:hover { background: #00ffb2 !important; transform: translateY(-1px) !important; }

/* File uploader */
[data-testid="stFileUploader"] {
    background: #0D1620 !important;
    border: 1.5px dashed #1A2D3D !important;
    border-radius: 6px !important;
}

/* Divider */
hr { border-color: #1A2D3D !important; }

/* Selectbox */
.stSelectbox > div > div {
    background: #0D1620 !important;
    border: 1px solid #1A2D3D !important;
    color: #E0EEE8 !important;
}

/* Dataframe */
[data-testid="stDataFrame"] { border: 1px solid #1A2D3D; border-radius: 6px; }

/* Section heading */
.section-head {
    font-family: 'Syne', sans-serif; font-size: 1rem; font-weight: 700;
    color: #E0EEE8; letter-spacing: -0.01em;
    border-left: 3px solid #00E5A0; padding-left: 10px;
    margin: 1.2rem 0 0.7rem;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def build_data_summary(df: pd.DataFrame) -> str:
    """Create a compact text summary of the dataframe for the LLM."""
    summary_lines = [
        f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns",
        f"Columns: {', '.join(df.columns.tolist())}",
        "",
        "Data types:",
    ]
    for col, dtype in df.dtypes.items():
        summary_lines.append(f"  {col}: {dtype}")

    summary_lines.append("\nSample data (first 5 rows):")
    summary_lines.append(df.head(5).to_string(index=False))

    # Add numeric stats
    num_cols = df.select_dtypes(include='number').columns.tolist()
    if num_cols:
        summary_lines.append("\nNumeric column statistics:")
        summary_lines.append(df[num_cols].describe().round(2).to_string())

    return "\n".join(summary_lines)


def ask_gemini(question: str, data_summary: str) -> str:
    """Send question + data context to Gemini and return the answer."""
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-2.0-flash")

    prompt = f"""You are Talking Rabbitt, an AI data analyst.
A user has uploaded a CSV dataset. You have been given a summary of the data.
Answer the user's question clearly and concisely based on the data provided.
Give specific numbers and insights. Keep your answer under 150 words.
If the question cannot be answered from the data, say so briefly.

Here is the dataset summary:
{data_summary}

User question: {question}

Please answer based on the data above."""

    response = model.generate_content(prompt)
    return response.text.strip()


def auto_visualize(df: pd.DataFrame, question: str):
    """Pick the best chart based on the question and data, return a matplotlib figure."""
    question_lower = question.lower()
    num_cols = df.select_dtypes(include='number').columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    fig, ax = plt.subplots(figsize=(9, 4))

    # Dark theme for matplotlib
    fig.patch.set_facecolor('#06090E')
    ax.set_facecolor('#0D1620')
    ax.tick_params(colors='#7AA8B8', labelsize=9)
    ax.spines[:].set_color('#1A2D3D')
    ax.title.set_color('#E0EEE8')
    ax.xaxis.label.set_color('#7AA8B8')
    ax.yaxis.label.set_color('#7AA8B8')

    COLORS = ['#00E5A0', '#00B4FF', '#FF6B9D', '#FFD166', '#A78BFA', '#FB923C']

    plotted = False

    # Trend / time series
    if any(w in question_lower for w in ['trend', 'over time', 'month', 'year', 'quarter', 'weekly', 'daily']):
        date_cols = [c for c in df.columns if any(d in c.lower() for d in ['date','month','year','quarter','week','time','period'])]
        if date_cols and num_cols:
            x_col = date_cols[0]
            y_col = num_cols[0]
            grouped = df.groupby(x_col)[y_col].sum().reset_index()
            ax.plot(grouped[x_col].astype(str), grouped[y_col], color='#00E5A0', linewidth=2.5, marker='o', markersize=5)
            ax.fill_between(range(len(grouped)), grouped[y_col], alpha=0.15, color='#00E5A0')
            ax.set_xticklabels(grouped[x_col].astype(str), rotation=30, ha='right')
            ax.set_title(f"{y_col} over {x_col}", fontsize=11, fontweight='bold', pad=12)
            ax.set_xlabel(x_col); ax.set_ylabel(y_col)
            plotted = True

    # Comparison / highest / lowest / top / rank
    if not plotted and any(w in question_lower for w in ['highest', 'lowest', 'top', 'most', 'least', 'compare', 'rank', 'best', 'worst', 'region', 'category']):
        if cat_cols and num_cols:
            x_col = cat_cols[0]
            y_col = num_cols[0]
            grouped = df.groupby(x_col)[y_col].sum().sort_values(ascending=False).head(10)
            bars = ax.bar(grouped.index.astype(str), grouped.values,
                          color=[COLORS[i % len(COLORS)] for i in range(len(grouped))],
                          edgecolor='none', width=0.65)
            # Label bars
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + h*0.01,
                        f'{h:,.0f}', ha='center', va='bottom', color='#E0EEE8', fontsize=8)
            ax.set_xticklabels(grouped.index.astype(str), rotation=25, ha='right')
            ax.set_title(f"{y_col} by {x_col}", fontsize=11, fontweight='bold', pad=12)
            ax.set_xlabel(x_col); ax.set_ylabel(y_col)
            plotted = True

    # Distribution / spread
    if not plotted and any(w in question_lower for w in ['distribution', 'spread', 'histogram', 'range']):
        if num_cols:
            y_col = num_cols[0]
            ax.hist(df[y_col].dropna(), bins=20, color='#00B4FF', edgecolor='#06090E', alpha=0.85)
            ax.set_title(f"Distribution of {y_col}", fontsize=11, fontweight='bold', pad=12)
            ax.set_xlabel(y_col); ax.set_ylabel("Frequency")
            plotted = True

    # Default: bar chart of first cat × first num col
    if not plotted:
        if cat_cols and num_cols:
            x_col = cat_cols[0]; y_col = num_cols[0]
            grouped = df.groupby(x_col)[y_col].sum().sort_values(ascending=False).head(10)
            bars = ax.bar(grouped.index.astype(str), grouped.values,
                          color=[COLORS[i % len(COLORS)] for i in range(len(grouped))],
                          edgecolor='none', width=0.65)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + h*0.01,
                        f'{h:,.0f}', ha='center', va='bottom', color='#E0EEE8', fontsize=8)
            ax.set_xticklabels(grouped.index.astype(str), rotation=25, ha='right')
            ax.set_title(f"{y_col} by {x_col}", fontsize=11, fontweight='bold', pad=12)
            ax.set_xlabel(x_col); ax.set_ylabel(y_col)
            plotted = True
        elif num_cols:
            y_col = num_cols[0]
            ax.hist(df[y_col].dropna(), bins=20, color='#00E5A0', edgecolor='#06090E', alpha=0.85)
            ax.set_title(f"Distribution of {y_col}", fontsize=11, fontweight='bold', pad=12)
            ax.set_xlabel(y_col); ax.set_ylabel("Frequency")
            plotted = True

    if not plotted:
        ax.text(0.5, 0.5, "Not enough data to visualize",
                ha='center', va='center', transform=ax.transAxes,
                color='#7AA8B8', fontsize=12)

    ax.grid(axis='y', color='#1A2D3D', linewidth=0.6, alpha=0.7)
    ax.grid(axis='x', visible=False)
    plt.tight_layout()
    return fig


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🐇 Talking Rabbitt")
    st.markdown("---")
    st.success("Gemini AI Connected ✓")

    st.markdown("---")
    st.markdown("### 📋 Example Questions")
    example_qs = [
        "Which region had the highest revenue?",
        "What is the total sales by category?",
        "Show me the trend over months",
        "Which product sold the most?",
        "What is the average order value?",
        "Compare performance across regions",
    ]
    for q in example_qs:
        st.markdown(f"<small style='color:#4A7A8A'>→ {q}</small>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<small style='color:#2A4A5A'>Talking Rabbitt MVP · Rabbitt AI 2025</small>", unsafe_allow_html=True)


# ── Main App ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class='rabbitt-header'>
  <span class='rabbitt-logo'>Talking Rabbitt</span>
  <span class='rabbitt-tag'>MVP · AI Analytics</span>
</div>
<p style='color:#4A7A8A;font-size:0.8rem;margin-bottom:1.5rem;'>
  Upload a CSV → Ask questions in plain English → Get instant answers + charts
</p>
""", unsafe_allow_html=True)

# ── Upload ─────────────────────────────────────────────────────────────────────
st.markdown("<div class='section-head'>① Upload Your CSV</div>", unsafe_allow_html=True)
uploaded_file = st.file_uploader("", type=["csv"], label_visibility="collapsed")

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # Dataset stats row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"<div class='stat-card'><div class='stat-label'>Rows</div><div class='stat-value'>{df.shape[0]:,}</div></div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='stat-card'><div class='stat-label'>Columns</div><div class='stat-value'>{df.shape[1]}</div></div>", unsafe_allow_html=True)
    with col3:
        num_cols = df.select_dtypes(include='number').columns.tolist()
        st.markdown(f"<div class='stat-card'><div class='stat-label'>Numeric Cols</div><div class='stat-value'>{len(num_cols)}</div></div>", unsafe_allow_html=True)
    with col4:
        missing = df.isnull().sum().sum()
        st.markdown(f"<div class='stat-card'><div class='stat-label'>Missing Values</div><div class='stat-value'>{missing}</div></div>", unsafe_allow_html=True)

    # Data preview
    with st.expander("📊 Preview Data", expanded=False):
        st.dataframe(df.head(20), use_container_width=True)

    st.markdown("---")

    # ── Chat ───────────────────────────────────────────────────────────────────
    st.markdown("<div class='section-head'>② Ask Anything About Your Data</div>", unsafe_allow_html=True)

    # Session state for chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display chat history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f"<div class='chat-user'>🧑 {msg['content']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='chat-bot'><div class='bot-label'>🐇 Talking Rabbitt</div>{msg['content']}</div>", unsafe_allow_html=True)

    # Input
    q_col, btn_col = st.columns([5, 1])
    with q_col:
        user_question = st.text_input("", placeholder="e.g. Which region had the highest revenue in Q1?",
                                       label_visibility="collapsed", key="question_input")
    with btn_col:
        ask_btn = st.button("Ask →")

    if ask_btn and user_question.strip():
        with st.spinner("🐇 Talking Rabbitt is thinking..."):
            data_summary = build_data_summary(df)
            try:
                answer = ask_gemini(user_question, data_summary)
                st.session_state.chat_history.append({"role": "user", "content": user_question})
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

    if st.session_state.chat_history:
        if st.button("🗑 Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()

    st.markdown("---")

    # ── Auto Visualization ─────────────────────────────────────────────────────
    st.markdown("<div class='section-head'>③ Auto Visualization</div>", unsafe_allow_html=True)

    viz_col1, viz_col2 = st.columns([3, 1])
    with viz_col1:
        # Use last question if available, else default
        last_q = ""
        for msg in reversed(st.session_state.chat_history):
            if msg["role"] == "user":
                last_q = msg["content"]
                break
        viz_question = st.text_input("Visualize based on query:", value=last_q,
                                      placeholder="e.g. Compare sales by region",
                                      label_visibility="visible", key="viz_input")
    with viz_col2:
        chart_type_label = st.selectbox("Force chart type", ["Auto", "Bar", "Line", "Histogram"], key="chart_type")

    # Override question if forced
    display_q = viz_question if viz_question else "compare categories"
    if chart_type_label == "Bar":
        display_q = "compare highest " + display_q
    elif chart_type_label == "Line":
        display_q = "trend over time " + display_q
    elif chart_type_label == "Histogram":
        display_q = "distribution " + display_q

    fig = auto_visualize(df, display_q)
    st.pyplot(fig)
    plt.close(fig)

    # Download chart
    buf = io.BytesIO()
    fig2 = auto_visualize(df, display_q)
    fig2.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='#06090E')
    buf.seek(0)
    st.download_button("⬇ Download Chart", buf, file_name="rabbitt_chart.png", mime="image/png")
    plt.close(fig2)

else:
    # Empty state
    st.markdown("""
    <div style='
        border: 1.5px dashed #1A2D3D; border-radius: 8px;
        padding: 3rem; text-align: center; margin-top: 2rem;
        background: #0D1620;
    '>
        <div style='font-size:3rem;margin-bottom:1rem;'>🐇</div>
        <div style='font-family:Syne,sans-serif;font-size:1.2rem;font-weight:700;color:#E0EEE8;'>
            Upload a CSV to get started
        </div>
        <p style='color:#4A7A8A;font-size:0.8rem;margin-top:0.5rem;'>
            Supports sales, revenue, product, hotel, or any business CSV
        </p>
    </div>
    """, unsafe_allow_html=True)
