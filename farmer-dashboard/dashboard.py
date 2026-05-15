"""
02_dashboard.py
===============
AI-Enabled Tobacco Farmer Dashboard
Powered by Azure OpenAI + PostgreSQL + Streamlit

Requirements:
    pip install streamlit psycopg2-binary pandas sqlalchemy openai plotly

Run:
    streamlit run 02_dashboard.py
"""

import os
from dotenv import load_dotenv
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import create_engine, text
from openai import AzureOpenAI

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌿 Tobacco Farmer Intelligence Dashboard",
    page_icon="🌿",
    layout="wide",
)

# ── DB CONFIG ─────────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host":     "localhost",
    "port":     5432,
    "database": "ult",
    "user":     "postgres",
    "password": "admin",
}

# ── AZURE OPENAI CONFIG ───────────────────────────────────────────────────────
load_dotenv()  # reads .env from the same folder as this script
AZURE_OPENAI_ENDPOINT    = os.getenv("AZURE_OPENAI_ENDPOINT",    "https://YOUR_RESOURCE.openai.azure.com/")
AZURE_OPENAI_API_KEY     = os.getenv("AZURE_OPENAI_API_KEY",     "YOUR_API_KEY")
AZURE_OPENAI_DEPLOYMENT  = os.getenv("AZURE_OPENAI_DEPLOYMENT",  "gpt-4o")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")


# ── CACHED RESOURCES ──────────────────────────────────────────────────────────
@st.cache_resource
def get_engine():
    url = (
        f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}"
        f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
    )
    return create_engine(url)


@st.cache_resource
def get_ai_client():
    return AzureOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
    )


# ── DATA QUERIES ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=60)
def load_summary():
    engine = get_engine()
    sql = """
        SELECT
            COUNT(DISTINCT f.farmer_no)             AS total_farmers,
            SUM(d.kilos)                            AS total_kilos,
            COUNT(d.id)                             AS total_deliveries,
            ROUND(AVG(d.kilos)::numeric, 2)         AS avg_kilos_per_delivery,
            MIN(d.delivery_date)                    AS earliest_delivery,
            MAX(d.delivery_date)                    AS latest_delivery
        FROM farmers f
        LEFT JOIN tobacco_deliveries d ON f.farmer_no = d.farmer_no
    """
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn).iloc[0]


@st.cache_data(ttl=60)
def load_deliveries_by_month():
    engine = get_engine()
    sql = """
        SELECT
            DATE_TRUNC('month', delivery_date) AS month,
            SUM(kilos)                          AS total_kilos,
            COUNT(*)                            AS deliveries
        FROM tobacco_deliveries
        GROUP BY 1
        ORDER BY 1
    """
    with engine.connect() as conn:
        df = pd.read_sql(text(sql), conn)
    df["month"] = pd.to_datetime(df["month"])
    return df


@st.cache_data(ttl=60)
def load_top_farmers(n=10):
    engine = get_engine()
    sql = f"""
        SELECT
            f.farmer_name,
            f.tobacco_type,
            f.barangay_name,
            SUM(d.kilos) AS total_kilos,
            COUNT(d.id)  AS delivery_count
        FROM farmers f
        JOIN tobacco_deliveries d ON f.farmer_no = d.farmer_no
        GROUP BY f.farmer_name, f.tobacco_type, f.barangay_name
        ORDER BY total_kilos DESC
        LIMIT {n}
    """
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)


@st.cache_data(ttl=60)
def load_by_tobacco_type():
    engine = get_engine()
    sql = """
        SELECT
            f.tobacco_type,
            SUM(d.kilos)  AS total_kilos,
            COUNT(DISTINCT f.farmer_no) AS farmer_count,
            ROUND(AVG(d.kilos)::numeric, 2) AS avg_kilos
        FROM farmers f
        JOIN tobacco_deliveries d ON f.farmer_no = d.farmer_no
        GROUP BY f.tobacco_type
        ORDER BY total_kilos DESC
    """
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)


@st.cache_data(ttl=60)
def load_by_barangay():
    engine = get_engine()
    sql = """
        SELECT
            f.barangay_name,
            SUM(d.kilos)  AS total_kilos,
            COUNT(DISTINCT f.farmer_no) AS farmer_count
        FROM farmers f
        JOIN tobacco_deliveries d ON f.farmer_no = d.farmer_no
        GROUP BY f.barangay_name
        ORDER BY total_kilos DESC
        LIMIT 15
    """
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)


def run_custom_query(sql: str) -> pd.DataFrame:
    """Run any SELECT query safely."""
    engine = get_engine()
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)


# ── DB SCHEMA FOR AI CONTEXT ──────────────────────────────────────────────────
DB_SCHEMA = """
Database: ult (PostgreSQL)

TABLE: farmers
  - farmer_no      VARCHAR(10)   PRIMARY KEY  (e.g. 'F0001')
  - tobacco_type   VARCHAR(50)   (values: 'Burley', 'Native', 'Virginia', 'Dark Air-Cured')
  - farmer_name    VARCHAR(100)
  - barangay_name  VARCHAR(100)
  - area           NUMERIC(8,2)  (farm area in hectares)

TABLE: tobacco_deliveries
  - id             SERIAL PRIMARY KEY
  - farmer_no      VARCHAR(10)   FOREIGN KEY → farmers.farmer_no
  - delivery_date  DATE          (format: YYYY-MM-DD)
  - kilos          NUMERIC(10,2) (weight of tobacco delivered)

Relationships: tobacco_deliveries.farmer_no → farmers.farmer_no
"""

AI_SYSTEM_PROMPT = f"""
You are an expert agricultural data analyst assistant for a Tobacco Monitoring System.
You help users understand tobacco farmer delivery data by answering questions and generating PostgreSQL queries.

{DB_SCHEMA}

RULES:
1. When asked a data question, ALWAYS generate a valid PostgreSQL SELECT query.
2. Never use DROP, DELETE, UPDATE, INSERT, or any DDL/DML — only SELECT.
3. Return your answer as JSON in this EXACT format:
{{
  "answer": "A clear, concise plain-English answer",
  "sql": "SELECT ... your query here ...",
  "chart_type": "bar|line|pie|table|none",
  "chart_x": "column name for x-axis or null",
  "chart_y": "column name for y-axis or null",
  "insight": "One key business insight from this data"
}}
4. Use proper PostgreSQL syntax. Use DATE_TRUNC for monthly aggregations.
5. Always include readable column aliases (e.g., AS total_kilos).
6. If the question is not about the data, set sql to null and chart_type to "none".
"""


# ── AI ENGINE ─────────────────────────────────────────────────────────────────
def ask_ai(question: str, history: list[dict]) -> dict:
    """
    Send a question to Azure OpenAI.
    Returns a dict with keys: answer, sql, chart_type, chart_x, chart_y, insight
    """
    import json

    client = get_ai_client()
    messages = [{"role": "system", "content": AI_SYSTEM_PROMPT}]

    # Include conversation history (last 6 turns for context)
    for turn in history[-6:]:
        messages.append({"role": "user",      "content": turn["user"]})
        messages.append({"role": "assistant", "content": turn["assistant_raw"]})

    messages.append({"role": "user", "content": question})

    response = client.chat.completions.create(
        model=AZURE_OPENAI_DEPLOYMENT,
        messages=messages,
        temperature=0.1,
        max_tokens=1000,
    )

    raw = response.choices[0].message.content.strip()

    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip().strip("```").strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        result = {
            "answer": raw,
            "sql": None,
            "chart_type": "none",
            "chart_x": None,
            "chart_y": None,
            "insight": "",
        }

    return result, raw


# ── CHART RENDERER ────────────────────────────────────────────────────────────
def render_chart(df: pd.DataFrame, chart_type: str, x: str, y: str, title: str):
    if df.empty or chart_type == "none" or chart_type == "table":
        st.dataframe(df, use_container_width=True)
        return

    if chart_type == "bar" and x and y:
        fig = px.bar(df, x=x, y=y, title=title, color=x,
                     color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "line" and x and y:
        fig = px.line(df, x=x, y=y, title=title, markers=True)
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "pie" and x and y:
        fig = px.pie(df, names=x, values=y, title=title)
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.dataframe(df, use_container_width=True)


# ── MAIN LAYOUT ───────────────────────────────────────────────────────────────
def main():
    # Header
    st.title("🌿 Tobacco Farmer Intelligence Dashboard")
    st.markdown(
        "Powered by **Azure OpenAI GPT-4o** · Data from **PostgreSQL (ult)**"
    )
    st.divider()

    # ── KPI ROW ───────────────────────────────────────────────────────────────
    try:
        summary = load_summary()
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("👨‍🌾 Total Farmers",    f"{int(summary.total_farmers):,}")
        col2.metric("⚖️  Total Kilos",      f"{summary.total_kilos:,.0f} kg")
        col3.metric("🚚 Total Deliveries",  f"{int(summary.total_deliveries):,}")
        col4.metric("📦 Avg per Delivery",  f"{summary.avg_kilos_per_delivery} kg")
    except Exception as e:
        st.error(f"Database connection error: {e}")
        st.info("Make sure PostgreSQL is running and you've run 01_load_data_to_postgres.py first.")
        st.stop()

    st.divider()

    # ── CHARTS ROW ────────────────────────────────────────────────────────────
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("📅 Monthly Deliveries (kg)")
        df_month = load_deliveries_by_month()
        fig = px.line(df_month, x="month", y="total_kilos",
                      labels={"month": "Month", "total_kilos": "Total Kilos"},
                      markers=True)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("🍂 Kilos by Tobacco Type")
        df_type = load_by_tobacco_type()
        fig = px.pie(df_type, names="tobacco_type", values="total_kilos",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        st.subheader("🏘️ Top 15 Barangays by Delivery")
        df_bar = load_by_barangay()
        fig = px.bar(df_bar, x="total_kilos", y="barangay_name",
                     orientation="h",
                     labels={"barangay_name": "", "total_kilos": "Total Kilos"},
                     color="total_kilos",
                     color_continuous_scale="Greens")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        st.subheader("🏆 Top 10 Farmers by Volume")
        df_top = load_top_farmers()
        fig = px.bar(df_top, x="farmer_name", y="total_kilos",
                     color="tobacco_type",
                     labels={"farmer_name": "Farmer", "total_kilos": "Total Kilos"},
                     color_discrete_sequence=px.colors.qualitative.Set1)
        fig.update_xaxes(tickangle=35)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── AI Q&A SECTION ────────────────────────────────────────────────────────
    st.subheader("🤖 Ask the AI Analyst")
    st.markdown(
        "Ask any question about the data. The AI will generate a SQL query, "
        "run it, and display results with a chart."
    )

    # Initialise session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Suggested questions
    st.markdown("**Try one of these:**")
    suggestions = [
        "Which barangay delivered the most kilos in 2025?",
        "Show monthly trend of Burley tobacco deliveries",
        "Who are the top 5 farmers by delivery count?",
        "What is the average kilos per farmer per month?",
        "Compare total kilos by tobacco type per quarter",
    ]
    cols = st.columns(len(suggestions))
    for i, sug in enumerate(suggestions):
        if cols[i].button(sug, key=f"sug_{i}"):
            st.session_state["prefill_question"] = sug

    # Question input
    prefill = st.session_state.pop("prefill_question", "")
    question = st.text_input(
        "Your question:",
        value=prefill,
        placeholder="e.g. Which barangay has the highest average delivery?",
        key="question_input",
    )

    ask_btn = st.button("🔍 Ask AI", type="primary")

    if ask_btn and question.strip():
        with st.spinner("🤖 Thinking …"):
            try:
                result, raw = ask_ai(question, st.session_state.chat_history)
            except Exception as e:
                st.error(f"Azure OpenAI error: {e}")
                st.stop()

        # Display answer
        st.success(f"**💬 Answer:** {result.get('answer', '')}")

        if result.get("insight"):
            st.info(f"**💡 Insight:** {result['insight']}")

        # Run SQL and display chart
        if result.get("sql"):
            with st.expander("📄 Generated SQL Query", expanded=False):
                st.code(result["sql"], language="sql")

            try:
                df_result = run_custom_query(result["sql"])
                st.markdown(f"**📊 Results** ({len(df_result):,} rows)")
                render_chart(
                    df_result,
                    result.get("chart_type", "table"),
                    result.get("chart_x"),
                    result.get("chart_y"),
                    title=question,
                )
            except Exception as e:
                st.error(f"SQL execution error: {e}")
                st.code(result["sql"], language="sql")

        # Save to history
        st.session_state.chat_history.append({
            "user":          question,
            "assistant_raw": raw,
            "answer":        result.get("answer", ""),
        })

    # ── CHAT HISTORY ──────────────────────────────────────────────────────────
    if st.session_state.chat_history:
        st.divider()
        st.subheader("💬 Conversation History")
        for i, turn in enumerate(reversed(st.session_state.chat_history)):
            with st.expander(f"Q{len(st.session_state.chat_history) - i}: {turn['user'][:80]}"):
                st.markdown(f"**Answer:** {turn['answer']}")

        if st.button("🗑️ Clear History"):
            st.session_state.chat_history = []
            st.rerun()

    st.divider()
    st.caption(
        "🌿 Tobacco Farmer Intelligence Dashboard · "
        "Azure OpenAI GPT-4o · PostgreSQL (ult) · Built with Streamlit"
    )


if __name__ == "__main__":
    main()