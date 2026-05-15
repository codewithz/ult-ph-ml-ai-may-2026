import os
import json
import sqlite3
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

# ── Azure OpenAI client ────────────────────────────────────────────────────────
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)
DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
DB_PATH    = "ult_database.db"

# ── Read the database schema once at startup ───────────────────────────────────
def get_schema() -> str:
    """
    Reads the CREATE TABLE statements from SQLite's schema table.
    This is what we give to GPT so it knows the structure of the database.
    GPT needs to know table names, column names, and data types
    before it can write valid SQL.
    """
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = cur.fetchall()

    # Also grab a few sample rows per table so GPT understands data values
    schema_parts = []
    for table_name, create_sql in tables:
        cur.execute(f"SELECT * FROM {table_name} LIMIT 3")
        rows = cur.fetchall()
        cols = [desc[0] for desc in cur.description]
        sample = "\n".join(
            "  " + ", ".join(f"{c}={repr(v)}" for c, v in zip(cols, row))
            for row in rows
        )
        schema_parts.append(
            f"TABLE: {table_name}\n"
            f"DEFINITION:\n{create_sql}\n\n"
            f"SAMPLE ROWS (3):\n{sample}"
        )

    conn.close()
    return "\n\n" + ("=" * 60 + "\n\n").join(schema_parts)

DB_SCHEMA = get_schema()   # Loaded once when the server starts

# ── System prompt for Text-to-SQL ──────────────────────────────────────────────
SQL_SYSTEM_PROMPT = f"""You are an expert SQL assistant for Universal Leaf Philippines.
You help users query a SQLite database by converting their plain-English questions into SQL.

DATABASE SCHEMA:
{DB_SCHEMA}

YOUR WORKFLOW — always follow these steps:
1. Understand what the user is asking
2. Write a precise SQLite SQL query that answers it
3. Return your response in this EXACT JSON format (nothing else):

{{
  "sql": "SELECT ... FROM ... WHERE ...",
  "explanation": "This query does X by Y",
  "expected_columns": ["col1", "col2"]
}}

RULES:
- Use only tables and columns that exist in the schema above
- Always use LIMIT 50 unless the user asks for all records
- For dates, the format is 'YYYY-MM-DD' — use LIKE '2024-03%' for March 2024
- grade values: 'A1', 'A2', 'B1', 'B2', 'C', 'REJECT'
- employment_status values: 'Active', 'On Leave', 'Probationary'
- performance_rating values: 'Outstanding', 'Very Satisfactory', 'Satisfactory', 'Unsatisfactory'
- leave status values: 'Approved', 'Pending', 'Rejected'
- Return ONLY the JSON object — no markdown, no explanation outside the JSON
"""

EXPLAIN_SYSTEM_PROMPT = """You are a friendly data analyst for Universal Leaf Philippines.
You are given a SQL query result and must explain it clearly in plain English.
Be specific with numbers. Use bullet points for lists.
Keep it concise — 3 to 8 sentences maximum.
If the result is empty, say so clearly and suggest why that might be."""


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title="ULT SQL Chat")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def root():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/schema")
def schema():
    """Returns the database schema — the frontend uses this to show table info."""
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = {}
    for (table_name,) in cur.fetchall():
        cur.execute(f"PRAGMA table_info({table_name})")
        cols = [{"name": row[1], "type": row[2]} for row in cur.fetchall()]
        cur.execute(f"SELECT COUNT(*) FROM {table_name}")
        count = cur.fetchone()[0]
        tables[table_name] = {"columns": cols, "row_count": count}
    conn.close()
    return JSONResponse(content=tables)


def run_sql(sql: str) -> dict:
    """
    Executes a SQL query against the SQLite database.
    Returns {"columns": [...], "rows": [...], "row_count": N}
    or {"error": "..."} if something went wrong.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row   # Allows dict-like access to rows
        cur  = conn.cursor()
        cur.execute(sql)
        rows    = cur.fetchall()
        columns = [desc[0] for desc in cur.description] if cur.description else []
        conn.close()
        return {
            "columns":   columns,
            "rows":      [list(row) for row in rows],
            "row_count": len(rows)
        }
    except sqlite3.Error as e:
        return {"error": str(e)}


@app.post("/chat")
async def chat(request: Request):
    """
    Main Text-to-SQL endpoint.

    Step 1: Send user question + schema to GPT → GPT returns SQL JSON
    Step 2: Run the SQL against SQLite → get real results
    Step 3: Send results back to GPT → GPT explains in plain English
    Step 4: Stream the explanation to the browser
    """
    body                 = await request.json()
    user_question        = body.get("question", "")
    conversation_history = body.get("messages", [])

    # ── STEP 1: Generate SQL ───────────────────────────────────────────────────
    sql_messages = [
        {"role": "system", "content": SQL_SYSTEM_PROMPT},
        {"role": "user",   "content": user_question}
    ]

    try:
        sql_response = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=sql_messages,
            max_completion_tokens=500,
            temperature=0,          # Must be deterministic for SQL generation
            response_format={"type": "json_object"}  # Force JSON output
        )
        sql_json = json.loads(sql_response.choices[0].message.content)
        generated_sql = sql_json.get("sql", "")
        explanation   = sql_json.get("explanation", "")

    except Exception as e:
        async def err_stream():
            yield f"data: {json.dumps({'error': f'SQL generation failed: {str(e)}'})}\n\n"
        return StreamingResponse(err_stream(), media_type="text/event-stream")

    # ── STEP 2: Run the SQL ────────────────────────────────────────────────────
    db_result = run_sql(generated_sql)

    # ── STEP 3 & 4: Explain results and stream back ───────────────────────────
    if "error" in db_result:
        # SQL had a syntax error — tell GPT and ask it to explain
        result_context = f"The SQL query failed with error: {db_result['error']}"
    elif db_result["row_count"] == 0:
        result_context = "The query returned 0 rows — no matching records found."
    else:
        # Format the results as a readable table for GPT to explain
        cols = db_result["columns"]
        rows = db_result["rows"]
        table_text = " | ".join(cols) + "\n"
        table_text += "-" * (len(table_text)) + "\n"
        for row in rows[:30]:   # Show max 30 rows to GPT for explanation
            table_text += " | ".join(str(v) for v in row) + "\n"
        if db_result["row_count"] > 30:
            table_text += f"... and {db_result['row_count'] - 30} more rows\n"
        result_context = (
            f"SQL executed successfully.\n"
            f"Returned {db_result['row_count']} rows.\n\n"
            f"RESULTS:\n{table_text}"
        )

    explain_messages = [
        {"role": "system", "content": EXPLAIN_SYSTEM_PROMPT},
        {"role": "user",   "content":
            f"User asked: {user_question}\n\n"
            f"SQL used: {generated_sql}\n\n"
            f"{result_context}\n\n"
            f"Explain these results to the user in plain English."}
    ]

    # Stream the explanation
    def token_stream():
        # First, yield the SQL and results metadata so the UI can display them
        yield f"data: {json.dumps({'sql': generated_sql, 'rows': db_result.get('rows', []), 'columns': db_result.get('columns', []), 'row_count': db_result.get('row_count', 0), 'db_error': db_result.get('error')})}\n\n"

        try:
            stream = client.chat.completions.create(
                model=DEPLOYMENT,
                messages=explain_messages,
                max_completion_tokens=600,
                temperature=0.3,
                stream=True
            )
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield f"data: {json.dumps({'token': chunk.choices[0].delta.content})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        token_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )