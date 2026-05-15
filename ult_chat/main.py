import os
import json
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from openai import AzureOpenAI
from dotenv import load_dotenv

# Load credentials from .env file
load_dotenv()

# ── Azure OpenAI client ────────────────────────────────────────────────────────
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)
DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")

# ── System prompt — this is your AI's persona ─────────────────────────────────
# Change this to change what your AI specialises in.
SYSTEM_PROMPT = """You are a knowledgeable AI assistant for Universal Leaf Philippines, Inc.
You are an expert in tobacco leaf quality, grading standards, field operations, 
soil analysis, and agricultural best practices relevant to Philippine tobacco farming.

Guidelines:
- Be professional, clear, and concise
- When discussing tobacco grades, reference ULT's A1/A2/B1/B2/C/REJECT grading system
- For quality questions, always mention the key parameters: moisture (12-15% acceptable), 
  colour score (1-5), lamina quality (1-5), and defect type
- If asked about topics outside your domain, you can still answer helpfully 
  as a general assistant
- Keep responses focused and well-structured
- Use bullet points for lists, keep paragraphs short"""

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title="ULT Chat App")

# Serve static files (our index.html)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the chat UI"""
    with open("static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/chat")
async def chat(request: Request):
    """
    Main chat endpoint.
    Receives the conversation history from the frontend,
    calls Azure OpenAI with streaming, and streams tokens back.
    """
    body = await request.json()
    
    # The frontend sends the full conversation history each time
    # (because the API is stateless — it has no memory between calls)
    conversation_history = body.get("messages", [])
    
    # Build the full messages array: system prompt + conversation history
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ] + conversation_history

    def token_stream():
        """
        Generator function that yields tokens as they arrive from Azure OpenAI.
        This is what enables the word-by-word streaming effect.
        """
        try:
            stream = client.chat.completions.create(
                model=DEPLOYMENT,
                messages=messages,
                max_completion_tokens=1000,
                temperature=0.7,
                stream=True      # ← The key parameter for streaming
            )
            
            for chunk in stream:
                # Each chunk may or may not contain a token
                if chunk.choices and chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    # Send each token as a Server-Sent Event
                    yield f"data: {json.dumps({'token': token})}\n\n"
            
            # Signal to the frontend that the stream is complete
            yield f"data: {json.dumps({'done': True})}\n\n"

        except Exception as e:
            # Send error to frontend so it can display it
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        token_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",    # Disable nginx buffering if behind a proxy
        }
    )


@app.get("/health")
def health():
    """Simple health check endpoint"""
    return {
        "status": "running",
        "model": DEPLOYMENT,
        "endpoint": os.getenv("AZURE_OPENAI_ENDPOINT")
    }