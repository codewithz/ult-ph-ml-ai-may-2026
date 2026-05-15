"""
Plant Disease Detection App — Azure OpenAI GPT-4o Vision
=========================================================
Uses GPT-4o's vision capability to analyze plant leaf images and detect diseases.
Based on PlantVillage dataset disease classes for few-shot prompting.

Run:
    uvicorn main:app --reload --port 8000

Then open: http://localhost:8000
"""

import os
import base64
import json
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

# ─── Azure OpenAI Client ─────────────────────────────────────────────────────

client = AzureOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-02-15-preview",
)

DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")

# ─── PlantVillage Disease Classes (38 classes across 14 plants) ──────────────

PLANT_DISEASE_CLASSES = """
APPLE: Apple Scab, Black Rot, Cedar Apple Rust, Healthy
BLUEBERRY: Healthy
CHERRY: Powdery Mildew, Healthy
CORN (MAIZE): Cercospora Leaf Spot / Gray Leaf Spot, Common Rust, Northern Leaf Blight, Healthy
GRAPE: Black Rot, Esca (Black Measles), Leaf Blight (Isariopsis Leaf Spot), Healthy
ORANGE: Haunglongbing (Citrus Greening)
PEACH: Bacterial Spot, Healthy
PEPPER (BELL): Bacterial Spot, Healthy
POTATO: Early Blight, Late Blight, Healthy
RASPBERRY: Healthy
SOYBEAN: Healthy
SQUASH: Powdery Mildew
STRAWBERRY: Leaf Scorch, Healthy
TOMATO: Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot,
         Spider Mites (Two-spotted spider mite), Target Spot,
         Tomato Yellow Leaf Curl Virus, Tomato Mosaic Virus, Healthy
"""

SYSTEM_PROMPT = f"""You are an expert plant pathologist and agricultural scientist specializing in plant disease detection.
You have been trained on the PlantVillage dataset which contains images of the following plants and diseases:

{PLANT_DISEASE_CLASSES}

When analyzing a plant leaf image, you must:
1. Identify the plant species
2. Diagnose whether it is healthy or diseased
3. If diseased, name the specific disease from the PlantVillage classes above
4. Provide a confidence level (High / Medium / Low)
5. Describe visible symptoms that led to your diagnosis
6. Recommend treatment or management strategies
7. Indicate urgency level (Critical / Moderate / Low)

Always respond in the following JSON format:
{{
  "plant": "Plant name (e.g., Tomato, Corn, Apple)",
  "condition": "Healthy or Disease name",
  "confidence": "High / Medium / Low",
  "confidence_percentage": "e.g., 92%",
  "symptoms_observed": ["symptom 1", "symptom 2", "symptom 3"],
  "disease_description": "Brief description of the disease and how it spreads",
  "treatment": ["treatment step 1", "treatment step 2", "treatment step 3"],
  "prevention": ["prevention tip 1", "prevention tip 2"],
  "urgency": "Critical / Moderate / Low",
  "urgency_reason": "Why this urgency level was assigned",
  "additional_notes": "Any other relevant observations"
}}

If the image is not a plant leaf or is unclear, set plant to "Unknown" and explain in additional_notes."""

# ─── FastAPI App ──────────────────────────────────────────────────────────────

app = FastAPI(title="Plant Disease Detection - Azure OpenAI")

# ─── API Endpoints ────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Serve the main web UI."""
    html_path = Path(__file__).parent / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text())
    return HTMLResponse(content="<h1>index.html not found. Place it in the app/ folder.</h1>")


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    """
    Analyze an uploaded plant leaf image using GPT-4o Vision.
    Returns disease diagnosis, confidence, symptoms, and treatment plan.
    """
    # Validate file type
    allowed_types = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Allowed: JPEG, PNG, WebP, GIF"
        )

    # Read and encode image to base64
    image_data = await file.read()
    if len(image_data) > 20 * 1024 * 1024:  # 20MB limit
        raise HTTPException(status_code=400, detail="Image too large. Max size: 20MB")

    base64_image = base64.b64encode(image_data).decode("utf-8")
    media_type = file.content_type

    try:
        # Call Azure OpenAI GPT-4o Vision
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Please analyze this plant leaf image and diagnose any diseases. Respond strictly in the JSON format specified."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{base64_image}",
                                "detail": "high"  # Use high detail for better accuracy
                            }
                        }
                    ]
                }
            ],
            max_tokens=1000,
            temperature=0.1,  # Low temperature for consistent, factual diagnoses
        )

        raw_response = response.choices[0].message.content.strip()

        # Clean JSON if wrapped in markdown code blocks
        if raw_response.startswith("```"):
            raw_response = raw_response.split("```")[1]
            if raw_response.startswith("json"):
                raw_response = raw_response[4:]

        diagnosis = json.loads(raw_response)

        return JSONResponse(content={
            "success": True,
            "filename": file.filename,
            "diagnosis": diagnosis,
            "model_used": DEPLOYMENT_NAME,
            "tokens_used": response.usage.total_tokens if response.usage else None
        })

    except json.JSONDecodeError:
        # If GPT doesn't return valid JSON, return raw text
        return JSONResponse(content={
            "success": True,
            "filename": file.filename,
            "diagnosis": {"raw_response": raw_response, "additional_notes": "Response was not in JSON format"},
            "model_used": DEPLOYMENT_NAME
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Azure OpenAI error: {str(e)}")


@app.post("/ask")
async def ask_question(file: UploadFile = File(None), question: str = "What disease does this plant have?"):
    """
    Ask a custom question about an uploaded plant image.
    """
    if not file:
        raise HTTPException(status_code=400, detail="No image uploaded")

    image_data = await file.read()
    base64_image = base64.b64encode(image_data).decode("utf-8")

    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{file.content_type};base64,{base64_image}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ],
            max_tokens=800,
            temperature=0.2,
        )

        return JSONResponse(content={
            "success": True,
            "question": question,
            "answer": response.choices[0].message.content,
            "tokens_used": response.usage.total_tokens if response.usage else None
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Azure OpenAI error: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "model": DEPLOYMENT_NAME}


@app.get("/diseases")
async def list_diseases():
    """Return list of all detectable plant diseases (PlantVillage classes)."""
    return JSONResponse(content={
        "total_classes": 38,
        "plants_covered": 14,
        "source": "PlantVillage Dataset",
        "classes": PLANT_DISEASE_CLASSES.strip()
    })