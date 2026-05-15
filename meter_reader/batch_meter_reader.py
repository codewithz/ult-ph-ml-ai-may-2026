"""
╔══════════════════════════════════════════════════════════════╗
║         BATCH METER READER — Azure OpenAI Vision            ║
║                                                              ║
║  Reads all meter images from an input folder,               ║
║  extracts the numeric reading using GPT Vision,             ║
║  saves results to CSV + JSON, and moves processed           ║
║  images to a 'processed' subfolder.                         ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import base64
import shutil
import json
import csv
from datetime import datetime
from pathlib import Path
from openai import AzureOpenAI
from dotenv import load_dotenv

# ──────────────────────────────────────────────────────────────
# 1. CONFIGURATION
# ──────────────────────────────────────────────────────────────
load_dotenv()

client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)

DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ──────────────────────────────────────────────────────────────
# 2. HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────────

def encode_image_to_base64(image_path: str) -> str:
    """Convert a local image file to a base64 string for the API."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_mime_type(file_path: str) -> str:
    """Return the MIME type based on file extension."""
    ext = Path(file_path).suffix.lower()
    mapping = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }
    return mapping.get(ext, "image/jpeg")


def read_single_meter(image_path: str) -> dict:
    """
    Send one meter image to Azure OpenAI and return a result dict.

    Returns a dictionary with keys:
        filename, reading, status, error, timestamp
    """
    filename = Path(image_path).name
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        base64_image = encode_image_to_base64(image_path)
        mime_type = get_mime_type(image_path)

        response = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise meter reading assistant. "
                        "Your only job is to extract the numeric value shown on a meter dial or digital display. "
                        "Return ONLY the number — no units, no labels, no explanation, no extra text whatsoever."
                    )
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{base64_image}",
                                "detail": "high"
                            }
                        },
                        {
                            "type": "text",
                            "text": (
                                "Look at this meter image carefully. "
                                "What is the numeric reading displayed on the meter? "
                                "Return ONLY the number — no units, no extra words."
                            )
                        }
                    ]
                }
            ],
            max_completion_tokens=100,
            temperature=0
        )

        reading = response.choices[0].message.content.strip()

        return {
            "filename": filename,
            "reading": reading,
            "status": "success",
            "error": None,
            "timestamp": timestamp
        }

    except Exception as e:
        return {
            "filename": filename,
            "reading": None,
            "status": "failed",
            "error": str(e),
            "timestamp": timestamp
        }


# ──────────────────────────────────────────────────────────────
# 3. FOLDER SETUP
# ──────────────────────────────────────────────────────────────

def setup_folders(input_folder: str) -> dict:
    """
    Validate input folder exists and create output subfolders.
    Returns a dict of Path objects for each folder.
    """
    input_path = Path(input_folder)

    if not input_path.exists():
        raise FileNotFoundError(f"Input folder not found: '{input_folder}'")

    processed_path = input_path / "processed"
    failed_path    = input_path / "failed"
    reports_path   = input_path / "reports"

    processed_path.mkdir(exist_ok=True)
    failed_path.mkdir(exist_ok=True)
    reports_path.mkdir(exist_ok=True)

    return {
        "input":     input_path,
        "processed": processed_path,
        "failed":    failed_path,
        "reports":   reports_path
    }


def collect_images(input_path: Path) -> list:
    """
    Collect all supported image files in the top-level input folder.
    Skips subfolders (processed, failed, reports).
    """
    images = [
        f for f in input_path.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(images)


# ──────────────────────────────────────────────────────────────
# 4. SAVE RESULTS
# ──────────────────────────────────────────────────────────────

def save_csv(results: list, reports_path: Path) -> Path:
    """Save all results to a timestamped CSV file."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = reports_path / f"meter_readings_{ts}.csv"

    fieldnames = ["filename", "reading", "status", "error", "timestamp"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    return csv_path


def save_json(results: list, reports_path: Path) -> Path:
    """Save all results to a timestamped JSON file with summary metadata."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = reports_path / f"meter_readings_{ts}.json"

    output = {
        "generated_at":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_images":  len(results),
        "successful":    sum(1 for r in results if r["status"] == "success"),
        "failed":        sum(1 for r in results if r["status"] == "failed"),
        "readings":      results
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return json_path


# ──────────────────────────────────────────────────────────────
# 5. MOVE IMAGES
# ──────────────────────────────────────────────────────────────

def move_image(image_path: Path, destination_folder: Path) -> None:
    """Move an image to the destination folder. Handles filename conflicts."""
    destination = destination_folder / image_path.name

    if destination.exists():
        ts = datetime.now().strftime("%H%M%S")
        destination = destination_folder / f"{image_path.stem}_{ts}{image_path.suffix}"

    shutil.move(str(image_path), str(destination))


# ──────────────────────────────────────────────────────────────
# 6. DISPLAY HELPERS
# ──────────────────────────────────────────────────────────────

def print_header():
    print("\n" + "=" * 62)
    print("      BATCH METER READER  —  Azure OpenAI Vision")
    print("=" * 62)


def print_summary(results: list, csv_path: Path, json_path: Path):
    total   = len(results)
    success = sum(1 for r in results if r["status"] == "success")
    failed  = total - success

    print("\n" + "-" * 62)
    print(f"  {'#':<4} {'Filename':<28} {'Reading':<14} Status")
    print("-" * 62)

    for i, r in enumerate(results, 1):
        reading = r["reading"] if r["reading"] else "—"
        icon    = "OK" if r["status"] == "success" else "FAIL"
        print(f"  {i:<4} {r['filename']:<28} {reading:<14} [{icon}]")

    print("-" * 62)
    print(f"  Total: {total}  |  Success: {success}  |  Failed: {failed}")
    print("-" * 62)
    print(f"\n  CSV  saved  ->  {csv_path}")
    print(f"  JSON saved  ->  {json_path}\n")


# ──────────────────────────────────────────────────────────────
# 7. MAIN BATCH FUNCTION
# ──────────────────────────────────────────────────────────────

def batch_process(input_folder: str):
    """
    Orchestrates the full batch pipeline:
        setup folders -> collect images -> read each -> save reports -> move files
    """
    print_header()

    try:
        folders = setup_folders(input_folder)
    except FileNotFoundError as e:
        print(f"\n  ERROR: {e}")
        print("  Please check the folder path and try again.")
        return

    images = collect_images(folders["input"])

    if not images:
        print(f"\n  No images found in: {input_folder}")
        print(f"  Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}")
        return

    print(f"\n  Input    : {folders['input']}")
    print(f"  Processed: {folders['processed']}")
    print(f"  Failed   : {folders['failed']}")
    print(f"  Reports  : {folders['reports']}")
    print(f"\n  Found {len(images)} image(s). Starting...\n")

    results = []

    for i, image_path in enumerate(images, 1):
        print(f"  [{i}/{len(images)}] {image_path.name} ... ", end="", flush=True)

        result = read_single_meter(str(image_path))
        results.append(result)

        if result["status"] == "success":
            print(f"Reading: {result['reading']}")
            move_image(image_path, folders["processed"])
        else:
            print(f"FAILED — {result['error']}")
            move_image(image_path, folders["failed"])

    csv_path  = save_csv(results, folders["reports"])
    json_path = save_json(results, folders["reports"])

    print_summary(results, csv_path, json_path)


# ──────────────────────────────────────────────────────────────
# 8. ENTRY POINT
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print_header()
    print("\n  Enter the full path to the folder containing meter images.")
    print("  Windows example : C:\\Users\\You\\Desktop\\meters")
    print("  Mac/Linux example: /home/you/Desktop/meters\n")

    folder = input("  Folder path: ").strip().strip('"').strip("'")

    if not folder:
        print("\n  No path entered. Exiting.")
    else:
        batch_process(folder)