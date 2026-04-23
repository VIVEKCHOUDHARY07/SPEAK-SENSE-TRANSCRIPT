import asyncio
import os
import shutil
import logging
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel

# --- CONFIGURATION ---
MODEL_SIZE = "medium"  # Good balance of speed/accuracy
DEVICE = "cpu"  # Use "cuda" if deploying on GPU
COMPUTE_TYPE = "int8"  # Optimized for CPU RAM usage
MAX_CONCURRENT_JOBS = 2  # RAM SAFETY: Only 2 transcriptions allowed at once

# Filler words to auto-detect
FILLER_WORDS = {"um", "uh", "er", "ah", "like", "hmm", "you know"}

# --- SETUP ---
app = FastAPI(title="Speaksense ML Service")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for model and queue management
model = None
semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_JOBS)


@app.on_event("startup")
def load_model():
    """Loads the ML model once on server start to save RAM."""
    global model
    logger.info(f"Loading Whisper Model ({MODEL_SIZE})...")
    try:
        model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
        logger.info("Model loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise e


def run_transcription(file_path: str):
    """
    Blocking function that performs the heavy ML lifting.
    Returns the exact JSON structure required.
    """
    # Enable word_timestamps to get start/end for every word
    segments, info = model.transcribe(file_path, beam_size=5, word_timestamps=True)

    formatted_segments = []
    full_text = ""

    for segment in segments:
        word_list = []

        # Process individual words
        if segment.words:
            for w in segment.words:
                clean_word = w.word.strip().lower().replace(",", "").replace(".", "")

                word_list.append({
                    "word": w.word,
                    "start": round(w.start, 2),
                    "end": round(w.end, 2),
                    "probability": round(w.probability, 2),
                    "is_filler": clean_word in FILLER_WORDS
                })

        formatted_segments.append({
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "text": segment.text.strip(),
            "words": word_list
        })

        full_text += segment.text + " "

    return {
        "language": info.language,
        "language_probability": round(info.language_probability, 2),
        "duration": round(info.duration, 2),
        "text": full_text.strip(),
        "segments": formatted_segments
    }


@app.post("/transcribe")
async def transcribe_endpoint(file: UploadFile):
    """
    Endpoint that accepts audio, queues it if busy, and returns analysis.
    """

    # 1. Validation
    allowed_extensions = {".wav", ".mp3", ".m4a", ".webm", ".ogg"}
    file_ext = os.path.splitext(file.filename)[1].lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported file format. Allowed: {allowed_extensions}")

    # 2. Save Temp File
    temp_filename = f"temp_{file.filename}"
    try:
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 3. Queue & Execute
        # If 2 jobs are running, this line waits here (Non-blocking for server)
        async with semaphore:
            logger.info(f"Starting transcription for {file.filename}")

            # Run the blocking code in a separate thread
            result = await asyncio.get_event_loop().run_in_executor(
                executor,
                run_transcription,
                temp_filename
            )

        return JSONResponse(content=result)

    except Exception as e:
        logger.error(f"Error processing {file.filename}: {e}")
        raise HTTPException(status_code=500, detail="Transcription failed.")

    finally:
        # 4. Cleanup
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
            logger.info(f"Cleaned up {temp_filename}")