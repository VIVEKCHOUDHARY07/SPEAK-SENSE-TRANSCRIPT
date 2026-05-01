import asyncio
import os
import shutil
import logging
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel

os.environ["HF_HOME"] = "D:/huggingface_cache"

# --- CONFIGURATION ---
MODEL_SIZE = "small"  # Much faster and lower RAM than medium
DEVICE = "cpu"
COMPUTE_TYPE = "int8"  # Uses CTranslate2's specialized 8-bit quantization
MAX_CONCURRENT_JOBS = 1  # Ensures only one transcription runs at a time to save RAM

# Filler words to auto-detect
FILLER_WORDS = {"um", "uh", "er", "ah", "like", "hmm", "you know"}

# --- LIFESPAN HANDLER ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles startup and shutdown for the ML model."""
    global model
    logging.info(f"Loading Whisper Small (int8) via CTranslate2...")
    try:
        # CTranslate2 uses memory mapping to prevent 'bad allocation'[cite: 1]
        model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
        logging.info("Model loaded successfully!")
    except Exception as e:
        logging.error(f"Failed to load model: {e}")
        raise e
    
    yield
    
    # Cleanup logic (if any) goes here
    logging.info("Shutting down service.")

# --- SETUP ---
app = FastAPI(title="Speaksense CTranslate2 Service", lifespan=lifespan)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables
model = None
semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_JOBS)

@app.get("/health")
async def health_check():
    """Health check for Spring Boot AnalysisService.check()[cite: 1]."""
    return "Transcription Service Up and Running..."

def run_transcription(file_path: str):
    """
    Inference logic using faster-whisper.
    Matches your exact JSON structure for the Spring Boot backend[cite: 1].
    """
    segments, info = model.transcribe(file_path, beam_size=5, word_timestamps=True)

    formatted_segments = []
    full_text = ""

    for segment in segments:
        word_list = []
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
        "full_text": full_text.strip(),
        "segments": formatted_segments
    }

@app.post("/transcribe")
async def transcribe_endpoint(file: UploadFile):
    """Accepts audio and returns analysis to Spring Boot[cite: 1]."""
    
    # 1. Validation
    allowed_extensions = {".wav", ".mp3", ".m4a", ".webm", ".ogg"}
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail="Unsupported file format.")

    # 2. Save Temp File
    temp_filename = f"temp_{file.filename}"
    try:
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 3. Semaphore-controlled Execution
        async with semaphore:
            logger.info(f"Processing transcription for {file.filename}")
            # Run in executor to prevent blocking the FastAPI event loop[cite: 1]
            result = await asyncio.get_event_loop().run_in_executor(
                executor, run_transcription, temp_filename
            )

        return JSONResponse(content=result)

    except Exception as e:
        logger.error(f"Error processing {file.filename}: {e}")
        raise HTTPException(status_code=500, detail="Transcription failed.")
    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)

if __name__ == "__main__":
    import uvicorn
    # Port 8002 as expected by your Spring Boot application.properties[cite: 1]
    uvicorn.run(app, host="0.0.0.0", port=8002)