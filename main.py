# main.py
import os
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse, HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import shutil
from pathlib import Path
import time
import logging
import gc
import sys
import tempfile
import json
from concurrent.futures import ThreadPoolExecutor
import threading
import queue
from typing import Dict, Optional, List
import subprocess

# Configuration from environment
TRANSCRIPTION_MODE = os.environ.get("TRANSCRIPTION_MODE", "local").lower()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_TRANSCRIPTION_MODEL = os.environ.get("OPENAI_TRANSCRIPTION_MODEL", "gpt-4o-transcribe-diarize")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3")
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "float16")
WHISPER_BATCH_SIZE = int(os.environ.get("WHISPER_BATCH_SIZE", "16"))
HF_TOKEN = os.environ.get("HF_TOKEN", "")
IDLE_TIMEOUT = int(os.environ.get("IDLE_TIMEOUT_MINUTES", "10")) * 60  # seconds

# Configurable paths (no hardcoded /app/temp)
_app_dir = os.path.dirname(os.path.abspath(__file__))
TEMP_DIR = os.environ.get("WHISPER_TEMP_DIR", os.path.join(_app_dir, "temp"))
UPLOAD_DIR = os.environ.get("WHISPER_UPLOAD_DIR", os.path.join(_app_dir, "uploads"))

# Import audio chunker for large file handling
from audio_chunker import AudioChunker, check_file_size, MAX_FILE_SIZE_MB

# Conditional imports based on mode
if TRANSCRIPTION_MODE == "local":
    import whisperx
    import torch
elif TRANSCRIPTION_MODE == "api":
    from openai import OpenAI

# Set up logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="Whisper Transcription API",
    description="Audio transcription service with speaker diarization support",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
model = None
align_model_cache = {}  # {language_code: (model_a, metadata)}
diarize_pipeline = None  # Lazy-loaded on first diarization request
openai_client = None  # OpenAI SDK client for API mode
_last_activity_time = time.time()
_models_loaded = False

MAX_CONCURRENT_TRANSCRIPTIONS = 3
transcription_executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_TRANSCRIPTIONS)
job_queue = queue.Queue()
active_jobs: Dict[str, dict] = {}
job_threads: Dict[str, threading.Thread] = {}
status_update_threads: Dict[str, threading.Event] = {}
STATUS_UPDATE_INTERVAL = 1.0


# --- Model helpers ---

def _get_device():
    """Get the compute device (cuda or cpu)."""
    if TRANSCRIPTION_MODE == "local" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _get_align_model(language_code: str, device: str):
    """Get or load alignment model for the specified language. Cached per language."""
    global align_model_cache
    if language_code not in align_model_cache:
        logger.info(f"Loading alignment model for language: {language_code}")
        try:
            model_a, metadata = whisperx.load_align_model(
                language_code=language_code, device=device
            )
            align_model_cache[language_code] = (model_a, metadata)
        except Exception as e:
            logger.warning(f"Alignment model not available for '{language_code}': {e}. Skipping alignment.")
            return None, None
    return align_model_cache[language_code]


def _get_diarize_pipeline(device: str):
    """Lazy-load the diarization pipeline on first use."""
    global diarize_pipeline
    if diarize_pipeline is None:
        logger.info("Loading diarization pipeline (first request)...")
        from whisperx.diarize import DiarizationPipeline
        diarize_pipeline = DiarizationPipeline(use_auth_token=HF_TOKEN, device=device)
        logger.info("Diarization pipeline loaded.")
    return diarize_pipeline


def _get_audio_duration(file_path: str) -> float:
    """Get audio duration in seconds using ffprobe."""
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
             '-of', 'default=noprint_wrappers=1:nokey=1', file_path],
            check=True, stdout=subprocess.PIPE, text=True
        )
        return float(result.stdout.strip())
    except Exception as e:
        logger.warning(f"Could not determine audio duration: {e}")
        return 0


# --- Idle timeout & model lifecycle ---

def _load_model():
    """Load the WhisperX model. Called at startup and after idle reload."""
    global model, _models_loaded
    device = _get_device()
    compute_type = WHISPER_COMPUTE_TYPE if device == "cuda" else "int8"
    logger.info(f"Loading WhisperX model '{WHISPER_MODEL}' on {device} with {compute_type}...")
    model = whisperx.load_model(WHISPER_MODEL, device=device, compute_type=compute_type)
    _models_loaded = True
    logger.info(f"WhisperX model '{WHISPER_MODEL}' loaded successfully!")


def _unload_models():
    """Unload all models from GPU to free VRAM."""
    global model, align_model_cache, diarize_pipeline, _models_loaded
    if not _models_loaded:
        return
    logger.info("Unloading models after idle timeout...")
    model = None
    align_model_cache.clear()
    diarize_pipeline = None
    _models_loaded = False
    if TRANSCRIPTION_MODE == "local" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    logger.info("Models unloaded. GPU memory freed.")


def _ensure_model_loaded():
    """Ensure model is loaded, reloading if it was unloaded after idle."""
    global _last_activity_time
    _last_activity_time = time.time()
    if TRANSCRIPTION_MODE == "local" and model is None:
        _load_model()


def _idle_monitor():
    """Background thread that unloads models after idle timeout."""
    while True:
        time.sleep(60)  # Check every minute
        if IDLE_TIMEOUT <= 0:
            continue
        if not _models_loaded:
            continue
        # Don't unload if there are active processing jobs
        active_processing = any(
            j["status"] == "processing" for j in active_jobs.values()
        )
        if active_processing:
            continue
        if time.time() - _last_activity_time > IDLE_TIMEOUT:
            _unload_models()


# --- Lifecycle ---

@app.on_event("startup")
async def startup_event():
    global model, openai_client

    # Create directories
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    if TRANSCRIPTION_MODE == "local":
        _load_model()

        # Start idle monitor
        if IDLE_TIMEOUT > 0:
            threading.Thread(target=_idle_monitor, daemon=True).start()
            logger.info(f"Idle monitor started (timeout: {IDLE_TIMEOUT // 60} min)")
    else:
        logger.info(f"Using OpenAI API for transcription (model: {OPENAI_TRANSCRIPTION_MODEL})")
        if not OPENAI_API_KEY:
            logger.warning("OPENAI_API_KEY not set. API transcription will fail.")
        else:
            openai_client = OpenAI(api_key=OPENAI_API_KEY)


@app.on_event("shutdown")
async def shutdown_event():
    global align_model_cache, diarize_pipeline
    logger.info("Shutting down transcription executor...")
    transcription_executor.shutdown(wait=False)
    for job_id in list(job_threads.keys()):
        await terminate_job(job_id)
    for job_id, stop_event in list(status_update_threads.items()):
        stop_event.set()
    # Clear model caches
    align_model_cache.clear()
    diarize_pipeline = None
    if TRANSCRIPTION_MODE == "local" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


# --- File utilities ---

def cleanup_file(file_path: str):
    """Clean up temporary file and force garbage collection."""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"Cleaned up temporary file: {file_path}")
        gc.collect()
    except Exception as e:
        logger.error(f"Error cleaning up file {file_path}: {str(e)}")


def _convert_to_mp3(file_path: str) -> Optional[str]:
    """Convert audio/video to MP3 format optimized for transcription. Returns temp path or None."""
    file_extension = Path(file_path).suffix.lower()
    if file_extension in ['.mp4', '.mkv', '.wav', '.m4a', '.ogg', '.flac', '.mov']:
        temp_mp3 = os.path.join(os.path.dirname(file_path), f"temp_api_{os.urandom(4).hex()}.mp3")
        cmd = [
            'ffmpeg', '-i', file_path,
            '-vn', '-ar', '16000', '-ac', '1',
            '-c:a', 'libmp3lame', '-q:a', '4', '-y',
            temp_mp3
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        logger.info(f"Converted to MP3 format: {temp_mp3}")
        return temp_mp3
    return None


# --- Status update thread ---

def update_job_status(job_id: str):
    """Periodically update job status with progress information."""
    stop_event = status_update_threads[job_id]
    job_info = active_jobs[job_id]

    if "detailed_progress" not in job_info:
        job_info["detailed_progress"] = {
            "current_position": 0,
            "total_duration": 0,
            "current_text": "",
            "processed_segments": [],
            "last_update_time": time.time()
        }

    while not stop_event.is_set() and job_id in active_jobs and active_jobs[job_id]["status"] == "processing":
        current_time = time.time()
        job_info["detailed_progress"]["last_update_time"] = current_time

        # Use chunker progress if available
        if "chunker" in job_info:
            chunker_progress = job_info["chunker"].get_progress()
            job_info["progress"] = chunker_progress

            if "current_chunk_progress" in job_info:
                chunk_progress = job_info["current_chunk_progress"]
                if chunker_progress["total_chunks"] > 0:
                    chunk_weight = 1.0 / chunker_progress["total_chunks"]
                    additional_percentage = chunk_progress.get("percentage", 0) * chunk_weight
                    adjusted_percentage = chunker_progress["percentage"] + additional_percentage
                    job_info["progress"]["percentage"] = min(100.0, adjusted_percentage)

        # Use stage-based progress for local mode (no chunker)
        elif "current_chunk_progress" in job_info:
            job_info["progress"] = job_info["current_chunk_progress"]

        # Include partial transcription results
        if "partial_result" in job_info:
            job_info["detailed_progress"]["current_text"] = job_info["partial_result"].get("text", "")
            job_info["detailed_progress"]["processed_segments"] = job_info["partial_result"].get("segments", [])

        time.sleep(STATUS_UPDATE_INTERVAL)

    if job_id in status_update_threads:
        del status_update_threads[job_id]
    logger.info(f"Status update thread for job {job_id} stopped")


# --- Core processing ---

def process_large_file(file_path: str, job_id: str) -> dict:
    """Process audio file with mode-appropriate transcription."""
    try:
        if not os.path.exists(file_path):
            raise Exception(f"Audio file not found: {file_path}")

        # Ensure model is loaded (may have been unloaded after idle)
        _ensure_model_loaded()

        logger.info(f"Starting transcription for job {job_id}")
        active_jobs[job_id]["status"] = "processing"
        active_jobs[job_id]["partial_result"] = {"text": "", "segments": []}

        # Start status update thread
        status_update_threads[job_id] = threading.Event()
        threading.Thread(target=update_job_status, args=(job_id,), daemon=True).start()

        gc.collect()

        diarize = active_jobs[job_id].get("diarize", False)

        if TRANSCRIPTION_MODE == "local":
            result = process_with_local_model(file_path, job_id, diarize)
        else:
            result = process_with_openai_api(file_path, job_id, diarize)

        # Stop the status update thread
        if job_id in status_update_threads:
            status_update_threads[job_id].set()

        logger.info(f"Transcription completed for job {job_id}")
        active_jobs[job_id]["status"] = "completed"
        active_jobs[job_id]["result"] = {
            "text": result["text"],
            "segments": result.get("segments", []),
            "word_segments": result.get("word_segments", []),
            "language": result.get("language", ""),
        }
        logger.info(f"Result for job {job_id}: {result['text'][:200]}...")
        return result
    except Exception as e:
        error_msg = f"Error during transcription: {str(e)}"
        logger.error(f"Job {job_id}: {error_msg}")
        active_jobs[job_id]["status"] = "failed"
        active_jobs[job_id]["error"] = error_msg
        if TRANSCRIPTION_MODE == "local" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise
    finally:
        if job_id in status_update_threads:
            status_update_threads[job_id].set()
        if job_id in job_threads:
            del job_threads[job_id]
        gc.collect()


# --- Local mode (WhisperX) ---

def process_with_local_model(file_path: str, job_id: str = None, diarize: bool = False) -> dict:
    """Process audio using WhisperX with optional diarization."""
    device = _get_device()

    try:
        # Step 1: Load audio
        logger.info(f"Loading audio: {file_path}")
        audio = whisperx.load_audio(file_path)

        if job_id and job_id in active_jobs:
            active_jobs[job_id]["current_chunk_progress"] = {"percentage": 5, "stage": "transcribing"}

        # Step 2: Transcribe with batched inference
        logger.info(f"Transcribing with WhisperX (batch_size={WHISPER_BATCH_SIZE})...")
        result = model.transcribe(audio, batch_size=WHISPER_BATCH_SIZE)
        detected_language = result.get("language", "en")
        logger.info(f"Detected language: {detected_language}")

        if job_id and job_id in active_jobs:
            active_jobs[job_id]["current_chunk_progress"] = {"percentage": 50, "stage": "aligning"}
            active_jobs[job_id]["partial_result"] = {
                "text": " ".join([s.get("text", "").strip() for s in result.get("segments", [])]),
                "segments": result.get("segments", [])
            }

        # Step 3: Align for word-level timestamps
        model_a, metadata = _get_align_model(detected_language, device)
        if model_a is not None:
            result = whisperx.align(
                result["segments"], model_a, metadata, audio, device,
                return_char_alignments=False
            )
            logger.info("Alignment complete")
        else:
            logger.warning(f"Skipping alignment — no model for '{detected_language}'")

        if job_id and job_id in active_jobs:
            active_jobs[job_id]["current_chunk_progress"] = {"percentage": 75, "stage": "aligned"}

        # Step 4: Diarize (optional)
        if diarize:
            if job_id and job_id in active_jobs:
                active_jobs[job_id]["current_chunk_progress"] = {"percentage": 80, "stage": "diarizing"}

            logger.info("Running speaker diarization...")
            diarize_model = _get_diarize_pipeline(device)
            diarize_segments = diarize_model(audio)
            result = whisperx.assign_word_speakers(diarize_segments, result)
            logger.info("Diarization complete")

        if job_id and job_id in active_jobs:
            active_jobs[job_id]["current_chunk_progress"] = {"percentage": 100, "stage": "complete"}

        # Build result
        full_text = " ".join([seg.get("text", "").strip() for seg in result.get("segments", [])])
        output = {
            "text": full_text,
            "segments": result.get("segments", []),
            "word_segments": result.get("word_segments", []),
            "language": detected_language,
        }

        if job_id and job_id in active_jobs:
            active_jobs[job_id]["partial_result"] = {
                "text": full_text,
                "segments": result.get("segments", [])
            }

        return output

    except Exception as e:
        logger.error(f"WhisperX processing error: {str(e)}")
        if device == "cuda":
            torch.cuda.empty_cache()
        raise
    finally:
        if device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()


# --- API mode (OpenAI SDK) ---

def process_with_openai_api(file_path: str, job_id: str = None, diarize: bool = False) -> dict:
    """Process audio using OpenAI API with optional diarization."""
    if not OPENAI_API_KEY:
        raise Exception("OpenAI API key not provided. Set the OPENAI_API_KEY environment variable.")

    # Check if file needs chunking
    file_size_mb = check_file_size(file_path)

    if file_size_mb > MAX_FILE_SIZE_MB:
        logger.info(f"File size ({file_size_mb:.2f} MB) exceeds limit ({MAX_FILE_SIZE_MB} MB). Using chunking.")
        if job_id:
            return process_large_file_with_chunking(file_path, job_id, diarize)
        else:
            temp_job_id = f"temp_{int(time.time())}_{os.urandom(4).hex()}"
            active_jobs[temp_job_id] = {
                "status": "processing",
                "created_at": time.time(),
                "filename": os.path.basename(file_path),
                "terminated": False,
                "diarize": diarize
            }
            try:
                result = process_large_file_with_chunking(file_path, temp_job_id, diarize)
                del active_jobs[temp_job_id]
                return result
            except Exception:
                if temp_job_id in active_jobs:
                    del active_jobs[temp_job_id]
                raise
    else:
        logger.info(f"File size ({file_size_mb:.2f} MB) within limit. Processing normally.")
        return process_single_file_with_api(file_path, job_id, diarize)


def process_single_file_with_api(file_path: str, job_id: str = None, diarize: bool = False) -> dict:
    """Process a single file with the OpenAI API using the SDK."""
    logger.info(f"Sending file to OpenAI API: {file_path}")
    temp_mp3 = None
    client = openai_client or OpenAI(api_key=OPENAI_API_KEY)

    try:
        # Convert to MP3 if needed
        temp_mp3 = _convert_to_mp3(file_path)
        processing_path = temp_mp3 or file_path

        # Track duration for progress
        if job_id and job_id in active_jobs:
            total_duration = _get_audio_duration(processing_path)
            if "detailed_progress" in active_jobs[job_id]:
                active_jobs[job_id]["detailed_progress"]["total_duration"] = total_duration

        # Call OpenAI API via SDK
        with open(processing_path, "rb") as audio_file:
            if diarize:
                # Use diarization model with diarized_json format
                transcript = client.audio.transcriptions.create(
                    file=audio_file,
                    model="gpt-4o-transcribe-diarize",
                    response_format="diarized_json",
                    chunking_strategy="auto",
                )
            else:
                # Use standard transcription model
                use_model = OPENAI_TRANSCRIPTION_MODEL if OPENAI_TRANSCRIPTION_MODEL != "gpt-4o-transcribe-diarize" else "gpt-4o-transcribe"
                transcript = client.audio.transcriptions.create(
                    file=audio_file,
                    model=use_model,
                    response_format="verbose_json",
                    timestamp_granularities=["segment"],
                )

        # Normalize response to unified format
        result = _normalize_api_response(transcript, diarize)

        # Update job progress
        if job_id and job_id in active_jobs:
            active_jobs[job_id]["partial_result"] = result
            active_jobs[job_id]["current_chunk_progress"] = {"percentage": 100}

        return result

    except Exception as e:
        logger.error(f"Error in OpenAI API transcription: {str(e)}")
        raise
    finally:
        if temp_mp3 and os.path.exists(temp_mp3):
            try:
                os.remove(temp_mp3)
                logger.info(f"Cleaned up temporary MP3 file: {temp_mp3}")
            except Exception as e:
                logger.warning(f"Failed to clean up temporary MP3 file: {e}")


def _normalize_api_response(transcript, diarize: bool) -> dict:
    """Normalize OpenAI API response to our unified format."""
    # The SDK returns different shapes depending on response_format
    # Convert to dict if it's a Pydantic model
    if hasattr(transcript, 'model_dump'):
        data = transcript.model_dump()
    elif hasattr(transcript, 'to_dict'):
        data = transcript.to_dict()
    else:
        data = dict(transcript) if not isinstance(transcript, dict) else transcript

    text = data.get("text", "")
    language = data.get("language", "")
    segments = []

    if diarize:
        # diarized_json format has segments with speaker labels
        for seg in data.get("segments", []):
            segments.append({
                "start": seg.get("start", 0),
                "end": seg.get("end", 0),
                "text": seg.get("text", ""),
                "speaker": seg.get("speaker", ""),
            })
        # Build text from segments if not provided
        if not text and segments:
            text = " ".join(s["text"].strip() for s in segments)
    else:
        # verbose_json format
        for seg in data.get("segments", []):
            segments.append({
                "start": seg.get("start", 0),
                "end": seg.get("end", 0),
                "text": seg.get("text", ""),
            })

    return {
        "text": text,
        "segments": segments,
        "language": language,
    }


# --- Chunked processing ---

def process_large_file_with_chunking(file_path: str, job_id: str, diarize: bool = False) -> dict:
    """Process a large audio file by chunking it and processing each chunk."""
    logger.info(f"Processing large file with chunking: {file_path}")

    try:
        temp_dir = os.path.join(os.path.dirname(file_path), f"temp_chunks_{job_id}")
        os.makedirs(temp_dir, exist_ok=True)

        chunker = AudioChunker(file_path, output_dir=temp_dir)
        active_jobs[job_id]["chunker"] = chunker

        if "partial_result" not in active_jobs[job_id]:
            active_jobs[job_id]["partial_result"] = {"text": "", "segments": []}

        # Get total duration
        total_duration = _get_audio_duration(file_path)
        if "detailed_progress" in active_jobs[job_id]:
            active_jobs[job_id]["detailed_progress"]["total_duration"] = total_duration

        # Create chunks
        logger.info(f"Creating chunks for job {job_id}...")
        chunks = chunker.create_chunks()
        if not chunks:
            raise Exception("Failed to create chunks from the audio file")
        logger.info(f"Created {len(chunks)} chunks for processing")

        def process_chunk_with_updates(chunk_path: str) -> dict:
            active_jobs[job_id]["current_chunk_progress"] = {"percentage": 0}
            chunk_index = chunks.index(chunk_path) if chunk_path in chunks else -1
            logger.info(f"Processing chunk {chunk_index+1}/{len(chunks)}: {os.path.basename(chunk_path)}")

            # Simulate progress during API processing
            def simulate_chunk_progress():
                start_time = time.time()
                while (job_id in active_jobs and
                       active_jobs[job_id]["status"] == "processing" and
                       active_jobs[job_id].get("current_chunk_progress", {}).get("percentage", 0) < 100):
                    elapsed = time.time() - start_time
                    progress_pct = min(95.0, (elapsed / 5.0) * 100)
                    if job_id in active_jobs:
                        active_jobs[job_id]["current_chunk_progress"]["percentage"] = progress_pct
                    time.sleep(0.5)

            progress_thread = threading.Thread(target=simulate_chunk_progress, daemon=True)
            progress_thread.start()

            if TRANSCRIPTION_MODE == "local":
                result = process_with_local_model(chunk_path, job_id=None, diarize=diarize)
            else:
                result = process_single_file_with_api(chunk_path, job_id=None, diarize=diarize)

            # Update accumulated partial result
            if job_id in active_jobs and "partial_result" in active_jobs[job_id]:
                current_text = active_jobs[job_id]["partial_result"].get("text", "")
                current_segments = active_jobs[job_id]["partial_result"].get("segments", [])
                new_text = (current_text + " " + result["text"]).strip()
                active_jobs[job_id]["partial_result"]["text"] = new_text
                active_jobs[job_id]["partial_result"]["segments"] = current_segments + result.get("segments", [])

            active_jobs[job_id]["current_chunk_progress"] = {"percentage": 100}
            return result

        chunk_results = chunker.process_chunks(process_chunk_with_updates)
        active_jobs[job_id]["progress"] = chunker.get_progress()
        result = chunker.reassemble_transcriptions(chunk_results)
        chunker.cleanup()

        try:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
                logger.info(f"Removed temporary chunk directory: {temp_dir}")
        except Exception as e:
            logger.warning(f"Could not remove temporary directory {temp_dir}: {e}")

        return result

    except Exception as e:
        logger.error(f"Error in chunked processing: {str(e)}")
        raise


# --- API Endpoints ---

@app.get("/", response_class=HTMLResponse)
async def root():
    return """
    <html>
        <head>
            <title>Whisper Transcription Service</title>
            <style>
                body {
                    font-family: system-ui, -apple-system, sans-serif;
                    max-width: 800px;
                    margin: 0 auto;
                    padding: 2rem;
                    line-height: 1.6;
                }
                h1 { color: #2563eb; }
                .endpoint {
                    background: #f8fafc;
                    padding: 1rem;
                    border-radius: 0.5rem;
                    margin: 1rem 0;
                }
                .badge {
                    display: inline-block;
                    padding: 0.2rem 0.5rem;
                    border-radius: 0.25rem;
                    font-size: 0.8rem;
                    font-weight: bold;
                    margin-left: 0.5rem;
                }
                .new { background: #dcfce7; color: #166534; }
            </style>
        </head>
        <body>
            <h1>Whisper Transcription Service</h1>
            <p>Audio transcription with speaker diarization support.</p>

            <div class="endpoint">
                <h3>Transcribe Audio <span class="badge new">diarization</span></h3>
                <code>POST /transcribe/?diarize=true</code>
                <p>Submit audio for transcription. Add <code>?diarize=true</code> for speaker identification.</p>
            </div>

            <div class="endpoint">
                <h3>Check Job Status</h3>
                <code>GET /status/{job_id}?include_transcript=true</code>
            </div>

            <div class="endpoint">
                <h3>List Active Jobs</h3>
                <code>GET /jobs</code>
            </div>

            <div class="endpoint">
                <h3>Terminate Job</h3>
                <code>DELETE /jobs/{job_id}</code>
            </div>

            <div class="endpoint">
                <h3>Health Check</h3>
                <code>GET /health</code>
            </div>

            <div class="endpoint">
                <h3>Stream Transcript</h3>
                <code>GET /transcript/{job_id}</code>
            </div>
        </body>
    </html>
    """


@app.get("/health")
async def health_check():
    """Check the health status of the service."""
    if TRANSCRIPTION_MODE == "local" and model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if TRANSCRIPTION_MODE == "api" and not OPENAI_API_KEY:
        logger.warning("OPENAI_API_KEY not set. API transcription will fail.")

    response = {
        "status": "healthy",
        "transcription_mode": TRANSCRIPTION_MODE,
        "supported_formats": [".mp3", ".wav", ".m4a", ".mp4", ".ogg", ".flac", ".mkv", ".mov"],
        "active_jobs": len(active_jobs),
        "max_concurrent_jobs": MAX_CONCURRENT_TRANSCRIPTIONS,
        "diarization_supported": True,
    }

    if TRANSCRIPTION_MODE == "local":
        response["model"] = f"whisperx-{WHISPER_MODEL}"
        response["gpu_available"] = torch.cuda.is_available()
        response["compute_type"] = WHISPER_COMPUTE_TYPE
        response["max_file_size"] = "unlimited (chunking available for large files)"
        response["diarization_requires_hf_token"] = not bool(HF_TOKEN)
    else:
        response["model"] = OPENAI_TRANSCRIPTION_MODEL
        response["api_key_configured"] = bool(OPENAI_API_KEY)
        response["max_file_size"] = f"{MAX_FILE_SIZE_MB}MB (larger files automatically chunked)"
        response["chunking_enabled"] = True

    return JSONResponse(content=response)


@app.get("/jobs")
async def list_jobs():
    """List all active transcription jobs."""
    jobs_list = []
    for job_id, info in active_jobs.items():
        job_info = {
            "job_id": job_id,
            "status": info["status"],
            "created_at": info["created_at"],
            "filename": info["filename"]
        }
        if info["status"] == "failed" and "error" in info:
            job_info["message"] = info["error"]
        jobs_list.append(job_info)
    return JSONResponse(content={"jobs": jobs_list})


@app.delete("/jobs/{job_id}")
async def terminate_job(job_id: str):
    """Terminate a running transcription job."""
    if job_id not in active_jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    if active_jobs[job_id]["status"] not in ["processing", "queued"]:
        raise HTTPException(status_code=400, detail="Job is not running or queued")

    active_jobs[job_id]["terminated"] = True
    active_jobs[job_id]["status"] = "terminated"

    if job_id in status_update_threads:
        status_update_threads[job_id].set()
    if job_id in job_threads:
        del job_threads[job_id]

    return JSONResponse(content={"message": f"Job {job_id} terminated successfully"})


@app.get("/status/{job_id}")
async def get_job_status(job_id: str, include_transcript: bool = False):
    """Get the status of a transcription job."""
    if job_id not in active_jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job_info = active_jobs[job_id]
    response = {
        "job_id": job_id,
        "status": job_info["status"],
        "created_at": job_info["created_at"],
        "filename": job_info["filename"]
    }

    if job_info["status"] == "processing":
        if "progress" in job_info:
            response["progress"] = job_info["progress"]
        elif "chunker" in job_info:
            response["progress"] = job_info["chunker"].get_progress()

        if "detailed_progress" in job_info:
            response["detailed_progress"] = job_info["detailed_progress"]

        if "partial_result" in job_info and include_transcript:
            response["partial_result"] = {
                "text": job_info["partial_result"].get("text", ""),
                "segments": job_info["partial_result"].get("segments", [])
            }

    if job_info["status"] == "failed":
        response["message"] = job_info.get("error", "Unknown error occurred")
    elif job_info["status"] == "completed":
        if include_transcript:
            response["result"] = job_info.get("result", {})
        else:
            response["transcript_available"] = True
            if "result" in job_info and "text" in job_info["result"]:
                response["transcript_size"] = len(job_info["result"]["text"])

    return JSONResponse(content=response)


@app.get("/transcript/{job_id}")
async def get_transcript_streaming(job_id: str):
    """Stream the transcript for a completed job."""
    if job_id not in active_jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job_info = active_jobs[job_id]

    if job_info["status"] != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Job is not completed. Current status: {job_info['status']}"
        )

    if "result" not in job_info:
        raise HTTPException(status_code=404, detail="Transcript not found for this job")

    result = job_info["result"]

    async def generate():
        yield json.dumps(result, ensure_ascii=False)

    logger.info(f"Streaming transcript for job {job_id}")
    return StreamingResponse(generate(), media_type="application/json")


@app.post("/transcribe/")
async def transcribe_audio(
    file: UploadFile = File(...),
    diarize: bool = Query(False, description="Enable speaker diarization"),
):
    """Transcribe an audio file with optional speaker diarization."""
    logger.info(f"Received file: {file.filename} (diarize={diarize})")

    # Validate file extension
    file_extension = Path(file.filename).suffix.lower()
    valid_extensions = {'.mp3', '.wav', '.m4a', '.mp4', '.ogg', '.flac', '.mkv', '.mov'}

    if file_extension not in valid_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported types: {', '.join(valid_extensions)}"
        )

    # Validate diarization prerequisites
    if diarize and TRANSCRIPTION_MODE == "local" and not HF_TOKEN:
        raise HTTPException(
            status_code=400,
            detail="Diarization requires HF_TOKEN environment variable. "
                   "Set it to your HuggingFace access token with pyannote model access."
        )

    if diarize and TRANSCRIPTION_MODE == "api" and not OPENAI_API_KEY:
        raise HTTPException(
            status_code=400,
            detail="Diarization requires OPENAI_API_KEY environment variable."
        )

    # Create job
    job_id = f"job_{int(time.time())}_{os.urandom(4).hex()}"
    logger.info(f"Created job ID: {job_id}")

    temp_file_path = None
    try:
        temp_file_path = os.path.join(TEMP_DIR, f'whisper_{job_id}{file_extension}')
        with open(temp_file_path, 'wb') as temp_file:
            logger.info(f"Created temporary file: {temp_file_path}")

            active_jobs[job_id] = {
                "status": "uploading",
                "created_at": time.time(),
                "filename": file.filename,
                "terminated": False,
                "temp_file": temp_file_path,
                "diarize": diarize,
            }

            chunk_size = 1024 * 1024  # 1MB chunks
            while chunk := await file.read(chunk_size):
                temp_file.write(chunk)

        file_size = os.path.getsize(temp_file_path)
        logger.info(f"File saved. Size: {file_size:,} bytes")

        active_jobs[job_id]["status"] = "queued"
        future = transcription_executor.submit(process_large_file, temp_file_path, job_id)
        job_threads[job_id] = threading.current_thread()

        response = {
            "job_id": job_id,
            "status": "queued",
            "message": "Transcription job queued successfully",
            "diarize": diarize,
            "file_info": {
                "name": file.filename,
                "size": file_size
            }
        }
        logger.info(f"Job created: {json.dumps(response)}")
        return JSONResponse(content=response)

    except Exception as e:
        logger.error(f"Error during transcription: {str(e)}")
        if job_id in active_jobs:
            active_jobs[job_id]["status"] = "failed"
            active_jobs[job_id]["error"] = str(e)
        if temp_file_path and os.path.exists(temp_file_path):
            cleanup_file(temp_file_path)
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9673, log_level="debug")
