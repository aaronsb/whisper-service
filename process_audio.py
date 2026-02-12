# process_audio.py
import sys
import os
import json
import argparse
import logging
import subprocess
import gc
from pathlib import Path

# Import the audio chunker module
from audio_chunker import AudioChunker, check_file_size, MAX_FILE_SIZE_MB

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Configuration from environment
TRANSCRIPTION_MODE = os.environ.get("TRANSCRIPTION_MODE", "local").lower()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_TRANSCRIPTION_MODEL = os.environ.get("OPENAI_TRANSCRIPTION_MODEL", "gpt-4o-transcribe-diarize")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3")
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "float16")
WHISPER_BATCH_SIZE = int(os.environ.get("WHISPER_BATCH_SIZE", "16"))
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# Conditional imports
if TRANSCRIPTION_MODE == "local":
    import whisperx
    import torch
elif TRANSCRIPTION_MODE == "api":
    from openai import OpenAI


def process_audio_local(input_file, diarize=False):
    """Process audio using WhisperX with optional diarization."""
    device = "cuda" if (TRANSCRIPTION_MODE == "local" and torch.cuda.is_available()) else "cpu"
    compute_type = WHISPER_COMPUTE_TYPE if device == "cuda" else "int8"

    print(f"Processing {input_file} with WhisperX model '{WHISPER_MODEL}' on {device}...")

    # Load model and audio
    model = whisperx.load_model(WHISPER_MODEL, device=device, compute_type=compute_type)
    audio = whisperx.load_audio(input_file)

    # Transcribe
    result = model.transcribe(audio, batch_size=WHISPER_BATCH_SIZE)
    detected_language = result.get("language", "en")
    print(f"Detected language: {detected_language}")

    # Align for word-level timestamps
    try:
        model_a, metadata = whisperx.load_align_model(language_code=detected_language, device=device)
        result = whisperx.align(
            result["segments"], model_a, metadata, audio, device,
            return_char_alignments=False
        )
    except Exception as e:
        logger.warning(f"Alignment skipped for language '{detected_language}': {e}")

    # Diarize (optional)
    if diarize:
        if not HF_TOKEN:
            raise ValueError("Diarization requires HF_TOKEN environment variable.")
        from whisperx.diarize import DiarizationPipeline
        print("Running speaker diarization...")
        diarize_model = DiarizationPipeline(use_auth_token=HF_TOKEN, device=device)
        diarize_segments = diarize_model(audio)
        result = whisperx.assign_word_speakers(diarize_segments, result)
        print("Diarization complete")

    # Build output
    full_text = " ".join([seg.get("text", "").strip() for seg in result.get("segments", [])])
    output = {
        "text": full_text,
        "segments": result.get("segments", []),
        "word_segments": result.get("word_segments", []),
        "language": detected_language,
    }

    # Cleanup
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    return output


def process_audio_api(input_file, diarize=False):
    """Process audio using OpenAI API with optional diarization."""
    logger.info(f"Processing {input_file} with OpenAI API...")

    if not OPENAI_API_KEY:
        raise ValueError("OpenAI API key not provided. Set the OPENAI_API_KEY environment variable.")

    # Check if file needs chunking
    file_size_mb = check_file_size(input_file)

    if file_size_mb > MAX_FILE_SIZE_MB:
        logger.info(f"File size ({file_size_mb:.2f} MB) exceeds limit ({MAX_FILE_SIZE_MB} MB). Using chunking.")
        return process_large_file_with_chunking(input_file, diarize)
    else:
        logger.info(f"File size ({file_size_mb:.2f} MB) within limit. Processing normally.")
        return process_single_file_with_api(input_file, diarize)


def process_single_file_with_api(input_file, diarize=False):
    """Process a single file with the OpenAI API using the SDK."""
    client = OpenAI(api_key=OPENAI_API_KEY)
    temp_mp3 = None

    try:
        # Convert to MP3 if needed
        file_extension = Path(input_file).suffix.lower()
        if file_extension in ['.mp4', '.mkv', '.wav', '.m4a', '.ogg', '.flac', '.mov']:
            temp_mp3 = os.path.join(os.path.dirname(input_file), f"temp_api_{os.urandom(4).hex()}.mp3")
            cmd = [
                'ffmpeg', '-i', input_file,
                '-vn', '-ar', '16000', '-ac', '1',
                '-c:a', 'libmp3lame', '-q:a', '4', '-y',
                temp_mp3
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            logger.info(f"Converted to MP3: {temp_mp3}")
            processing_path = temp_mp3
        else:
            processing_path = input_file

        with open(processing_path, "rb") as audio_file:
            if diarize:
                transcript = client.audio.transcriptions.create(
                    file=audio_file,
                    model="gpt-4o-transcribe-diarize",
                    response_format="diarized_json",
                    chunking_strategy="auto",
                )
            else:
                use_model = OPENAI_TRANSCRIPTION_MODEL if OPENAI_TRANSCRIPTION_MODEL != "gpt-4o-transcribe-diarize" else "gpt-4o-transcribe"
                transcript = client.audio.transcriptions.create(
                    file=audio_file,
                    model=use_model,
                    response_format="verbose_json",
                    timestamp_granularities=["segment"],
                )

        # Normalize response
        if hasattr(transcript, 'model_dump'):
            data = transcript.model_dump()
        elif hasattr(transcript, 'to_dict'):
            data = transcript.to_dict()
        else:
            data = dict(transcript) if not isinstance(transcript, dict) else transcript

        text = data.get("text", "")
        language = data.get("language", "")
        segments = []

        for seg in data.get("segments", []):
            segment = {
                "start": seg.get("start", 0),
                "end": seg.get("end", 0),
                "text": seg.get("text", ""),
            }
            if diarize and "speaker" in seg:
                segment["speaker"] = seg["speaker"]
            segments.append(segment)

        if not text and segments:
            text = " ".join(s["text"].strip() for s in segments)

        return {"text": text, "segments": segments, "language": language}

    except Exception as e:
        logger.error(f"Error in OpenAI API transcription: {str(e)}")
        raise
    finally:
        if temp_mp3 and os.path.exists(temp_mp3):
            try:
                os.remove(temp_mp3)
            except Exception:
                pass


def process_large_file_with_chunking(input_file, diarize=False):
    """Process a large audio file by chunking it and processing each chunk."""
    logger.info(f"Processing large file with chunking: {input_file}")

    try:
        temp_dir = os.path.join(os.path.dirname(input_file), "temp_chunks")
        os.makedirs(temp_dir, exist_ok=True)

        chunker = AudioChunker(input_file, output_dir=temp_dir)
        chunks = chunker.create_chunks()
        if not chunks:
            raise Exception("Failed to create chunks from the audio file")

        logger.info(f"Created {len(chunks)} chunks for processing")

        def process_chunk(chunk_path):
            if TRANSCRIPTION_MODE == "local":
                return process_audio_local(chunk_path, diarize=diarize)
            else:
                return process_single_file_with_api(chunk_path, diarize=diarize)

        chunk_results = chunker.process_chunks(process_chunk)
        result = chunker.reassemble_transcriptions(chunk_results)
        chunker.cleanup()

        return result

    except Exception as e:
        logger.error(f"Error in chunked processing: {str(e)}")
        raise


def extract_audio_from_video(input_file, format_name="video"):
    """Extract audio from a video file to a temporary WAV file."""
    logger.info(f"Extracting audio from {format_name} file: {input_file}")

    temp_wav = os.path.join(os.path.dirname(input_file), f"temp_audio_{os.urandom(4).hex()}.wav")

    try:
        cmd = [
            'ffmpeg', '-i', input_file,
            '-vn', '-acodec', 'pcm_s16le',
            '-ar', '16000', '-ac', '1', '-y',
            temp_wav
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        logger.info(f"Audio extracted to: {temp_wav}")
        return temp_wav
    except subprocess.CalledProcessError as e:
        logger.error(f"Error extracting audio: {e.stderr.decode()}")
        if os.path.exists(temp_wav):
            os.remove(temp_wav)
        raise Exception(f"Failed to extract audio from {format_name}: {str(e)}")
    except Exception as e:
        logger.error(f"Unexpected error extracting audio: {str(e)}")
        if os.path.exists(temp_wav):
            os.remove(temp_wav)
        raise


def process_audio(input_file, diarize=False):
    """Process audio file using selected transcription method."""
    temp_file = None
    try:
        file_extension = Path(input_file).suffix.lower()

        # Extract audio from video files
        if file_extension in ['.mkv', '.mp4', '.mov']:
            temp_file = extract_audio_from_video(input_file, format_name=file_extension.upper().lstrip('.'))
            input_file = temp_file

        # Process based on mode
        if TRANSCRIPTION_MODE == "local":
            result = process_audio_local(input_file, diarize=diarize)
        else:
            result = process_audio_api(input_file, diarize=diarize)

        # Save result
        input_path = Path(input_file)
        output_path = Path("/app/output") / f"{input_path.stem}_transcript.json"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        logger.info(f"Transcription saved to {output_path}")
        logger.info(f"\nTranscription text:")
        logger.info(result["text"][:200] + "..." if len(result["text"]) > 200 else result["text"])

        return result
    finally:
        if temp_file and os.path.exists(temp_file):
            try:
                os.remove(temp_file)
                logger.info(f"Cleaned up temporary file: {temp_file}")
            except Exception:
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process audio files using Whisper")
    parser.add_argument("input_file", help="Path to the audio file to transcribe")
    parser.add_argument("--mode", choices=["local", "api"],
                        help="Transcription mode (overrides TRANSCRIPTION_MODE env var)")
    parser.add_argument("--diarize", action="store_true",
                        help="Enable speaker diarization")
    parser.add_argument("--model", type=str,
                        help="Whisper model size (overrides WHISPER_MODEL env var)")

    args = parser.parse_args()

    if args.mode:
        TRANSCRIPTION_MODE = args.mode
        print(f"Using transcription mode: {TRANSCRIPTION_MODE}")

    if args.model:
        WHISPER_MODEL = args.model
        print(f"Using model: {WHISPER_MODEL}")

    input_file = args.input_file
    if not os.path.exists(input_file):
        print(f"Error: File {input_file} not found")
        sys.exit(1)

    try:
        process_audio(input_file, diarize=args.diarize)
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)
