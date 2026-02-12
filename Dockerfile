# Dockerfile
FROM nvidia/cuda:12.1.0-base-ubuntu22.04

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch with CUDA 12.1 support
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install whisperX (replaces openai-whisper with faster-whisper + alignment + diarization)
RUN pip3 install git+https://github.com/m-bain/whisperX.git

# Install remaining dependencies
RUN pip3 install fastapi "uvicorn[standard]" python-multipart requests

# Create upload and temp directories with appropriate permissions
RUN mkdir -p /app/uploads /app/temp && chmod 777 /app/uploads /app/temp

# Copy the application code
COPY main.py audio_chunker.py process_audio.py process_whisper.py ./

# Set environment variables for better performance
ENV PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
ENV TOKENIZERS_PARALLELISM=true
ENV WHISPER_MODEL=large-v3
ENV WHISPER_COMPUTE_TYPE=float16
ENV WHISPER_BATCH_SIZE=16

# Run as non-root user for better security
RUN useradd -m -u 1000 whisper
RUN chown -R whisper:whisper /app
USER whisper

# Default command to run service
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "9673", "--reload"]
