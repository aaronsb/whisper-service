#!/bin/bash

# install.sh - Install Whisper Service as a native systemd user service
# Supports NVIDIA (CUDA) and AMD (ROCm) GPUs

set -e

BOLD='\033[1m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[0;33m'
RED='\033[0;31m'
NC='\033[0m'

INSTALL_DIR="/opt/whisper-service"
SERVICE_NAME="whisper-service"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo -e "${BOLD}Whisper Service - Native Installation${NC}\n"

# --- Prerequisite checks ---

check_prereqs() {
    local missing=()

    if ! command -v python3 &>/dev/null; then
        missing+=("python3")
    else
        PY_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
        PY_MAJOR=$(echo "$PY_VERSION" | cut -d. -f1)
        PY_MINOR=$(echo "$PY_VERSION" | cut -d. -f2)
        if [[ $PY_MAJOR -lt 3 ]] || [[ $PY_MAJOR -eq 3 && $PY_MINOR -lt 10 ]]; then
            echo -e "${RED}Python 3.10+ required, found $PY_VERSION${NC}"
            exit 1
        fi
        echo -e "${GREEN}✓ Python $PY_VERSION${NC}"
    fi

    if ! command -v ffmpeg &>/dev/null; then
        missing+=("ffmpeg")
    else
        echo -e "${GREEN}✓ ffmpeg$(ffmpeg -version 2>&1 | head -1 | grep -oP 'version \S+')${NC}"
    fi

    if ! command -v uv &>/dev/null; then
        missing+=("uv")
    else
        echo -e "${GREEN}✓ uv $(uv --version 2>&1 | head -1)${NC}"
    fi

    if [[ ${#missing[@]} -gt 0 ]]; then
        echo -e "${RED}Missing prerequisites: ${missing[*]}${NC}"
        echo -e "Install them first:"
        echo -e "  Arch: pacman -S ${missing[*]}"
        echo -e "  Ubuntu: apt install ${missing[*]}"
        echo -e "  uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
        exit 1
    fi
}

# --- GPU detection ---

detect_gpu() {
    GPU_VENDOR="none"
    TORCH_INDEX=""

    # Check for AMD GPU (ROCm)
    if command -v rocminfo &>/dev/null && rocminfo &>/dev/null; then
        GPU_VENDOR="amd"
        # Detect ROCm version
        ROCM_VERSION=$(rocminfo 2>/dev/null | grep -oP 'HSA Runtime Version:\s+\K[\d.]+' | head -1)
        if [[ -z "$ROCM_VERSION" ]]; then
            ROCM_VERSION=$(cat /opt/rocm/.info/version 2>/dev/null || echo "unknown")
        fi
        echo -e "${GREEN}✓ AMD GPU detected (ROCm $ROCM_VERSION)${NC}"
        # Use ROCm 6.2 index (adjust if your ROCm version differs)
        TORCH_INDEX="https://download.pytorch.org/whl/rocm6.2"
    # Check for NVIDIA GPU (CUDA)
    elif command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
        GPU_VENDOR="nvidia"
        GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
        echo -e "${GREEN}✓ NVIDIA GPU detected: $GPU_NAME${NC}"
        TORCH_INDEX="https://download.pytorch.org/whl/cu121"
    else
        echo -e "${YELLOW}⚠ No GPU detected. Will use CPU (slower).${NC}"
        TORCH_INDEX=""
    fi
}

# --- Mode selection ---

select_mode() {
    echo -e "\n${BOLD}Select transcription mode:${NC}"
    echo "1) Local (WhisperX) — runs model on this machine"
    echo "2) API (OpenAI) — uses OpenAI's cloud API"
    echo "3) Both — install dependencies for both modes"
    echo -ne "Choice [1]: "
    read -r mode_choice
    mode_choice=${mode_choice:-1}

    case $mode_choice in
        1) INSTALL_MODE="local" ;;
        2) INSTALL_MODE="api" ;;
        3) INSTALL_MODE="all" ;;
        *) INSTALL_MODE="local" ;;
    esac

    echo -e "Mode: ${BOLD}${INSTALL_MODE}${NC}"
}

# --- Installation ---

install_app() {
    echo -e "\n${BOLD}Installing to ${INSTALL_DIR}...${NC}"

    # Create install directory
    if [[ ! -d "$INSTALL_DIR" ]]; then
        echo -e "${YELLOW}Creating ${INSTALL_DIR} (may need sudo)...${NC}"
        sudo mkdir -p "$INSTALL_DIR"
        sudo chown "$USER:$(id -gn)" "$INSTALL_DIR"
    fi

    # Copy application files
    echo "Copying application files..."
    cp "$SCRIPT_DIR"/main.py "$INSTALL_DIR/"
    cp "$SCRIPT_DIR"/process_audio.py "$INSTALL_DIR/"
    cp "$SCRIPT_DIR"/audio_chunker.py "$INSTALL_DIR/"
    cp "$SCRIPT_DIR"/process_whisper.py "$INSTALL_DIR/"
    cp "$SCRIPT_DIR"/pyproject.toml "$INSTALL_DIR/"

    # Create directories
    mkdir -p "$INSTALL_DIR/temp" "$INSTALL_DIR/uploads"

    # Create or preserve .env
    if [[ ! -f "$INSTALL_DIR/.env" ]]; then
        cp "$SCRIPT_DIR/env.example" "$INSTALL_DIR/.env"
        echo -e "${GREEN}Created .env from template${NC}"
    else
        echo -e "${YELLOW}.env already exists, preserving${NC}"
    fi
}

install_venv() {
    echo -e "\n${BOLD}Setting up Python environment...${NC}"

    cd "$INSTALL_DIR"

    # Create venv
    if [[ ! -d ".venv" ]]; then
        uv venv --python python3
        echo -e "${GREEN}Created virtual environment${NC}"
    else
        echo -e "${YELLOW}Virtual environment already exists${NC}"
    fi

    # Install PyTorch first (needs special index for GPU)
    if [[ "$INSTALL_MODE" == "local" || "$INSTALL_MODE" == "all" ]]; then
        echo -e "\n${BLUE}Installing PyTorch...${NC}"
        if [[ -n "$TORCH_INDEX" ]]; then
            echo -e "Using index: $TORCH_INDEX"
            uv pip install torch torchaudio --index-url "$TORCH_INDEX"
        else
            # CPU-only fallback
            uv pip install torch torchaudio --index-url "https://download.pytorch.org/whl/cpu"
        fi
    fi

    # Install the project with selected extras
    echo -e "\n${BLUE}Installing whisper-service[${INSTALL_MODE}]...${NC}"
    uv pip install -e ".[$INSTALL_MODE]"

    echo -e "${GREEN}Dependencies installed${NC}"
}

configure_env() {
    echo -e "\n${BOLD}Configuration${NC}"

    # Set transcription mode
    if [[ "$INSTALL_MODE" == "local" || "$INSTALL_MODE" == "all" ]]; then
        sed -i "s/^TRANSCRIPTION_MODE=.*/TRANSCRIPTION_MODE=local/" "$INSTALL_DIR/.env"
    else
        sed -i "s/^TRANSCRIPTION_MODE=.*/TRANSCRIPTION_MODE=api/" "$INSTALL_DIR/.env"
    fi

    # GPU compute type
    if [[ "$GPU_VENDOR" == "none" ]]; then
        sed -i "s/^WHISPER_COMPUTE_TYPE=.*/WHISPER_COMPUTE_TYPE=int8/" "$INSTALL_DIR/.env"
    fi

    # API key
    if [[ "$INSTALL_MODE" == "api" || "$INSTALL_MODE" == "all" ]]; then
        if [[ -z "$OPENAI_API_KEY" ]]; then
            echo -ne "OpenAI API key (or Enter to skip): "
            read -r api_key
            if [[ -n "$api_key" ]]; then
                # Uncomment and set the key
                sed -i "s|^# OPENAI_API_KEY=.*|OPENAI_API_KEY=$api_key|" "$INSTALL_DIR/.env"
            fi
        else
            sed -i "s|^# OPENAI_API_KEY=.*|OPENAI_API_KEY=$OPENAI_API_KEY|" "$INSTALL_DIR/.env"
            echo -e "${GREEN}✓ Using OPENAI_API_KEY from environment${NC}"
        fi
    fi

    # HuggingFace token for diarization
    if [[ "$INSTALL_MODE" == "local" || "$INSTALL_MODE" == "all" ]]; then
        echo -e "\n${BOLD}Speaker Diarization (optional):${NC}"
        echo -e "Requires HuggingFace token with pyannote model access."
        echo -e "  1. Create token: https://huggingface.co/settings/tokens"
        echo -e "  2. Accept: pyannote/segmentation-3.0 and speaker-diarization-3.1"
        if [[ -n "$HF_TOKEN" ]]; then
            sed -i "s/^HF_TOKEN=.*/HF_TOKEN=$HF_TOKEN/" "$INSTALL_DIR/.env"
            echo -e "${GREEN}✓ Using HF_TOKEN from environment${NC}"
        else
            echo -ne "HuggingFace token (or Enter to skip): "
            read -r hf_token
            if [[ -n "$hf_token" ]]; then
                sed -i "s/^HF_TOKEN=.*/HF_TOKEN=$hf_token/" "$INSTALL_DIR/.env"
            fi
        fi
    fi
}

install_service() {
    echo -e "\n${BOLD}Installing systemd user service...${NC}"

    # Create systemd user directory
    mkdir -p "$HOME/.config/systemd/user"

    # Copy service file
    cp "$SCRIPT_DIR/whisper-service.service" "$HOME/.config/systemd/user/"

    # Enable lingering (service survives logout)
    if ! loginctl show-user "$USER" 2>/dev/null | grep -q "Linger=yes"; then
        echo -e "${YELLOW}Enabling linger for $USER (service persists after logout)...${NC}"
        loginctl enable-linger "$USER"
    fi

    # Reload and enable
    systemctl --user daemon-reload
    systemctl --user enable "$SERVICE_NAME"

    echo -e "${GREEN}✓ Service installed and enabled${NC}"
}

start_service() {
    echo -e "\n${BOLD}Starting service...${NC}"
    systemctl --user restart "$SERVICE_NAME"

    # Wait a moment for startup
    sleep 2

    if systemctl --user is-active --quiet "$SERVICE_NAME"; then
        echo -e "${GREEN}✓ Service is running${NC}"
    else
        echo -e "${RED}Service failed to start. Check logs:${NC}"
        echo -e "  journalctl --user -u $SERVICE_NAME -n 20"
        return 1
    fi
}

# --- Main ---

echo -e "${BLUE}This installs the Whisper Transcription Service as a native${NC}"
echo -e "${BLUE}systemd user service at ${INSTALL_DIR}.${NC}\n"

check_prereqs
detect_gpu
select_mode
install_app
install_venv
configure_env
install_service
start_service

echo -e "\n${GREEN}${BOLD}Installation complete!${NC}"
echo -e "\n${BOLD}Service Information:${NC}"
echo -e "• URL: http://127.0.0.1:9673"
echo -e "• Config: ${INSTALL_DIR}/.env"
echo -e "• Logs: journalctl --user -u ${SERVICE_NAME} -f"
if [[ "$GPU_VENDOR" == "amd" ]]; then
    echo -e "• GPU: AMD (ROCm)"
elif [[ "$GPU_VENDOR" == "nvidia" ]]; then
    echo -e "• GPU: NVIDIA (CUDA)"
else
    echo -e "• GPU: None (CPU mode)"
fi

echo -e "\n${BOLD}Usage:${NC}"
echo -e "• Transcribe:   curl -X POST -F 'file=@audio.mp3' http://127.0.0.1:9673/transcribe/"
echo -e "• Diarize:      curl -X POST -F 'file=@audio.mp3' 'http://127.0.0.1:9673/transcribe/?diarize=true'"
echo -e "• Status:       curl http://127.0.0.1:9673/health"

echo -e "\n${BOLD}Management:${NC}"
echo -e "• Stop:         systemctl --user stop $SERVICE_NAME"
echo -e "• Start:        systemctl --user start $SERVICE_NAME"
echo -e "• Restart:      systemctl --user restart $SERVICE_NAME"
echo -e "• Logs:         journalctl --user -u $SERVICE_NAME -f"
echo -e "• Uninstall:    systemctl --user disable --now $SERVICE_NAME"
