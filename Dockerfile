# ---------------------------------------------------------------------------
# ThermoVS Docker Image
# ---------------------------------------------------------------------------
# Build:
#   docker build -t thermovs:latest .
#
# Run (CPU only):
#   docker run -p 8000:8000 thermovs:latest
#
# Run (GPU):
#   docker run --gpus all -p 8000:8000 thermovs:latest
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Stage 1: build the React frontend
# ---------------------------------------------------------------------------
FROM node:20-slim AS frontend
WORKDIR /ui
COPY webui/frontend/package.json webui/frontend/package-lock.json* ./
RUN npm install --include=dev --no-audit --no-fund
COPY webui/frontend/ ./
RUN npm run build

# ---------------------------------------------------------------------------
# Stage 2: Python runtime
# ---------------------------------------------------------------------------
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 \
    libxext6 \
    libsm6 \
    libgl1-mesa-glx \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# RDKit via conda (pre-built, faster than pip)
RUN conda install -c conda-forge rdkit=2024.03.4 -y \
    && conda clean -a -y

WORKDIR /app

# Install Python dependencies in a cache-friendly layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source and install the package (editable install for development)
COPY . .
COPY --from=frontend /ui/dist ./webui/frontend/dist
RUN pip install -e . --no-deps

# Create mount points for persistent data
RUN mkdir -p /app/data /app/checkpoints /app/results /app/logs

EXPOSE 8000

# Default environment
ENV THERMOVS_DEVICE=cpu \
    THERMOVS_CONFIG=/app/configs/default.yaml

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

# Start the API server
CMD ["uvicorn", "webui.backend.app:create_app", "--host", "0.0.0.0", "--port", "8000", "--factory"]
