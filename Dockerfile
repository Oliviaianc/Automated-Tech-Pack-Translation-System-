FROM python:3.10-slim

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libjpeg62-turbo \
    libpng16-16 \
    libtiff5 \
    libwebp6 \
    libopenjp2-7 \
    wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# PaddleOCR will download its models on first run
# Pre-download to speed up first request
RUN python -c "from paddleocr import PaddleOCR; \
    PaddleOCR(use_angle_cls=True, lang='en', show_log=False)" || true

# Copy application code
COPY . .

# Create directories
RUN mkdir -p /app/input /app/output

# Default command: show usage
CMD ["python", "-m", "src.main", "--help"]
