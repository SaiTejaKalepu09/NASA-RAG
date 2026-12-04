FROM python:3.12-slim

WORKDIR /app

# Create non-root user required by Hugging Face Spaces (UID 1000)
RUN useradd -m -u 1000 user

# Install Python dependencies first for better Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, processed corpus, and pre-built Qdrant index
COPY --chown=user:user src ./src
COPY --chown=user:user frontend ./frontend
COPY --chown=user:user data/processed ./data/processed
COPY --chown=user:user data/evaluation ./data/evaluation
COPY --chown=user:user storage/qdrant ./storage/qdrant
COPY --chown=user:user start.sh .

# Convert CRLF line endings (if edited on Windows) and make start.sh executable
RUN sed -i 's/\r$//' /app/start.sh && chmod +x /app/start.sh

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    GEMINI_MODEL=gemini-3.5-flash-lite

EXPOSE 7860

CMD ["./start.sh"]