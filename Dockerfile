# Simplified single-stage build for reliability
FROM python:3.11-slim

LABEL maintainer="Ankit Aditya <ankit@example.com>"
LABEL description="vSME File Crawler - Universal file processing and semantic search"
LABEL version="0.2.0"

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy application code
COPY . /app/

# Install dependencies from requirements files
RUN pip install --no-cache-dir -r requirements/core.txt && \
    pip install --no-cache-dir -r requirements/pdf.txt

# Install package
RUN pip install --no-cache-dir -e .

# Create data directory
RUN mkdir -p /app/data/input /app/data/storage

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/app

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "from vsme_file_crawler import LocalCrawler; print('OK')" || exit 1

# Default entrypoint
ENTRYPOINT ["vsme-crawl"]
CMD ["--help"]

