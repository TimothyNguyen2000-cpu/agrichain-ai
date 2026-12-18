FROM python:3.12-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies (curl is needed for the Docker healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-Download NLTK Stops and Wordnet
RUN pip install --no-cache-dir -r requirements.txt && \
    python -m nltk.downloader stopwords wordnet

# Copy the rest of your application code
COPY . .

# Expose Streamlit's default port
EXPOSE 8501

# Check that Streamlit's internal health endpoint responds
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Run the main router entrypoint
ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
