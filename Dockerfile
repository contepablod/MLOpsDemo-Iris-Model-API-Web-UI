FROM python:3.12-slim
WORKDIR /app

# System deps (optional: for scientific libs)
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

# Install deps first (better layer caching)
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY ml_project ./ml_project
COPY models ./models

EXPOSE 8000
CMD ["uvicorn", "ml_project.src.app:app", "--host", "0.0.0.0", "--port", "8000"]
