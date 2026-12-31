# 1. Start from an official image that already contains Python 3.12
FROM python:3.12-slim

# 2. Work inside the /app folder of the container
WORKDIR /app

# 3. Install the light, CPU-only version of PyTorch (much smaller)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 4. Install the other libraries
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Download the embedding model now, so the container starts faster
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# 6. Copy the code (the brain + the API)
COPY agent.py api.py ./

# 7. The API listens on port 8000
EXPOSE 8000

# 8. Command run when the container starts
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]