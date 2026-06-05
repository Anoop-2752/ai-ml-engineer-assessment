FROM python:3.12-slim

WORKDIR /app

# same caching trick — copy requirements before code
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8001

CMD ["uvicorn", "rag_pipeline:app", "--host", "0.0.0.0", "--port", "8001"]