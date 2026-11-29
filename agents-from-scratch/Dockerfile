FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src AGENT_DATA_DIR=/app/data/runtime
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY data ./data
RUN useradd --create-home app && mkdir -p /app/data/runtime && chown -R app /app
USER app
EXPOSE 8000
CMD ["uvicorn", "agentkit.api:app", "--host", "0.0.0.0", "--port", "8000"]
