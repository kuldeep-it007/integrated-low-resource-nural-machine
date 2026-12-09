# Serves the trained system as a REST API (FastAPI) - see README "Deploying the application".
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt pyproject.toml ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .
# mount fine-tuned checkpoints at /models and point the API at them
ENV MODEL_EN_INDIC=ai4bharat/indictrans2-en-indic-dist-200M \
    MODEL_INDIC_EN=ai4bharat/indictrans2-indic-en-dist-200M
EXPOSE 8000
CMD ["uvicorn", "indicmt.app.api:app", "--host", "0.0.0.0", "--port", "8000"]
