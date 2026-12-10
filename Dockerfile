# LensCam server: FastAPI + the CrewAI Lens crew, serving the web app.
# The TensorFlow models run in the visitor's browser, so this image needs no TensorFlow.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/lenscam

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app:app app ./app
COPY --chown=app:app web ./web

USER app
EXPOSE 7860
# Hugging Face Spaces expects port 7860; other hosts can set PORT.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
