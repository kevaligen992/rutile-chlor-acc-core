FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY config ./config
COPY src ./src
COPY tests ./tests
COPY README.md ./README.md

RUN mkdir -p /data

EXPOSE 8080

CMD ["python3", "-m", "rutile_chlor_acc", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/data/rutile_chlor.sqlite3"]
