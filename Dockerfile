FROM python:3.12-slim-trixie
# Stockfish из репозитория Debian (версия зависит от образа). Для Stockfish 18:
# положите официальный бинарник в папку engine/ под именем stockfish (см. инструкцию).
RUN apt-get update && apt-get install -y --no-install-recommends stockfish \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN chmod +x engine/stockfish 2>/dev/null || true
ENV PORT=10000
CMD gunicorn -w 1 --threads 4 --timeout 120 -b 0.0.0.0:${PORT} app:app
