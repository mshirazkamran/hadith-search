# --- Build Stage ---
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# --- Final Runtime Stage ---
FROM python:3.12-slim

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY . .

EXPOSE 8010

# Use 'fastapi run' for production-ready serving
# This automatically handles worker management and production defaults
CMD ["fastapi", "run", "src/main.py", "--port", "8010", "--host", "0.0.0.0", "--proxy-headers", "--forwarded-allow-ips", "*"]