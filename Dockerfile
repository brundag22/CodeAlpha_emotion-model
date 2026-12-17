# Build the React dashboard first, then serve it from the FastAPI container.
FROM node:22-alpine AS frontend-build
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

COPY ml/requirements.txt /tmp/ml-requirements.txt
COPY backend/requirements.txt /tmp/backend-requirements.txt
RUN pip install --no-cache-dir -r /tmp/ml-requirements.txt -r /tmp/backend-requirements.txt

COPY backend/ ./backend/
COPY ml/ ./ml/
COPY data/ ./data/
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

# Render and other container hosts provide PORT; 8000 is the local fallback.
EXPOSE 8000
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
