FROM node:22-slim AS web
WORKDIR /web
COPY frontend/ .
RUN npm install && npx vite build

FROM python:3.12-slim
WORKDIR /app
COPY backend/ .
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=web /web/dist ./static
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}
