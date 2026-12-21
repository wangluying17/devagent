
ARG NODE_BASE_IMAGE=node:22-bookworm-slim
ARG PYTHON_BASE_IMAGE=python:3.11-slim

FROM ${NODE_BASE_IMAGE} AS web-build

WORKDIR /build/web

ARG NPM_VERSION=11.21.2

COPY web/package.json web/package-lock.json ./

RUN npm install --global "npm@${NPM_VERSION}" \
    && npm ci --include=optional

COPY web/ ./

RUN npm run build


FROM ${PYTHON_BASE_IMAGE} AS service

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    DEVAGENT_WORKSPACE_ROOT=/app/demo \
    DEVAGENT_WEB_DIST=/app/web/dist

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY skills/ ./skills/

RUN python -m pip install --no-cache-dir ".[service]"

COPY --from=web-build /build/web/dist ./web/dist

COPY docker/service/demo/ ./demo/

USER 10001:10001

EXPOSE 8000

CMD ["python", "-m", "uvicorn", \
     "devagent.service.deployment:create_demo_web_app", \
     "--factory", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--no-proxy-headers", \
     "--no-access-log", \
     "--limit-concurrency", "64"]
