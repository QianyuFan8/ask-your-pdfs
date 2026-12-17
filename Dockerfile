FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN pip install --no-cache-dir uv \
    && useradd -m -u 1000 app \
    && mkdir -p /app/data /opt/venv && chown -R app:app /app /opt/venv

USER app
WORKDIR /app

# Dependencies first, for layer caching
COPY --chown=app:app pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --group ui

COPY --chown=app:app app ./app
COPY --chown=app:app ui ./ui
COPY --chown=app:app .streamlit ./.streamlit

EXPOSE 8000 8501
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
