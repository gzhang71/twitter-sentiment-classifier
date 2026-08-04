FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies resolve from pyproject alone, so this layer caches across code edits.
COPY pyproject.toml README.md ./
RUN mkdir -p src/tsc && touch src/tsc/__init__.py && pip install --no-cache-dir -e ".[dev]"

COPY src/ ./src/
COPY tests/ ./tests/

RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

ENTRYPOINT ["tsc"]
CMD ["stats"]
