FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y ca-certificates curl libgomp1 unzip \
    && rm -rf /var/lib/apt/lists/*

RUN curl --fail --location --silent --show-error https://deno.land/install.sh \
    | DENO_INSTALL=/usr/local sh \
    && deno --version

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 nabemono \
    && mkdir -p /app/data \
    && chown nabemono:nabemono /app/data

COPY --chown=nabemono:nabemono . .
RUN chmod 755 /app/docker-entrypoint.sh

USER nabemono

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["python", "-m", "src.main"]
