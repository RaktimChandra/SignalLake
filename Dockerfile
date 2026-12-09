# Two stages: wheels are built where a compiler is allowed, and the runtime
# image gets none. A build toolchain left in a running container is both
# ~400MB of image nobody needs and a set of tools an attacker would
# otherwise have to bring themselves.
FROM python:3.13-slim AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Dependency metadata first, so the dependency layer is cached and a source
# edit does not reinstall deltalake and pyarrow every time.
COPY pyproject.toml README.md ./
COPY signallake/__init__.py signallake/__init__.py
RUN pip install --upgrade pip && pip install ".[serve]"

COPY signallake signallake
RUN pip install --no-deps .


FROM python:3.13-slim AS runtime

# Non-root. The process writes only to the lake directory, which is a
# volume, so it has no business owning its own code.
RUN useradd --create-home --uid 10001 signallake
COPY --from=build /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SIGNALLAKE_STORE=/data/lake

RUN mkdir -p /data/lake && chown -R signallake:signallake /data
VOLUME ["/data"]
USER signallake
WORKDIR /home/signallake

EXPOSE 8000

# No SIGNALLAKE_WRITE_TOKEN default. The service mints a random one when
# none is set, so an unconfigured container comes up with its write
# endpoints closed rather than open — a baked-in default token would be the
# same as no authentication, published in a public Dockerfile.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "signallake.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
