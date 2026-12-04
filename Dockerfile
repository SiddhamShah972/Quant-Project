# AlphaSwarm container: one image for every mode (realtime, autopilot, run, bench).
#   docker build -t alphaswarm .                 # runs the test suite during the build
#   docker run --rm alphaswarm bench
#   docker run -d -v $PWD/data:/data alphaswarm realtime --config /data/config.toml --inbox /data/inbox
# Hardened (as on Google Cloud): --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges
# Behind a TLS-inspecting corporate proxy, pass its CA as a build secret (not stored in the image):
#   docker build --secret id=ca,src=/path/to/corporate-ca.pem --build-arg HTTPS_PROXY=$HTTPS_PROXY -t alphaswarm .
# mirror.gcr.io is Google's Docker Hub mirror: no anonymous rate limits, fast from Cloud Build
FROM mirror.gcr.io/library/python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    NUMBA_CACHE_DIR=/opt/numba-cache
WORKDIR /app
COPY pyproject.toml README.md ./
COPY alphaswarm ./alphaswarm
COPY examples ./examples
RUN --mount=type=secret,id=ca,required=false \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; \
    pip install ".[fast,parquet]" \
 && mkdir -p "$NUMBA_CACHE_DIR" \
 && python -c "from alphaswarm.expr import kernels; print('kernels compiled in', round(kernels.warmup(), 1), 's')" \
 && useradd --create-home --uid 10001 alphaswarm \
 && mkdir -p /data && chown -R alphaswarm /data "$NUMBA_CACHE_DIR"

# test stage: the image only builds if the full test suite passes
FROM base AS test
RUN --mount=type=secret,id=ca,required=false \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; pip install pytest
COPY tests ./tests
RUN python -m pytest -q -p no:cacheprovider tests && touch /tests-passed

FROM base AS runtime
COPY --from=test /tests-passed /tests-passed
USER alphaswarm
WORKDIR /data
VOLUME ["/data"]
ENTRYPOINT ["alphaswarm"]
CMD ["--help"]
