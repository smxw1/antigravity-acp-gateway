FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ACP_HOST=0.0.0.0 \
    ACP_PORT=8765 \
    ACP_DATA_DIR=/data \
    ACP_ISOLATED_HOME=true \
    ACP_FORCE_FILE_TOKEN_STORAGE=true \
    AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1 \
    AGY_CLI_DISABLE_AUTO_UPDATE=1 \
    AGY_BIN=/usr/local/bin/agy \
    NO_PROXY=127.0.0.1,localhost,::1 \
    no_proxy=127.0.0.1,localhost,::1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl tini \
    && rm -rf /var/lib/apt/lists/*

ARG AGY_VERSION=1.5.26
ARG AGY_STRICT_VERSION=false
ARG AGY_EXPECTED_SHA512=
COPY scripts/install_agy.py /tmp/install_agy.py
RUN python3 /tmp/install_agy.py && : "${AGY_VERSION}" "${AGY_STRICT_VERSION}" "${AGY_EXPECTED_SHA512}" && rm -f /tmp/install_agy.py && /usr/local/bin/agy --version

WORKDIR /app
COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY agw_acp ./agw_acp
COPY scripts ./scripts
RUN chmod 0755 /app/scripts/login_account.sh \
    && groupadd --system --gid 10001 appuser \
    && useradd --system --uid 10001 --gid appuser --home-dir /data/home --no-create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /data/home /data/gemini_clean /data/workspace /data/logs /data/accounts \
    && chmod 0700 /data/home /data/gemini_clean /data/accounts \
    && chown -R 10001:10001 /data

USER appuser
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python3 -c "import os, urllib.request; p = os.environ.get('ACP_PORT', '8765'); opener = urllib.request.build_opener(urllib.request.ProxyHandler({})); resp = opener.open(f'http://127.0.0.1:{p}/healthz', timeout=3); assert resp.status == 200"

ENTRYPOINT ["/usr/bin/tini", "-s", "--"]
CMD ["python", "-m", "agw_acp"]
