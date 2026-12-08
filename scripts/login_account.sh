#!/usr/bin/env bash
# Headless / SSH interactive Google login for an isolated agw-acp-gateway account directory.
set -euo pipefail

# Never leak gateway secrets into the child agy login process.
unset ACP_API_KEY ACP_PANEL_PASSWORD

is_truthy() {
    case "${1,,}" in
        1|true|yes|on) return 0 ;;
        *) return 1 ;;
    esac
}

DATA_DIR_RAW="${ACP_DATA_DIR:-/data}"
if [[ -z "${DATA_DIR_RAW}" ]]; then
    DATA_DIR_RAW="/data"
fi
mkdir -p "${DATA_DIR_RAW}"
DATA_DIR="$(cd "${DATA_DIR_RAW}" && pwd)"

GEMINI_DIR_RAW="${ACP_GEMINI_DIR:-${DATA_DIR}/gemini_clean}"
mkdir -p "${GEMINI_DIR_RAW}"
GEMINI_DIR="$(cd "${GEMINI_DIR_RAW}" && pwd)"
chmod 700 "${GEMINI_DIR}" 2>/dev/null || true

AGY_CMD="${AGY_BIN:-agy}"

if is_truthy "${ACP_ISOLATED_HOME:-true}"; then
    HOME_DIR_RAW="${ACP_HOME_DIR:-${DATA_DIR}/home}"
    mkdir -p "${HOME_DIR_RAW}/.config" "${HOME_DIR_RAW}/.local/share" "${HOME_DIR_RAW}/.local/state" "${HOME_DIR_RAW}/.cache"
    HOME_DIR="$(cd "${HOME_DIR_RAW}" && pwd)"
    chmod 700 "${HOME_DIR}" 2>/dev/null || true
    export HOME="${HOME_DIR}"
    export XDG_CONFIG_HOME="${HOME_DIR}/.config"
    export XDG_DATA_HOME="${HOME_DIR}/.local/share"
    export XDG_STATE_HOME="${HOME_DIR}/.local/state"
    export XDG_CACHE_HOME="${HOME_DIR}/.cache"
fi

if is_truthy "${ACP_FORCE_FILE_TOKEN_STORAGE:-true}"; then
    export AGY_CLI_FORCE_FILE_TOKEN_STORAGE="1"
fi
export AGY_CLI_DISABLE_AUTO_UPDATE="1"

if is_truthy "${ACP_DISABLE_DBUS:-false}"; then
    unset DBUS_SESSION_BUS_ADDRESS || true
fi

append_no_proxy() {
    local current="$1"
    local host
    for host in 127.0.0.1 localhost ::1; do
        case ",${current}," in
            *",${host},"*) ;;
            *) current="${current:+${current},}${host}" ;;
        esac
    done
    printf '%s' "${current}"
}

NO_PROXY_VAL="$(append_no_proxy "${NO_PROXY:-${no_proxy:-}}")"
export NO_PROXY="${NO_PROXY_VAL}"
export no_proxy="${NO_PROXY_VAL}"

if [[ -n "${ACP_PROXY_URL:-}" ]]; then
    export HTTP_PROXY="${ACP_PROXY_URL}"
    export HTTPS_PROXY="${ACP_PROXY_URL}"
    export http_proxy="${ACP_PROXY_URL}"
    export https_proxy="${ACP_PROXY_URL}"
    unset ALL_PROXY all_proxy || true
fi

CMD=("${AGY_CMD}" acp --login --gemini-dir "${GEMINI_DIR}")
if [[ -n "${ACP_APP_DATA_DIR:-}" ]]; then
    mkdir -p "${ACP_APP_DATA_DIR}"
    APP_DATA_DIR_ABS="$(cd "${ACP_APP_DATA_DIR}" && pwd)"
    CMD+=(--app-data-dir "${APP_DATA_DIR_ABS}")
fi
if is_truthy "${ACP_DISABLE_TELEMETRY:-true}"; then
    CMD+=(--disable-telemetry)
fi

echo "[agw-acp] Starting headless OAuth login into HOME=${HOME:-} GEMINI_DIR=${GEMINI_DIR}"
exec "${CMD[@]}"
