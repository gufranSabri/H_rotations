#!/bin/bash
# Local Ollama server for `detector.py label --mode ollama`.
#
#   bash scripts/ollama.sh install               # once (needs internet)
#   bash scripts/ollama.sh pull qwen3.8:27b      # once (needs internet)
#   bash scripts/ollama.sh serve                 # before labeling
#   bash scripts/ollama.sh stop                  # after labeling, frees the GPU / unified memory
#
# macOS: uses the system `ollama` (Homebrew or the Ollama app) and its default
# model store (~/.ollama). If the app is already serving, serve/stop leave it alone.
# Linux cluster: binary and models live under $OLLAMA_DIR (scratch, not home quota).
#
# Port clash with another server: export OLLAMA_HOST=127.0.0.1:<port> for both this script and detector.py.

set -euo pipefail

export OLLAMA_HOST=${OLLAMA_HOST:-127.0.0.1:11434}
if [[ "$(uname)" == "Darwin" ]]; then
    OLLAMA_DIR=${OLLAMA_DIR:-$HOME/.ollama}
    BIN=$(command -v ollama || true)
else
    OLLAMA_DIR=${OLLAMA_DIR:-$HOME/scratch/ollama}
    export OLLAMA_MODELS=$OLLAMA_DIR/models
    BIN=$OLLAMA_DIR/bin/ollama
fi
PID_FILE=$OLLAMA_DIR/serve.pid

is_up() { curl -sf "http://$OLLAMA_HOST/api/tags" >/dev/null; }

need_bin() {
    [[ -n "$BIN" && -x "$BIN" ]] || { echo "[ollama] not installed; run: bash $0 install"; exit 1; }
}

serve() {
    if is_up; then echo "[ollama] already serving on $OLLAMA_HOST"; return; fi
    need_bin
    mkdir -p "$OLLAMA_DIR"
    nohup "$BIN" serve >"$OLLAMA_DIR/serve.log" 2>&1 &
    echo $! >"$PID_FILE"
    for _ in $(seq 60); do is_up && { echo "[ollama] serving on $OLLAMA_HOST (log $OLLAMA_DIR/serve.log)"; return; }; sleep 1; done
    echo "[ollama] server did not come up; see $OLLAMA_DIR/serve.log"; exit 1
}

stop() {
    # Only a server this script started; a server run by the macOS app is not ours to kill.
    if [[ -f "$PID_FILE" ]]; then
        kill "$(cat "$PID_FILE")" 2>/dev/null || true
        rm -f "$PID_FILE"
        echo "[ollama] stopped"
    elif is_up && [[ -n "$BIN" ]]; then
        # Unload loaded models instead, which is what frees the memory.
        for m in $("$BIN" ps | awk 'NR>1 {print $1}'); do "$BIN" stop "$m"; done
        echo "[ollama] server not started by this script; unloaded its models"
    fi
}

case "${1:-}" in
    install)
        if [[ "$(uname)" == "Darwin" ]]; then
            [[ -n "$BIN" ]] && { "$BIN" --version; exit 0; }
            brew install ollama
        else
            mkdir -p "$OLLAMA_DIR" "$OLLAMA_MODELS"
            curl -fL https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tar.zst \
                | tar --zstd -x -C "$OLLAMA_DIR"
            "$BIN" --version
        fi
        ;;
    pull)
        need_bin
        started=0
        is_up || { serve; started=1; }
        "$BIN" pull "${2:?usage: $0 pull <model>}"
        # (an if, not `[[ ]] && stop`: that would make the script exit 1 when the server was already up)
        if [[ $started == 1 ]]; then stop; fi
        ;;
    serve) serve ;;
    stop) stop ;;
    *) echo "usage: $0 install | pull <model> | serve | stop"; exit 1 ;;
esac
