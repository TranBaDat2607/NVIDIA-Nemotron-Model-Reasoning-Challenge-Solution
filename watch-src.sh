#!/usr/bin/env bash
# watch-src.sh — auto-push src/ as a new Kaggle dataset version on file change
# Usage: bash watch-src.sh
# Optional: bash watch-src.sh "my custom message"

WATCH_DIR="src"
POLL_INTERVAL=5  # seconds between checks

get_snapshot() {
    find "$WATCH_DIR" -type f -exec stat --format="%n %Y %s" {} \; 2>/dev/null | sort
}

push_dataset() {
    local msg="$1"
    echo "[$(date '+%H:%M:%S')] Change detected — pushing dataset..."
    mkdir -p "$TEMP/.kaggle/uploads/src"
    kaggle datasets version -p "$WATCH_DIR" -m "$msg"
    if [ $? -eq 0 ]; then
        echo "[$(date '+%H:%M:%S')] Done. Dataset version pushed."
    else
        echo "[$(date '+%H:%M:%S')] ERROR: push failed."
    fi
}

echo "Watching $WATCH_DIR/ for changes (polling every ${POLL_INTERVAL}s)..."
echo "Press Ctrl+C to stop."
echo ""

LAST_SNAPSHOT=$(get_snapshot)

while true; do
    sleep "$POLL_INTERVAL"
    CURRENT_SNAPSHOT=$(get_snapshot)

    if [ "$CURRENT_SNAPSHOT" != "$LAST_SNAPSHOT" ]; then
        # Find which files changed
        CHANGED=$(diff <(echo "$LAST_SNAPSHOT") <(echo "$CURRENT_SNAPSHOT") \
            | grep "^[><]" | awk '{print $2}' | sort -u | tr '\n' ' ')
        MSG="${1:-auto: updated $CHANGED}"
        push_dataset "$MSG"
        LAST_SNAPSHOT="$CURRENT_SNAPSHOT"
    fi
done
