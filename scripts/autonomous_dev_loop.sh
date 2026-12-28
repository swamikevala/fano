#!/usr/bin/env bash
# Fano v3 Unattended 8-Day Autonomous Feedback & Self-Improvement Loop
# Runs periodically via cron (with flock) to:
# 1. Verify daemon/UI/tunnel health & create an atomic WAL SQLite backup + reflection report
# 2. Check open user/collaborator feedback (`fano feedback list --status open`) and RCA/log anomalies
# 3. Build & test improvements inside an isolated git worktree (never dirtying live repo),
#    enforce pytest pass, deploy, verify HTTP 200 (auto-rollback on failure), and push to GitHub.

set -euo pipefail

export HOME="/home/swami"
export PATH="/home/swami/.local/bin:/usr/local/bin:/usr/bin:/bin"
REPO="/home/swami/fano/repo"
DB="$REPO/data/research.db"
PYTHON="$REPO/.venv/bin/python"
FANO="/home/swami/.local/bin/fano"
LOG_DIR="$REPO/logs"
LOCK_FILE="$REPO/data/autodev.lock"
mkdir -p "$LOG_DIR" "$REPO/data/backups"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[$(date -Is)] autodev already running; exiting." >> "$LOG_DIR/autodev.log"
  exit 0
fi

echo "[$(date -Is)] === Fano v3 Autonomous Dev & Feedback Check Starting ===" >> "$LOG_DIR/autodev.log"

# 1. Ensure runtime services are healthy & take atomic SQLite backup + reflection
cd "$REPO"
PYTHONPATH="$REPO" "$PYTHON" -m orchestrator.src.cli --root "$REPO" --db "$DB" watchdog check --auto-restart >> "$LOG_DIR/autodev.log" 2>&1 || true
PYTHONPATH="$REPO" "$PYTHON" -m orchestrator.src.cli --root "$REPO" --db "$DB" reflect --auto-deploy >> "$LOG_DIR/autodev.log" 2>&1 || true

if [[ "${1:-}" == "--dry-run" ]]; then
  echo "[$(date -Is)] Dry-run health & backup check succeeded." >> "$LOG_DIR/autodev.log"
  exit 0
fi

# 2. Inspect open feedback & operational log anomalies
OPEN_FB=$(PYTHONPATH="$REPO" "$PYTHON" -m orchestrator.src.cli --root "$REPO" --db "$DB" feedback list --status open 2>/dev/null || echo "[]")
LOG_SUMMARY=$(PYTHONPATH="$REPO" "$PYTHON" -m orchestrator.src.cli --root "$REPO" --db "$DB" logs summary 2>/dev/null || echo "{}")

NEEDS_DEV=$("$PYTHON" -c '
import json, sys
fb = json.loads(sys.argv[1])
lg = json.loads(sys.argv[2])
err_cnt = lg.get("http", {}).get("error_5xx_count", 0) + lg.get("telemetry", {}).get("error_count", 0)
print("yes" if (len(fb) > 0 or err_cnt > 0) else "no")
' "$OPEN_FB" "$LOG_SUMMARY" 2>/dev/null || echo "no")

if [[ "$NEEDS_DEV" != "yes" ]]; then
  echo "[$(date -Is)] No open feedback or log errors requiring code patch this cycle." >> "$LOG_DIR/autodev.log"
  exit 0
fi

# 3. Work strictly inside an isolated git worktree so live repo is never left dirty
PREV_SHA=$(git -C "$REPO" rev-parse HEAD)
WT_DIR="/tmp/fano_autodev_wt_$$"
BRANCH="autodev/cycle-$(date +%Y%m%d-%H%M%S)"
cleanup() {
  git -C "$REPO" worktree remove --force "$WT_DIR" >/dev/null 2>&1 || rm -rf "$WT_DIR"
  git -C "$REPO" branch -D "$BRANCH" >/dev/null 2>&1 || true
}
trap cleanup EXIT

git -C "$REPO" worktree add -b "$BRANCH" "$WT_DIR" "$PREV_SHA" >> "$LOG_DIR/autodev.log" 2>&1

PROMPT_FILE="$WT_DIR/.autodev_prompt.txt"
cat > "$PROMPT_FILE" <<EOF
You are maintaining Fano v3 inside isolated git worktree $WT_DIR (Python venv at $REPO/.venv/bin/pytest).
Open user/collaborator feedback items from /feedback:
$OPEN_FB

Recent operational telemetry summary:
$LOG_SUMMARY

Instructions:
1. Address the open feedback item(s) and/or any 5xx/error telemetry cleanly and minimally in $WT_DIR.
2. Never touch data/, logs/, credentials, or scheduling/auth security boundaries (collaborators must never modify scheduling or project allocations).
3. Remove .autodev_prompt.txt before committing.
4. Run $REPO/.venv/bin/pytest -o cache_dir=/tmp/fano_pytest_cache tests/unit/control tests/unit/orchestrator/test_telemetry_rca.py -q — ALL tests must pass.
5. Commit your changes on branch $BRANCH with a clear commit message, and write a 1-line resolution summary to /tmp/fano_autodev_note_$$.txt.
EOF

timeout 900 /home/swami/.local/bin/codex-b exec --dangerously-bypass-approvals-and-sandbox -C "$WT_DIR" "$(cat "$PROMPT_FILE")" >> "$LOG_DIR/autodev.log" 2>&1 || true
rm -f "$PROMPT_FILE"

NEW_SHA=$(git -C "$WT_DIR" rev-parse HEAD)
if [[ "$NEW_SHA" == "$PREV_SHA" ]]; then
  echo "[$(date -Is)] No new commit produced in worktree; exiting cleanly." >> "$LOG_DIR/autodev.log"
  exit 0
fi

# 4. Mandatory independent pytest verification Gate before touching main
if ! (cd "$WT_DIR" && "$REPO/.venv/bin/pytest" -o cache_dir=/tmp/fano_pytest_cache tests/unit/control tests/unit/orchestrator/test_telemetry_rca.py -q >> "$LOG_DIR/autodev.log" 2>&1); then
  echo "[$(date -Is)] Pytest gate failed on $NEW_SHA; discarding worktree." >> "$LOG_DIR/autodev.log"
  exit 1
fi

# 5. Fast-forward main, hot-reload UI, verify HTTP 200 or auto-rollback!
if [[ -n "$(git -C "$REPO" status --porcelain)" ]]; then
  echo "[$(date -Is)] Main repo has uncommitted files; skipping merge." >> "$LOG_DIR/autodev.log"
  exit 0
fi

git -C "$REPO" merge --ff-only "$NEW_SHA" >> "$LOG_DIR/autodev.log" 2>&1
"$PYTHON" -c "import os, signal, subprocess; out=subprocess.check_output(['ss','-tlnp'], text=True); [os.kill(int(m.split('pid=')[1].split(',')[0]), signal.SIGTERM) for ln in out.splitlines() if ':8080 ' in ln for m in [ln] if 'pid=' in m]" || true
sleep 1
PYTHONPATH="$REPO" "$PYTHON" -m orchestrator.src.cli --root "$REPO" --db "$DB" watchdog check --auto-restart >> "$LOG_DIR/autodev.log" 2>&1 || true
sleep 3

HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8080/login || echo "000")
if [[ "$HTTP_CODE" != "200" ]]; then
  echo "[$(date -Is)] Post-deploy health check FAILED (HTTP $HTTP_CODE)! Rolling back to $PREV_SHA!" >> "$LOG_DIR/autodev.log"
  git -C "$REPO" reset --hard "$PREV_SHA" >> "$LOG_DIR/autodev.log" 2>&1
  "$PYTHON" -c "import os, signal, subprocess; out=subprocess.check_output(['ss','-tlnp'], text=True); [os.kill(int(m.split('pid=')[1].split(',')[0]), signal.SIGTERM) for ln in out.splitlines() if ':8080 ' in ln for m in [ln] if 'pid=' in m]" || true
  sleep 1
  PYTHONPATH="$REPO" "$PYTHON" -m orchestrator.src.cli --root "$REPO" --db "$DB" watchdog check --auto-restart >> "$LOG_DIR/autodev.log" 2>&1 || true
  exit 1
fi

# 6. Push verified commit to GitHub and mark feedback items implemented
GIT_TERMINAL_PROMPT=0 git -c credential.helper='!gh auth git-credential' -C "$REPO" push origin main:main main:v3-verified >> "$LOG_DIR/autodev.log" 2>&1 || true

DEV_NOTE="Implemented & verified automatically in commit $(git -C "$REPO" rev-parse --short HEAD)."
if [[ -f "/tmp/fano_autodev_note_$$.txt" ]]; then
  DEV_NOTE="$(head -c 500 "/tmp/fano_autodev_note_$$.txt") ($(git -C "$REPO" rev-parse --short HEAD))"
  rm -f "/tmp/fano_autodev_note_$$.txt"
fi

"$PYTHON" -c '
import json, subprocess, sys
fb = json.loads(sys.argv[1])
note = sys.argv[2]
for item in fb:
    fid = item.get("id")
    if fid:
        subprocess.run([sys.executable, "-m", "orchestrator.src.cli", "--root", "/home/swami/fano/repo", "--db", "/home/swami/fano/repo/data/research.db", "feedback", "update", fid, "--status", "implemented", "--note", note], check=False)
' "$OPEN_FB" "$DEV_NOTE" >> "$LOG_DIR/autodev.log" 2>&1 || true

echo "[$(date -Is)] Successfully deployed & verified commit $(git -C "$REPO" rev-parse --short HEAD)." >> "$LOG_DIR/autodev.log"
