#!/usr/bin/env bash
# Install / update Index Prediction on Satyam's Oracle server.
# Idempotent, run as root. This server uses Caddy (NOT nginx):
# installing nginx would fight Caddy for port 80 and break the
# other sites, so this script never touches nginx.
#
# What it does:
#   - clones/pulls satyampatelz/index-prediction to /opt/index-prediction
#   - Python venv + requirements
#   - systemd: index-prediction-api (server/api_server.py, port 18093),
#     index-prediction-live + timer (intraday paper signal 09:16 IST),
#     index-prediction-robot + timer (paper robot 09:16 IST, max
#     60-min hold + model-exit; state persisted, restart mid-trade is safe)
#   - cron (IST): recorder 09:05/15:40/19:30, daily prediction 16:05,
#     backup 20:00, auto-pull every 15 min (restarts API/robot
#     services when their code changes; robot state is persisted)
#   - Caddy: rewrites ONLY the indexprediction.duckdns.org block.
#     /api/nifty, /api/daily, /api/health, /api/signal, /api/robot
#     -> 127.0.0.1:18093
#     (all public by the owner's choice; the dashboard shows the
#     signal and he notes it himself). Everything else file_server.
#   - backs up the Caddyfile, validates, verifies all 4 sites +
#     APIs, rolls the Caddyfile back if existing sites break.
# Paper only. No broker, no orders.
set -euo pipefail

APP_DIR=/opt/index-prediction
DOMAIN=indexprediction.duckdns.org
REPO_URL=https://github.com/satyampatelz/index-prediction.git
BRANCH=main
CADDYFILE=/etc/caddy/Caddyfile
API_PORT=18093

if [ "$(id -u)" -ne 0 ]; then echo "Run with sudo."; exit 1; fi

# --- prerequisites (only install what is missing) ---
need_apt=0
command -v git >/dev/null 2>&1 || need_apt=1
command -v curl >/dev/null 2>&1 || need_apt=1
python3 -c 'import venv' >/dev/null 2>&1 || need_apt=1
# venv module can exist while ensurepip is missing (Ubuntu split pkg)
python3 -m ensurepip --version >/dev/null 2>&1 || need_apt=1
if [ "$need_apt" = 1 ]; then
  apt-get update -qq
  PYVER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    git curl ca-certificates "python${PYVER}-venv" python3-venv python3-pip
fi
git config --global --add safe.directory "$APP_DIR" 2>/dev/null || true

# --- dedicated unprivileged user ---
id indexpred >/dev/null 2>&1 || \
  useradd --system --home-dir "$APP_DIR" --shell /usr/sbin/nologin indexpred

# --- clone or update code (data/ is gitignored, never touched) ---
if [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" fetch origin "$BRANCH" --quiet
  git -C "$APP_DIR" checkout "$BRANCH" --quiet
  git -C "$APP_DIR" pull --ff-only origin "$BRANCH" --quiet
else
  git clone --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
fi
HEAD="$(git -C "$APP_DIR" rev-parse --short HEAD)"
echo "Repo at $APP_DIR, head $HEAD"
for f in website/index.html server/api_server.py intraday_signal.py \
         record_data.py daily_prediction.py model_v3.py robot_trader.py \
         groww_data.py accuracy_eval.py config/event_blocklist.txt; do
  [ -f "$APP_DIR/$f" ] || { echo "ERROR: $f missing"; exit 1; }
done

# --- python venv + requirements ---
if [ -d "$APP_DIR/.venv" ] && [ ! -x "$APP_DIR/.venv/bin/pip" ]; then
  rm -rf "$APP_DIR/.venv"  # half-created venv from a failed run
fi
if [ ! -x "$APP_DIR/.venv/bin/python" ]; then
  python3 -m venv "$APP_DIR/.venv"
fi
"$APP_DIR/.venv/bin/pip" install --quiet --upgrade pip
"$APP_DIR/.venv/bin/pip" install --quiet -r "$APP_DIR/requirements.txt"
"$APP_DIR/.venv/bin/python" -c 'import numpy, pandas, sklearn; print("python deps ok")'

mkdir -p "$APP_DIR/data/recorded" /opt/index-prediction-backups
touch "$APP_DIR/data/recorder.log" "$APP_DIR/data/intraday.log" \
      "$APP_DIR/data/daily.log" "$APP_DIR/data/robot.log" "$APP_DIR/data/groww.log"
chown -R indexpred:indexpred "$APP_DIR" /opt/index-prediction-backups
chmod 755 "$APP_DIR" "$APP_DIR/website"
chmod 644 "$APP_DIR/website/index.html"

# --- auto-update script (15 min, ff-only, data/ untouched) ---
cat > /usr/local/bin/index-prediction-update.sh <<'EOS'
#!/usr/bin/env bash
set -euo pipefail
APP_DIR=/opt/index-prediction
exec 9>/var/lock/index-prediction-update.lock
flock -n 9 || exit 0
cd "$APP_DIR"
git config --global --add safe.directory "$APP_DIR" 2>/dev/null || true
git fetch origin main --quiet
LOCAL="$(git rev-parse HEAD)"
REMOTE="$(git rev-parse origin/main)"
[ "$LOCAL" = "$REMOTE" ] && exit 0
echo "$(date -Is) updating $LOCAL -> $REMOTE"
CHANGED="$(git diff --name-only "$LOCAL" "$REMOTE")"
git pull --ff-only origin main --quiet
if echo "$CHANGED" | grep -qx "requirements.txt"; then
  "$APP_DIR/.venv/bin/pip" install --quiet -r "$APP_DIR/requirements.txt"
fi
mkdir -p "$APP_DIR/data/recorded"
chown -R indexpred:indexpred "$APP_DIR"
chmod 755 "$APP_DIR" "$APP_DIR/website"
chmod 644 "$APP_DIR/website/index.html"
if echo "$CHANGED" | grep -qx "server/api_server.py"; then
  systemctl restart index-prediction-api.service
  echo "$(date -Is) api_server.py changed, API service restarted"
fi
if echo "$CHANGED" | grep -qxE "robot_trader.py|groww_data.py"; then
  # Robot state data/robot_state.json me persisted hai, isliye
  # beech-trade restart safe hai: naya process trade sambhal lega.
  systemctl restart index-prediction-robot.service || true
  echo "$(date -Is) robot/groww code changed, robot service restarted"
fi
echo "$(date -Is) updated to $(git rev-parse --short HEAD)"
EOS
chmod 755 /usr/local/bin/index-prediction-update.sh

# --- backup script (same-disk backup, 14-day rotation) ---
# NOTE: this protects against accidental deletion/corruption, not
# against losing the whole server. Off-server backup is not included.
cat > /usr/local/bin/index-prediction-backup.sh <<'EOS'
#!/usr/bin/env bash
set -euo pipefail
APP_DIR=/opt/index-prediction
BACKUP_DIR=/opt/index-prediction-backups
mkdir -p "$BACKUP_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
ITEMS=()
for item in data/recorded data/paper_signals.csv data/daily_log.json \
            data/daily_predictions.json data/robot_state.json \
            data/robot_trades.csv data/groww_cache data/intraday.log; do
  [ -e "$APP_DIR/$item" ] && ITEMS+=("$item")
done
if [ "${#ITEMS[@]}" -eq 0 ]; then
  echo "$(date -Is) backup skipped: no data files yet"
  exit 0
fi
tar -czf "$BACKUP_DIR/backup-$STAMP.tar.gz.tmp" -C "$APP_DIR" "${ITEMS[@]}"
tar -tzf "$BACKUP_DIR/backup-$STAMP.tar.gz.tmp" > /dev/null  # verify
mv "$BACKUP_DIR/backup-$STAMP.tar.gz.tmp" "$BACKUP_DIR/backup-$STAMP.tar.gz"
# Rotation: 14 din se purane hatao, par kam se kam 3 backup hamesha rakho
# (backup 14 din fail rahe to aakhri achha backup na ude).
ls -t "$BACKUP_DIR"/backup-*.tar.gz 2>/dev/null | tail -n +4 | while read -r old; do
  [ "$(find "$old" -mtime +14)" ] && rm -f "$old"
done
echo "$(date -Is) backup done: backup-$STAMP.tar.gz (${ITEMS[*]})"
EOS
chmod 755 /usr/local/bin/index-prediction-backup.sh

# --- cron: recorder, daily prediction, backup, auto-update (IST) ---
cat > /etc/cron.d/index-prediction <<'EOS'
CRON_TZ=Asia/Kolkata
SHELL=/bin/bash
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
5 9 * * 1-5 indexpred cd /opt/index-prediction && .venv/bin/python record_data.py >> data/recorder.log 2>&1
40 15 * * 1-5 indexpred cd /opt/index-prediction && .venv/bin/python record_data.py >> data/recorder.log 2>&1
30 19 * * 1-5 indexpred cd /opt/index-prediction && .venv/bin/python record_data.py >> data/recorder.log 2>&1
5 16 * * 1-5 indexpred cd /opt/index-prediction && .venv/bin/python daily_prediction.py >> data/daily.log 2>&1
10 16 * * 1-5 indexpred cd /opt/index-prediction && .venv/bin/python groww_data.py --days 10 >> data/groww.log 2>&1
0 20 * * 1-5 root /usr/local/bin/index-prediction-backup.sh >> /var/log/index-prediction-backup.log 2>&1
*/15 * * * * root /usr/local/bin/index-prediction-update.sh >> /var/log/index-prediction-update.log 2>&1
EOS
chmod 644 /etc/cron.d/index-prediction

# --- systemd: API server (from the repo) ---
cat > /etc/systemd/system/index-prediction-api.service <<EOS
[Unit]
Description=Index Prediction API (nifty/daily/health/signal)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=indexpred
WorkingDirectory=$APP_DIR
ExecStart=$APP_DIR/.venv/bin/python server/api_server.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOS

# --- systemd: intraday paper signal + 09:16 IST timer ---
cat > /etc/systemd/system/index-prediction-live.service <<EOS
[Unit]
Description=Index Prediction intraday paper signal (paper only, no orders)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=indexpred
WorkingDirectory=$APP_DIR
ExecStart=$APP_DIR/.venv/bin/python intraday_signal.py --live
StandardOutput=append:$APP_DIR/data/intraday.log
StandardError=append:$APP_DIR/data/intraday.log
Restart=no

[Install]
WantedBy=multi-user.target
EOS
cat > /etc/systemd/system/index-prediction-live.timer <<'EOS'
[Unit]
Description=Start Index Prediction intraday paper signal at 09:16 IST Mon-Fri

[Timer]
OnCalendar=Mon..Fri 09:16 Asia/Kolkata
Persistent=false
Unit=index-prediction-live.service

[Install]
WantedBy=timers.target
EOS
# --- systemd: paper robot + 09:16 IST timer ---
# Robot state data/robot_state.json me persisted hai, isliye restart
# beech-trade me bhi safe hai: naya process wahi trade sambhalta hai.
cat > /etc/systemd/system/index-prediction-robot.service <<EOS
[Unit]
Description=Index Prediction paper robot (LO entry, HOLD, target/stoploss/model-exit/stuck/60min EXIT; paper only)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=indexpred
WorkingDirectory=$APP_DIR
ExecStart=$APP_DIR/.venv/bin/python robot_trader.py --live
StandardOutput=append:$APP_DIR/data/robot.log
StandardError=append:$APP_DIR/data/robot.log
Restart=no

[Install]
WantedBy=multi-user.target
EOS
cat > /etc/systemd/system/index-prediction-robot.timer <<'EOS'
[Unit]
Description=Start Index Prediction paper robot at 09:16 IST Mon-Fri

[Timer]
OnCalendar=Mon..Fri 09:16 Asia/Kolkata
Persistent=false
Unit=index-prediction-robot.service

[Install]
WantedBy=timers.target
EOS
systemctl daemon-reload
systemctl enable index-prediction-api.service >/dev/null 2>&1 || true
systemctl restart index-prediction-api.service
systemctl enable --now index-prediction-live.timer >/dev/null 2>&1 || \
  systemctl enable index-prediction-live.timer
systemctl enable --now index-prediction-robot.timer >/dev/null 2>&1 || \
  systemctl enable index-prediction-robot.timer
sleep 2
echo "API service: $(systemctl is-active index-prediction-api.service)"
echo "Live timer: $(systemctl is-enabled index-prediction-live.timer) / $(systemctl is-active index-prediction-live.timer)"
echo "Robot timer: $(systemctl is-enabled index-prediction-robot.timer) / $(systemctl is-active index-prediction-robot.timer)"

# Verify the API locally before touching Caddy
curl -s --max-time 15 "http://127.0.0.1:${API_PORT}/api/health" \
  -o /tmp/api-health-local.json || true
echo "Local /api/health: $(cat /tmp/api-health-local.json 2>/dev/null || echo MISSING)"

# Start today's live signal right away if the market is open (IST)
IST_HM="$(TZ=Asia/Kolkata date +%H%M)"
IST_DOW="$(TZ=Asia/Kolkata date +%u)"
if [ "$IST_DOW" -le 5 ] && [ "$IST_HM" -ge 0915 ] && [ "$IST_HM" -lt 1520 ]; then
  if systemctl is-active --quiet index-prediction-live.service; then
    echo "Live signal already running for today"
  else
    systemctl start index-prediction-live.service
    sleep 3
    echo "Live signal started now (market open): $(systemctl is-active index-prediction-live.service)"
  fi
  if systemctl is-active --quiet index-prediction-robot.service; then
    echo "Paper robot already running for today"
  else
    systemctl start index-prediction-robot.service
    sleep 3
    echo "Paper robot started now (market open): $(systemctl is-active index-prediction-robot.service)"
  fi
else
  echo "Market closed now (IST $(TZ=Asia/Kolkata date '+%a %H:%M')); live signal + robot start next trading day 09:16 IST"
fi

# --- Caddy: rewrite ONLY our site block; backup/validate/rollback ---
BACKUP="${CADDYFILE}.bak-$(date +%Y%m%d%H%M%S)"
cp -a "$CADDYFILE" "$BACKUP"
echo "Caddyfile backed up to $BACKUP"
python3 - "$CADDYFILE" "$DOMAIN" "$APP_DIR" "$API_PORT" <<'PYEOF'
import sys
path, domain, app_dir, port = sys.argv[1:5]
lines = open(path).read().splitlines()
out, i = [], 0
while i < len(lines):
    line = lines[i]
    if line.strip().startswith(domain) and "{" in line:
        if out and out[-1].strip().startswith("# Index Prediction"):
            out.pop()
        depth = line.count("{") - line.count("}")
        i += 1
        while i < len(lines) and depth > 0:
            depth += lines[i].count("{") - lines[i].count("}")
            i += 1
        continue
    out.append(line)
    i += 1
while out and out[-1].strip() == "":
    out.pop()
block = [
    "",
    "# Index Prediction dashboard + APIs (other sites untouched)",
    f"{domain} {{",
    "\tencode gzip",
    "\thandle /api/nifty {",
    f"\t\treverse_proxy 127.0.0.1:{port}",
    "\t}",
    "\thandle /api/daily {",
    f"\t\treverse_proxy 127.0.0.1:{port}",
    "\t}",
    "\thandle /api/health {",
    f"\t\treverse_proxy 127.0.0.1:{port}",
    "\t}",
    "\thandle /api/signal {",
    f"\t\treverse_proxy 127.0.0.1:{port}",
    "\t}",
    "\thandle /api/robot {",
    f"\t\treverse_proxy 127.0.0.1:{port}",
    "\t}",
    "\thandle {",
    f"\t\troot * {app_dir}/website",
    "\t\tfile_server",
    "\t}",
    "}",
]
open(path, "w").write("\n".join(out + block) + "\n")
print("Caddy site block rewritten for", domain)
PYEOF

rollback_caddy() {
  echo "ROLLBACK: restoring $BACKUP"
  cp -a "$BACKUP" "$CADDYFILE"
  caddy validate --config "$CADDYFILE" --adapter caddyfile
  systemctl reload caddy || systemctl restart caddy
}
if ! caddy validate --config "$CADDYFILE" --adapter caddyfile; then
  rollback_caddy
  echo "ERROR: Caddy config invalid; rolled back."
  exit 1
fi
systemctl reload caddy || systemctl restart caddy
sleep 2

# --- verify all 4 sites; roll back Caddyfile if existing ones break ---
for url in https://voiceaicare.duckdns.org/ \
           https://sakshishreyans.duckdns.org/ \
           https://satyamb.duckdns.org/ \
           "https://${DOMAIN}/"; do
  code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 "$url" || echo 000)"
  echo "Site check: $url -> HTTP $code"
  if [ "$code" != "200" ]; then
    rollback_caddy
    echo "ERROR: $url not 200 after Caddy change; rolled back."
    exit 1
  fi
done

# --- verify APIs over HTTPS ---
API_CODE="$(curl -s -o /tmp/api-nifty.json -w '%{http_code}' --max-time 20 "https://${DOMAIN}/api/nifty" || echo 000)"
PRICE="$(python3 -c 'import json; d=json.load(open("/tmp/api-nifty.json")); print(d["chart"]["result"][0]["meta"]["regularMarketPrice"])' 2>/dev/null || echo MISSING)"
echo "API check: /api/nifty -> HTTP $API_CODE price=$PRICE"
for ep in health daily signal robot; do
  code="$(curl -s -o "/tmp/api-$ep.json" -w '%{http_code}' --max-time 20 "https://${DOMAIN}/api/$ep" || echo 000)"
  echo "API check: /api/$ep -> HTTP $code $(head -c 200 "/tmp/api-$ep.json" 2>/dev/null)"
  if [ "$code" != "200" ]; then
    echo "WARNING: /api/$ep not 200 (site itself is fine; check: journalctl -u index-prediction-api -n 30)"
  fi
done
if [ "$API_CODE" != "200" ] || [ "$PRICE" = "MISSING" ]; then
  echo "WARNING: /api/nifty not returning a price right now (Yahoo may be down; website has backup proxies). First bytes:"
  head -c 300 /tmp/api-nifty.json; echo
fi

echo "DONE head=$HEAD domain=$DOMAIN api_nifty_http=$API_CODE price=$PRICE"
echo "Dashboard (signal shown publicly, paper only): https://${DOMAIN}/"
echo "APIs: /api/nifty /api/daily /api/health /api/signal /api/robot"
echo "Recorder: 09:05, 15:40, 19:30 IST Mon-Fri"
echo "Daily prediction: 16:05 IST Mon-Fri (first run at next 16:05)"
echo "Intraday paper signal: 09:16 IST Mon-Fri"
echo "Paper robot: 09:16 IST Mon-Fri (LO entry, HOLD, target/stoploss/model-exit/stuck/60min EXIT)"
echo "Backup: 20:00 IST Mon-Fri to /opt/index-prediction-backups (same disk, 14-day rotation)"
echo "Auto-update: every 15 min from GitHub main (data/ untouched)"
