#!/bin/bash
# AlphaSwarm VM start-up script (runs as root on every boot; idempotent).
# Reads its settings from instance metadata written by deploy.sh:
#   alphaswarm-image     container image to run
#   alphaswarm-mode      realtime | autopilot
#   alphaswarm-args      arguments after the mode, e.g. "--config /data/config/config.toml --inbox /data/inbox"
#   alphaswarm-bucket    optional gs://bucket for config, inbox, outbox and state backups
#   alphaswarm-schedule  autopilot only: systemd OnCalendar expression
#   alphaswarm-webhook-secret  optional Secret Manager secret holding the alerts webhook URL
#   alphaswarm-signing-secret  optional Secret Manager secret holding the order/audit signing key
# ALPHASWARM_DRY_RUN=1 writes the unit files to $ALPHASWARM_UNIT_DIR and touches nothing else (for tests).
set -euo pipefail

md() {
  local override="ALPHASWARM_MD_${1//-/_}"
  if [[ -n "${!override+x}" ]]; then printf '%s' "${!override}"; return; fi
  curl -fs -H "Metadata-Flavor: Google" \
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1" || true
}

IMAGE="$(md alphaswarm-image)"
MODE="$(md alphaswarm-mode)"
ARGS="$(md alphaswarm-args)"
BUCKET="$(md alphaswarm-bucket)"
SCHEDULE="$(md alphaswarm-schedule)"
WEBHOOK_SECRET="$(md alphaswarm-webhook-secret)"
SIGNING_SECRET="$(md alphaswarm-signing-secret)"
ENVFILE=/etc/alphaswarm.env
DATA=/mnt/disks/alphaswarm
DEV=/dev/disk/by-id/google-alphaswarm-data
UNITS="${ALPHASWARM_UNIT_DIR:-/etc/systemd/system}"
DRY="${ALPHASWARM_DRY_RUN:-0}"

[[ -n "$IMAGE" && -n "$MODE" ]] || { echo "alphaswarm: image/mode metadata missing" >&2; exit 1; }
[[ "$MODE" == realtime || "$MODE" == autopilot ]] || { echo "alphaswarm: unknown mode $MODE" >&2; exit 1; }

if [[ "$DRY" != 1 ]]; then
  # persistent data disk: formatted once, mounted on every boot, survives VM re-creation
  if ! blkid "$DEV" >/dev/null 2>&1; then
    mkfs.ext4 -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard "$DEV"
  fi
  mkdir -p "$DATA"
  mountpoint -q "$DATA" || mount -o discard,defaults "$DEV" "$DATA"
  grep -q " $DATA " /etc/fstab || echo "$DEV $DATA ext4 discard,defaults,nofail 0 2" >> /etc/fstab
  mkdir -p "$DATA/state" "$DATA/inbox" "$DATA/config"
  if [[ -n "$BUCKET" ]]; then  # config, history file and sector map live in the bucket
    gsutil -q -m rsync -r "$BUCKET/config" "$DATA/config" || echo "alphaswarm: no $BUCKET/config yet" >&2
  fi
  chown -R 10001:10001 "$DATA"  # the container runs as uid 10001

  command -v docker >/dev/null || { apt-get update -q && apt-get install -y -q docker.io; }
  systemctl enable --now docker
  gcloud auth configure-docker "${IMAGE%%/*}" --quiet
  docker pull "$IMAGE"

  # secrets (alerts webhook URL, signing key): read from Secret Manager at boot into a root-only
  # file, never kept in instance metadata (which every project viewer can read)
  install -m 600 /dev/null "$ENVFILE"
  secret_env() {  # secret_env VAR SECRET_NAME
    local value
    if value="$(gcloud secrets versions access latest --secret="$2" 2>/dev/null)"; then
      printf '%s=%s\n' "$1" "$value" >> "$ENVFILE"
    else
      echo "alphaswarm: cannot read secret $2 for $1" >&2
      return 1
    fi
  }
  [[ -z "$WEBHOOK_SECRET" ]] || secret_env ALPHASWARM_WEBHOOK_URL "$WEBHOOK_SECRET" ||
    echo "alphaswarm: alerts go to alerts.jsonl only" >&2
  # without its signing key the engine would write unsigned orders: keep it stopped instead
  if [[ -n "$SIGNING_SECRET" ]] && ! secret_env ALPHASWARM_SIGNING_KEY "$SIGNING_SECRET"; then
    systemctl disable --now alphaswarm.service alphaswarm.timer 2>/dev/null || true
    echo "alphaswarm: engine kept stopped until the signing key can be read" >&2
    exit 1
  fi
fi

# hardened: read-only root filesystem (writes go to /data and a small /tmp), no Linux capabilities,
# no privilege escalation, bounded process count; the image already runs as an unprivileged user
HARDEN="--read-only --tmpfs /tmp:rw,nosuid,nodev,size=512m --cap-drop ALL --security-opt no-new-privileges --pids-limit 2048"
RUN="/usr/bin/docker run --rm --name alphaswarm-$MODE $HARDEN --env-file $ENVFILE -v $DATA:/data --log-driver=gcplogs $IMAGE $MODE $ARGS"

if [[ "$MODE" == realtime ]]; then
  cat > "$UNITS/alphaswarm.service" <<UNIT
[Unit]
Description=AlphaSwarm real-time engine
After=docker.service network-online.target
Requires=docker.service
Wants=network-online.target

[Service]
ExecStartPre=-/usr/bin/docker rm -f alphaswarm-$MODE
ExecStart=$RUN
# docker stop sends SIGTERM: the engine checkpoints, writes its report and releases its lock
ExecStop=/usr/bin/docker stop -t 60 alphaswarm-$MODE
TimeoutStopSec=90
# restart after a crash; a clean finish (0) or a SIGTERM shutdown (130) is not a failure
Restart=on-failure
SuccessExitStatus=130
RestartSec=10

[Install]
WantedBy=multi-user.target
UNIT
  ENABLE=(alphaswarm.service)
else
  cat > "$UNITS/alphaswarm.service" <<UNIT
[Unit]
Description=AlphaSwarm autopilot cycle
After=docker.service network-online.target
Requires=docker.service

[Service]
Type=oneshot
ExecStartPre=-/usr/bin/docker rm -f alphaswarm-$MODE
ExecStart=$RUN
TimeoutStartSec=6h
UNIT
  cat > "$UNITS/alphaswarm.timer" <<UNIT
[Unit]
Description=Run the AlphaSwarm autopilot on schedule

[Timer]
OnCalendar=${SCHEDULE:-Mon..Fri 22:30 UTC}
Persistent=true

[Install]
WantedBy=timers.target
UNIT
  ENABLE=(alphaswarm.timer)
fi

if [[ -n "$BUCKET" ]]; then
  # inbox: bar files uploaded to the bucket are moved onto the disk (sortable names, e.g. bar_2026-12-04T15-30.csv)
  # outbox: orders are mirrored to the bucket for your OMS; state is backed up hourly
  cat > "$UNITS/alphaswarm-sync.service" <<UNIT
[Unit]
Description=AlphaSwarm bucket sync (inbox in, outbox out)
After=network-online.target

[Service]
ExecStart=/bin/bash -c 'while true; do gsutil -q -m mv "$BUCKET/inbox/*" "$DATA/inbox/" 2>/dev/null && chown -R 10001:10001 "$DATA/inbox"; [ -d "$DATA/state/outbox" ] && gsutil -q -m rsync -r "$DATA/state/outbox" "$BUCKET/outbox"; sleep 5; done'
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
UNIT
  cat > "$UNITS/alphaswarm-backup.service" <<UNIT
[Unit]
Description=AlphaSwarm state backup to Cloud Storage

[Service]
Type=oneshot
ExecStart=/usr/bin/gsutil -q -m rsync -r "$DATA/state" "$BUCKET/state-backup"
UNIT
  cat > "$UNITS/alphaswarm-backup.timer" <<UNIT
[Unit]
Description=Hourly AlphaSwarm state backup

[Timer]
OnCalendar=hourly
Persistent=true

[Install]
WantedBy=timers.target
UNIT
  ENABLE+=(alphaswarm-sync.service alphaswarm-backup.timer)
fi

if [[ "$DRY" == 1 ]]; then
  echo "dry run: wrote ${ENABLE[*]} to $UNITS"
  exit 0
fi
systemctl daemon-reload
systemctl enable "${ENABLE[@]}"
systemctl restart "${ENABLE[@]}"
echo "alphaswarm: $MODE running from $IMAGE"
