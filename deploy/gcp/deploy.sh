#!/usr/bin/env bash
# Deploy AlphaSwarm to a Google Compute Engine VM.
#
#   PROJECT=my-project ./deploy/gcp/deploy.sh realtime     # always-on real-time engine
#   PROJECT=my-project ./deploy/gcp/deploy.sh autopilot    # scheduled autopilot cycles
#
# Optional environment variables:
#   REGION (us-central1)  ZONE ($REGION-a)  MACHINE (e2-standard-4)  DISK_GB (50)
#   BUCKET  gs://bucket for config/, inbox/, outbox/ and state backups; without it the VM
#           runs a self-contained demo replay of the synthetic market
#   ARGS    arguments after the mode (defaults below)
#   SCHEDULE  autopilot timer, systemd OnCalendar syntax ("Mon..Fri 22:30 UTC")
#   NAME    VM name (alphaswarm-<mode>)
#   WEBHOOK_SECRET  Secret Manager secret holding the alerts webhook URL (Slack, Teams, ...);
#           create it first: printf '%s' "$URL" | gcloud secrets create alphaswarm-webhook --data-file=-
#   SIGNING_SECRET  Secret Manager secret holding the order/audit signing key;
#           create it first: alphaswarm keygen 2>/dev/null | tr -d '\n' | gcloud secrets create alphaswarm-signing --data-file=-
#
# Re-running the script rebuilds the image and restarts the VM with it; the data disk
# (state, library, track record) is kept. The VM is stopped gracefully, so the engine
# checkpoints before it goes down.
set -euo pipefail

MODE="${1:-realtime}"
[[ "$MODE" == realtime || "$MODE" == autopilot ]] || { echo "usage: $0 realtime|autopilot" >&2; exit 2; }
PROJECT="${PROJECT:?set PROJECT to your Google Cloud project id}"
REGION="${REGION:-us-central1}"
ZONE="${ZONE:-$REGION-a}"
MACHINE="${MACHINE:-e2-standard-4}"
DISK_GB="${DISK_GB:-50}"
BUCKET="${BUCKET:-}"
WEBHOOK_SECRET="${WEBHOOK_SECRET:-}"
SIGNING_SECRET="${SIGNING_SECRET:-}"
NAME="${NAME:-alphaswarm-$MODE}"
REPO="${REPO:-alphaswarm}"
SCHEDULE="${SCHEDULE:-Mon..Fri 22:30 UTC}"
TAG="$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M%S)"
IMAGE="$REGION-docker.pkg.dev/$PROJECT/$REPO/alphaswarm:$TAG"
SA_NAME=alphaswarm-vm
SA="$SA_NAME@$PROJECT.iam.gserviceaccount.com"

if [[ -z "${ARGS:-}" ]]; then
  if [[ -n "$BUCKET" && "$MODE" == realtime ]]; then
    ARGS="--config /data/config/config.toml --inbox /data/inbox --state /data/state"
  elif [[ -n "$BUCKET" ]]; then
    ARGS="--config /data/config/config.toml --state /data/state --once"
  elif [[ "$MODE" == realtime ]]; then
    ARGS="--replay --replay-start 1500 --speed 1 --state /data/state"  # demo: one bar per second
  else
    ARGS="--config /app/examples/autopilot_replay.toml --state /data/state --cycles 5"
  fi
fi

cd "$(dirname "$0")/../.."
echo "==> project $PROJECT, zone $ZONE, $MODE on $MACHINE, image $IMAGE"
gcloud config set project "$PROJECT" >/dev/null
gcloud services enable compute.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com \
  logging.googleapis.com storage.googleapis.com

gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$REPO" --repository-format=docker --location "$REGION" \
    --description "AlphaSwarm images"

echo "==> building the image with Cloud Build (the build runs the test suite)"
gcloud builds submit --config deploy/gcp/cloudbuild.yaml --substitutions "_IMAGE=$IMAGE,_DOCKERFILE=Dockerfile" .

gcloud iam service-accounts describe "$SA" >/dev/null 2>&1 ||
  gcloud iam service-accounts create "$SA_NAME" --display-name "AlphaSwarm VM"
for role in roles/artifactregistry.reader roles/logging.logWriter roles/monitoring.metricWriter; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$SA" --role "$role" \
    --condition=None >/dev/null
done
if [[ -n "$BUCKET" ]]; then
  gcloud storage buckets describe "$BUCKET" >/dev/null 2>&1 ||
    gcloud storage buckets create "$BUCKET" --location "$REGION" --uniform-bucket-level-access
  gcloud storage buckets add-iam-policy-binding "$BUCKET" --member "serviceAccount:$SA" \
    --role roles/storage.objectAdmin >/dev/null
fi
for secret in $WEBHOOK_SECRET $SIGNING_SECRET; do  # the VM may read these secrets, nothing else
  gcloud services enable secretmanager.googleapis.com
  gcloud secrets add-iam-policy-binding "$secret" --member "serviceAccount:$SA" \
    --role roles/secretmanager.secretAccessor >/dev/null
done

gcloud compute disks describe "$NAME-data" --zone "$ZONE" >/dev/null 2>&1 ||
  gcloud compute disks create "$NAME-data" --zone "$ZONE" --size "${DISK_GB}GB" --type pd-balanced

# '^|^' switches gcloud's list delimiter so values may contain commas and spaces
METADATA="^|^alphaswarm-image=$IMAGE|alphaswarm-mode=$MODE|alphaswarm-args=$ARGS|alphaswarm-bucket=$BUCKET|alphaswarm-schedule=$SCHEDULE|alphaswarm-webhook-secret=$WEBHOOK_SECRET|alphaswarm-signing-secret=$SIGNING_SECRET"

if gcloud compute instances describe "$NAME" --zone "$ZONE" >/dev/null 2>&1; then
  echo "==> updating $NAME: graceful stop, new metadata, start"
  gcloud compute instances add-metadata "$NAME" --zone "$ZONE" --metadata "$METADATA" \
    --metadata-from-file startup-script=deploy/gcp/startup.sh
  gcloud compute instances stop "$NAME" --zone "$ZONE"
  gcloud compute instances start "$NAME" --zone "$ZONE"
else
  echo "==> creating $NAME"
  gcloud compute instances create "$NAME" --zone "$ZONE" --machine-type "$MACHINE" \
    --image-family debian-12 --image-project debian-cloud --boot-disk-size 30GB \
    --disk "name=$NAME-data,device-name=alphaswarm-data,mode=rw,auto-delete=no" \
    --service-account "$SA" --scopes cloud-platform \
    --shielded-secure-boot --shielded-vtpm \
    --metadata "$METADATA" --metadata-from-file startup-script=deploy/gcp/startup.sh
fi

cat <<MSG
==> done. Useful commands:
  logs:    gcloud logging read 'resource.type="gce_instance" AND jsonPayload.container.name:"alphaswarm"' --limit 50 --project $PROJECT
  status:  gcloud compute ssh $NAME --zone $ZONE --command 'sudo docker run --rm -v /mnt/disks/alphaswarm:/data $IMAGE status --state /data/state'
  halt:    gcloud compute ssh $NAME --zone $ZONE --command 'sudo docker run --rm -v /mnt/disks/alphaswarm:/data $IMAGE halt --state /data/state'
  resume:  gcloud compute ssh $NAME --zone $ZONE --command 'sudo docker run --rm -v /mnt/disks/alphaswarm:/data $IMAGE resume --state /data/state'
  stop:    gcloud compute instances stop $NAME --zone $ZONE     (graceful; state is kept on $NAME-data)
MSG
