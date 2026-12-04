#!/usr/bin/env bash
# Measure whether a GPU helps, on real hardware, then delete everything it created.
#
#   PROJECT=my-project ./deploy/gcp/bench_gpu.sh
#
# Creates a Spot VM with one NVIDIA T4 (Turing, like a GTX 1650: weak float64), builds the
# GPU image, runs `alphaswarm bench` on CPU and GPU, prints the result and deletes the VM.
# Needs GPU quota in the zone (new projects often have none: request "NVIDIA T4 GPUs").
# Optional: ZONE (us-central1-a), GPU (nvidia-tesla-t4), MACHINE (n1-standard-8), ASSETS, DAYS,
# IMAGE_FAMILY/IMAGE_PROJECT for a Deep Learning VM image with the NVIDIA driver, Docker and the
# NVIDIA container toolkit (list current ones with:
#   gcloud compute images list --project deeplearning-platform-release --no-standard-images | grep -i cu12).
set -euo pipefail
PROJECT="${PROJECT:?set PROJECT}"
ZONE="${ZONE:-us-central1-a}"
REGION="${ZONE%-*}"
GPU="${GPU:-nvidia-tesla-t4}"
MACHINE="${MACHINE:-n1-standard-8}"
ASSETS="${ASSETS:-1000}"
DAYS="${DAYS:-2500}"
IMAGE_FAMILY="${IMAGE_FAMILY:-common-cu124-debian-11-py310}"
IMAGE_PROJECT="${IMAGE_PROJECT:-deeplearning-platform-release}"
REPO="${REPO:-alphaswarm}"
NAME="alphaswarm-gpu-bench-$(date +%s)"
IMAGE="$REGION-docker.pkg.dev/$PROJECT/$REPO/alphaswarm-gpu:$(git rev-parse --short HEAD 2>/dev/null || date +%s)"

cd "$(dirname "$0")/../.."
gcloud config set project "$PROJECT" >/dev/null
gcloud services enable compute.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com
gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$REPO" --repository-format=docker --location "$REGION"
echo "==> building the GPU image"
gcloud builds submit --config deploy/gcp/cloudbuild.yaml --substitutions "_IMAGE=$IMAGE,_DOCKERFILE=Dockerfile.gpu" .

cleanup() { echo "==> deleting $NAME"; gcloud compute instances delete "$NAME" --zone "$ZONE" --quiet || true; }
trap cleanup EXIT
echo "==> creating $NAME ($MACHINE + $GPU, Spot)"
gcloud compute instances create "$NAME" --zone "$ZONE" --machine-type "$MACHINE" \
  --accelerator "type=$GPU,count=1" --maintenance-policy TERMINATE \
  --provisioning-model SPOT --instance-termination-action DELETE --max-run-duration 2h \
  --image-family "$IMAGE_FAMILY" --image-project "$IMAGE_PROJECT" --boot-disk-size 100GB \
  --scopes cloud-platform --metadata install-nvidia-driver=True

echo "==> waiting for the NVIDIA driver"
for _ in $(seq 1 60); do
  if gcloud compute ssh "$NAME" --zone "$ZONE" --command "nvidia-smi -L" --quiet 2>/dev/null; then break; fi
  sleep 15
done
gcloud compute ssh "$NAME" --zone "$ZONE" --quiet --command "
  set -e
  sudo gcloud auth configure-docker $REGION-docker.pkg.dev --quiet   # root's docker config: used by sudo docker
  sudo docker run --rm --gpus all $IMAGE bench --assets $ASSETS --days $DAYS --hypotheses 20
"
