# Running AlphaSwarm on Google Cloud

You do not need the cloud for speed: a laptop runs the real-time engine in a few
milliseconds per bar. Use Google Cloud when the system must **run 24/7** (a laptop
sleeps, loses Wi-Fi and reboots for updates), or to **measure a GPU** on real hardware.

## What the deploy script builds

```text
Cloud Build ── builds the image (runs the full test suite) ──> Artifact Registry
                                                                    │ pull
Compute Engine VM (Debian 12, dedicated service account) ───────────┘
  ├─ systemd: alphaswarm.service (real-time, restarts after a crash)
  │           or alphaswarm.timer (autopilot on a schedule)
  ├─ persistent disk  /mnt/disks/alphaswarm  (state, library, track record; kept if the VM is deleted)
  ├─ logs ─> Cloud Logging
  └─ optional bucket sync:  gs://BUCKET/inbox/ ─> engine ─> gs://BUCKET/outbox/,  hourly state backup
```

Stopping the VM is graceful: the container gets SIGTERM, checkpoints, writes its
report and releases its lock, so restarting resumes exactly where it stopped.

## Before you start

1. Install the Google Cloud CLI and sign in: `gcloud auth login`.
2. Have a project with billing enabled; note its id.
3. Run the scripts from the repository root on your own machine.

## Deploy

```bash
# 1) Demo, no data needed: the real-time engine replays the synthetic market at one bar per second
PROJECT=my-project ./deploy/gcp/deploy.sh realtime

# 2) Live on your data through a bucket
PROJECT=my-project BUCKET=gs://my-alphaswarm ./deploy/gcp/deploy.sh realtime
#    upload once:   gs://my-alphaswarm/config/config.toml, history.parquet (and sectors.csv)
#                   with data.path = "/data/config/history.parquet" in config.toml
#    every bar:     upload one file to gs://my-alphaswarm/inbox/ (sortable names: bar_2026-12-04T15-30.csv)
#    orders appear: gs://my-alphaswarm/outbox/latest_targets.csv and latest_orders.json

# 3) Daily autopilot instead of real time (weekdays after the US close)
PROJECT=my-project BUCKET=gs://my-alphaswarm SCHEDULE="Mon..Fri 22:30 UTC" ./deploy/gcp/deploy.sh autopilot
```

Re-running the same command rebuilds the image and restarts the VM on it; the data disk is kept.
Options: `REGION`, `ZONE`, `MACHINE` (default `e2-standard-4`, enough for about 1,000 stocks),
`DISK_GB`, `ARGS` (arguments after the mode), `NAME`.

## Operate

```bash
gcloud logging read 'resource.type="gce_instance" AND jsonPayload.container.name:"alphaswarm"' --limit 50
gcloud compute ssh alphaswarm-realtime --command 'sudo cat /mnt/disks/alphaswarm/state/realtime_report.md'
# kill switch: the engine stops trading on its next bar (flatten; add --freeze to keep positions)
gcloud compute ssh alphaswarm-realtime --command 'sudo docker run --rm -v /mnt/disks/alphaswarm:/data IMAGE halt --state /data/state --reason "desk review"'
gcloud compute ssh alphaswarm-realtime --command 'sudo docker run --rm -v /mnt/disks/alphaswarm:/data IMAGE resume --state /data/state'
gcloud compute instances stop alphaswarm-realtime      # graceful; you keep paying only for the disk
gcloud compute instances delete alphaswarm-realtime    # the data disk survives (auto-delete=no)
```

**Alerts.** Store the webhook URL of your Slack or Teams channel in Secret Manager and name the secret
when you deploy. The VM gets read access to that one secret, reads it at boot into a root-only file and
passes it to the container. It never goes into instance metadata, which every project viewer can read.

```bash
printf '%s' "https://hooks.slack.com/services/..." | gcloud secrets create alphaswarm-webhook --data-file=-
PROJECT=my-project BUCKET=gs://my-alphaswarm WEBHOOK_SECRET=alphaswarm-webhook ./deploy/gcp/deploy.sh realtime
```

`IMAGE` is the image the deploy script printed (it also prints these commands with the image filled
in). The kill switch is a file, so it survives restarts until you resume.

Costs: you pay for the VM while it runs, for the disk always and for builds and storage as
used. Check the Google Cloud pricing calculator for your region and machine type.

## Does a GPU help? Measure it

```bash
PROJECT=my-project ./deploy/gcp/bench_gpu.sh            # T4 Spot VM, deleted automatically afterwards
ASSETS=3000 DAYS=5000 PROJECT=my-project ./deploy/gcp/bench_gpu.sh
```

It builds the GPU image, runs `alphaswarm bench` (CPU and GPU, with the correctness
check), prints the numbers and deletes the VM even if a step fails. A T4 has the same
weak double precision as a laptop GTX 1650, so the result transfers. New projects
often have no GPU quota: request "NVIDIA T4 GPUs" for the zone first. If Google has
renamed the Deep Learning VM image, set `IMAGE_FAMILY` (the script shows how to list them).

## Security

The VM runs as a dedicated service account with only these roles:
- Artifact Registry reader, logging and monitoring writer;
- object admin on your bucket, if you use one.

The image runs as a non-root user. The script opens no ports. Check whether your project's
default network allows SSH from anywhere, and restrict it if so.

## What has been verified

- The image builds, passes the full test suite during the build, and runs bench, real time and
  the autopilot. Tested locally with Docker.
- Graceful shutdown on `docker stop` is tested: exit code 130, state and report saved.
- The hardened run flags (read-only root filesystem, `--cap-drop ALL`, `no-new-privileges`, process
  limit, unprivileged user) were tested locally with Docker: bench and a real-time replay with
  background research run, the state directory is created owner/group-only and the signed audit
  log verifies.
- The scripts pass `bash -n` and `shellcheck`, and the start-up script's generated systemd units
  were inspected in dry-run mode (`ALPHASWARM_DRY_RUN=1`).
- The Google Cloud commands themselves have not been run against a real project from this
  repository. If one fails, the error from `gcloud` names the missing permission, quota or API.
