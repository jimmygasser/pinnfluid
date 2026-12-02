# Deploying the web app

The recommended public deployment uses one NVIDIA L4 GPU on Cloud Run. It
serves both final cascades, keeps the Hybrid selected by default, and scales to
zero when idle. All four checkpoints are baked into the image, so a cold
instance does not download model weights before serving its first request.

`Dockerfile.gpu` is the production image. The original `Dockerfile` remains a
CPU-only fallback for local use or a lower-cost service.

## Prerequisites

1. Put all four release assets in `pinnfluid/webapp/checkpoints/`. Run
   `python pinnfluid/webapp/fetch_checkpoints.py` after its release URLs have
   been configured.
2. Install Docker with NVIDIA Container Toolkit support for the local GPU test.
3. Install the Google Cloud CLI and create a Google Cloud project with billing
   enabled.

## Local GPU test

From the repository root:

```bash
docker build --progress=plain -f Dockerfile.gpu -t pinnfluid-web:gpu-local .

docker run --rm --gpus all pinnfluid-web:gpu-local \
  python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'

docker run --rm --name pinnfluid-web-gpu \
  --gpus all \
  -p 8080:8080 \
  --memory=12g \
  --cpus=4 \
  pinnfluid-web:gpu-local
```

Open <http://localhost:8080>. Verify the runtime in another terminal:

```bash
curl -fsS http://localhost:8080/status
```

The JSON must contain `"resolved": "cuda"`, `"cuda_available": true`, both
model ids, and the NVIDIA GPU name. `PINN_DEVICE=cuda` makes a missing GPU fail
loudly instead of silently running the public service on CPU.

## Google Cloud setup

Choose the identifiers once. Cloud Run L4 is available in Belgium; keep the
Artifact Registry repository and service in the same region.

```bash
PROJECT_ID=your-gcp-project-id
REGION=europe-west1
SERVICE=pinnfluid
REPOSITORY=pinnfluid

gcloud auth login
gcloud config set project "$PROJECT_ID"
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com

gcloud artifacts repositories create "$REPOSITORY" \
  --repository-format=docker \
  --location="$REGION" \
  --description="pinnfluid web images"
```

If the repository already exists, the final command reports `ALREADY_EXISTS`;
continue with the build.

## Build and deploy

Cloud Build uses `cloudbuild.gpu.yaml`, which explicitly selects
`Dockerfile.gpu`:

```bash
TAG=0.1.0-beta
IMAGE="$REGION-docker.pkg.dev/$PROJECT_ID/$REPOSITORY/web:$TAG"

gcloud builds submit \
  --config cloudbuild.gpu.yaml \
  --substitutions "_IMAGE=$IMAGE" \
  .
```

Deploy privately first:

```bash
gcloud run deploy "$SERVICE" \
  --image "$IMAGE" \
  --region "$REGION" \
  --platform managed \
  --execution-environment gen2 \
  --no-allow-unauthenticated \
  --gpu 1 \
  --gpu-type nvidia-l4 \
  --no-gpu-zonal-redundancy \
  --cpu 4 \
  --memory 16Gi \
  --concurrency 4 \
  --timeout 3600 \
  --max-instances 1 \
  --min-instances 0 \
  --no-cpu-throttling \
  --set-env-vars "^@^PINN_DEVICE=cuda@PINN_WEBAPP_HOST=0.0.0.0@PINN_WEBAPP_MODELS=hybrid-cascade-292d-pinn,grid-unet-cascade-292d-pinn@PINN_WEBAPP_GITHUB_URL=https://github.com/jimmygasser/pinnfluid@PINN_WEBAPP_RESULTS_DIR=/tmp/pinnfluid-results@PINN_WEBAPP_MAX_RUNS=5@PINN_WEBAPP_MAX_GB=1@PINN_WEBAPP_MAX_ACTIVE_JOBS=1@PINN_WEBAPP_RATE_LIMIT_JOBS=4@PINN_WEBAPP_RATE_LIMIT_PREP=12@PINN_WEBAPP_RATE_LIMIT_WINDOW=3600@PINN_WEBAPP_MAX_ROSE_SECTORS=8@PINN_WEBAPP_MAX_REQUEST_MB=32@PINN_WEBAPP_MAX_UPLOAD_MB=20@PINN_WEBAPP_MAX_DOMAIN_M=3000@PINN_WEBAPP_MAX_SINGLE_STRUCTURES=10@PINN_WEBAPP_ENABLE_RUN_INDEX=0@PINN_WEBAPP_TORCH_THREADS=4@OMP_NUM_THREADS=4@MKL_NUM_THREADS=4@OPENBLAS_NUM_THREADS=4@NUMEXPR_NUM_THREADS=4"
```

`--no-cpu-throttling` is required by the current background-thread job model.
`--max-instances 1` keeps jobs and status polls on the same in-memory instance
and caps simultaneous GPU allocation. `--min-instances 0` allows scale-to-zero.
The non-zonal L4 option is appropriate for a restartable research demo and is
cheaper than zonal redundancy.

## Private smoke test

Proxy the private service to a local port:

```bash
gcloud run services proxy "$SERVICE" --region "$REGION" --port 8085
```

Open <http://localhost:8085>, check `/status`, and complete one Hybrid and one
U-Net prediction. Inspect Cloud Run logs if either fails:

```bash
gcloud run services logs read "$SERVICE" --region "$REGION" --limit 100
```

## Make it public

After the private smoke test, disable the Invoker IAM check (Google's
recommended public-access method):

```bash
gcloud run services update "$SERVICE" \
  --region "$REGION" \
  --no-invoker-iam-check

gcloud run services describe "$SERVICE" \
  --region "$REGION" \
  --format='value(status.url)'
```

## Cost controls

Three different controls are involved:

- **Cloud Run:** `min-instances=0` and `max-instances=1` control allocated
  instances. They do not impose a monthly spending ceiling.
- **Application:** one terrain or prediction operation at a time, four
  prediction submissions per hour, twelve terrain/input operations per hour,
  and at most eight wind-rose sectors are enforced in-process. Request, upload,
  domain and structure-count limits are enforced server-side. Counters reset on
  scale-down; these are practical beta guards, not DDoS protection.
  The browser requests a DEM footprint 1.5 times the model-domain size so a
  wind-aligned 3 km square remains covered. The server permits up to 1.6 times
  to absorb projection distortion; the model domain itself remains capped at
  3 km.
- **Cloud Billing:** create a project budget and email alerts in
  **Billing > Budgets & alerts**. Start with a small monthly budget such as
  USD/CHF 10 and alerts at 50%, 90%, and 100%. A budget alert notifies you; it
  does not automatically stop the service. Google Cloud budgets are alerts,
  not hard spending caps. A strict monetary shutdown requires budget Pub/Sub
  automation or manually disabling the service when an alert is received.

To adjust the public limit later:

```bash
gcloud run services update "$SERVICE" \
  --region "$REGION" \
  --update-env-vars PINN_WEBAPP_RATE_LIMIT_JOBS=8
```

For stronger per-user enforcement, put the service behind an external HTTPS
load balancer with Cloud Armor rate limiting or add authentication. That adds
cost and complexity and is not required for the initial low-traffic beta.

## Split front / GPU deployment (current production)

Since v0.2.1 the public site runs as two Cloud Run services from the same image:

| service | role | resources | access |
|---|---|---|---|
| `pinnfluid` (mapped to pinnfluid.ch) | front: page, result views, downloads | 4 vCPU, 8 GiB, no GPU, request-based billing, max 3 | public |
| `pinnfluid-gpu` | DEM download, case build, predict and wind-rose jobs | 1 L4, 4 vCPU, 16 GiB, instance-based billing, max 1 | private (`roles/run.invoker` for the default compute service account) |

The front is put in proxy mode by `PINN_WEBAPP_GPU_BACKEND_URL`. It forwards
`POST /download_dem`, `/upload_dem`, `/build_inputs`, `/predict`,
`/predict_rose` and well-formed `GET /job_status` requests to the GPU service
with a Google ID token. Everything else is answered by the front, so crawlers
and uptime checks never start the GPU. Both services mount the bucket
`gs://pinnfluid-web-results` (Cloud Storage FUSE, `metadata-cache-ttl-secs=0`)
at `/mnt/results` as `PINN_WEBAPP_RESULTS_DIR`. The bucket deletes objects
after 14 days.

To roll out a new image, update both services with `--image` only:

```bash
IMG=europe-west1-docker.pkg.dev/pinnfluid-web/pinnfluid/web:<version>
gcloud run services update pinnfluid-gpu --region europe-west1 --image "$IMG"
gcloud run services update pinnfluid --region europe-west1 --image "$IMG"
```

Do not recreate the domain mappings: the Google-managed certificates cannot
renew behind the Cloudflare proxy, and Cloudflare therefore runs in SSL mode
Full (not strict).

## Storage and cold starts

In the single-service setup, the `/tmp` result store is ephemeral and consumes
instance memory, so completed runs disappear whenever Cloud Run scales the
instance down. The split deployment above stores results in Cloud Storage
instead. Files written there cannot change permissions or timestamps, so
`results_io` copies file contents only.

The first request after scale-to-zero includes container startup, Python imports,
checkpoint loading, and model inference. Later requests on the same warm
instance reuse both cached model stacks.

## CPU fallback

The CPU image remains available:

```bash
docker build --progress=plain -t pinnfluid-web:cpu-local .
docker run --rm -p 8080:8080 --memory=4g --cpus=4 pinnfluid-web:cpu-local
```

For a CPU Cloud Run deployment, remove the GPU flags, use 4 GiB memory, and set
`PINN_WEBAPP_MODELS=hybrid-cascade-292d-pinn` unless long U-Net waits are
acceptable.
