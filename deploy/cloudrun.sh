#!/usr/bin/env bash
# Deploy the CodeGraph API to Google Cloud Run, serving examples/sample-shop.
#
#   PROJECT=my-project bash deploy/cloudrun.sh
#
# What it creates (all named codegraph*, nothing else is touched): an Artifact Registry repository, a
# service account that may only call Vertex AI and read one secret, a secret with a random API key, and
# a Cloud Run service. The service is private: callers need Google permission to invoke it AND the key.
# It scales to zero, runs at most one instance and stops using the model after $DAILY_USD a day.
# The index and the spend record live in the instance, so a cold start rebuilds and resets them.
set -euo pipefail
: "${PROJECT:?set PROJECT to your Google Cloud project id}"
REGION=${REGION:-us-central1}
MODEL=${MODEL:-gemini:gemini-3.5-flash-lite}
DAILY_USD=${DAILY_USD:-1}
NAME=codegraph
SA="$NAME-run@$PROJECT.iam.gserviceaccount.com"
IMAGE="$REGION-docker.pkg.dev/$PROJECT/$NAME/api:$(git rev-parse --short HEAD)"
cd "$(dirname "$0")/.."
export MSYS2_ARG_CONV_EXCL="httpGet" # Git Bash on Windows would turn /health into C:/Program Files/Git/health
g() { gcloud --project "$PROJECT" --quiet "$@"; }

g services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com aiplatform.googleapis.com
g artifacts repositories describe "$NAME" --location "$REGION" >/dev/null 2>&1 ||
  g artifacts repositories create "$NAME" --location "$REGION" --repository-format docker
if ! g iam service-accounts describe "$SA" >/dev/null 2>&1; then
  g iam service-accounts create "$NAME-run" --display-name "CodeGraph API"
  sleep 15 # a new account takes a moment to exist everywhere
fi
g projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$SA" --role roles/aiplatform.user --condition None >/dev/null
if ! g secrets describe "$NAME-api-keys" >/dev/null 2>&1; then
  g secrets create "$NAME-api-keys" --replication-policy automatic
fi
if ! g secrets versions describe latest --secret "$NAME-api-keys" >/dev/null 2>&1; then
  printf 'owner:%s' "$(openssl rand -hex 24)" | g secrets versions add "$NAME-api-keys" --data-file -
fi
g secrets add-iam-policy-binding "$NAME-api-keys" --member "serviceAccount:$SA" --role roles/secretmanager.secretAccessor >/dev/null

g builds submit . --config deploy/cloudbuild.yaml --substitutions "_IMAGE=$IMAGE"
g run deploy "$NAME" --image "$IMAGE" --region "$REGION" --service-account "$SA" --no-allow-unauthenticated \
  --port 8000 --cpu 1 --memory 1Gi --min-instances 0 --max-instances 1 --concurrency 20 --timeout 300 \
  --set-secrets "CODEGRAPH_API_KEYS=$NAME-api-keys:latest" \
  --set-env-vars "LLM_PROVIDER=vertex_adc,GOOGLE_CLOUD_PROJECT=$PROJECT,GOOGLE_CLOUD_LOCATION=global,CODEGRAPH_LLM=$MODEL,CODEGRAPH_DAILY_USD=$DAILY_USD" \
  --startup-probe "httpGet.path=/health,httpGet.port=8000,periodSeconds=5,failureThreshold=24,timeoutSeconds=4"
