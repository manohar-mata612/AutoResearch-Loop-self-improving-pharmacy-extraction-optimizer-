#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# AutoResearch Loop — Google Cloud Deployment
#
# Prerequisites:
#   1. Install gcloud CLI: https://cloud.google.com/sdk/docs/install
#   2. Login: gcloud auth login
#   3. Create project: gcloud projects create autoresearch-loop
#   4. Set project: gcloud config set project autoresearch-loop
#   5. Enable billing (required for Cloud Run)
#   6. Set your Gemini API key below
# ═══════════════════════════════════════════════════════════════

# ─── Configuration ──────────────────────────────────────────────
PROJECT_ID="revenue-intelligence-app"
REGION="us-central1"
SERVICE_NAME="autoresearch-dashboard"
SCHEDULER_JOB="nightly-autoresearch-loop"

# Your Gemini API Key (replace this)
GEMINI_API_KEY="AIzaSyBczCpG0BZwPp0yboWwA7cDJ_xCsTls0jU"

echo "═══════════════════════════════════════════════════"
echo "  AutoResearch Loop — Google Cloud Deployment"
echo "═══════════════════════════════════════════════════"

# ─── Step 1: Enable required APIs ───────────────────────────────
echo ""
echo "Step 1: Enabling APIs..."
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  cloudscheduler.googleapis.com \
  --project=$PROJECT_ID

# ─── Step 2: Build and deploy to Cloud Run ──────────────────────
echo ""
echo "Step 2: Building and deploying to Cloud Run..."
gcloud run deploy $SERVICE_NAME \
  --source . \
  --region $REGION \
  --platform managed \
  --allow-unauthenticated \
  --set-env-vars "GEMINI_API_KEY=$GEMINI_API_KEY" \
  --memory 512Mi \
  --timeout 3600 \
  --project $PROJECT_ID

# Get the service URL
SERVICE_URL=$(gcloud run services describe $SERVICE_NAME \
  --region $REGION \
  --format 'value(status.url)' \
  --project $PROJECT_ID)

echo ""
echo "✅ Dashboard deployed at: $SERVICE_URL"

# ─── Step 3: Create the nightly loop Cloud Run Job ──────────────
echo ""
echo "Step 3: Creating nightly loop job..."
gcloud run jobs create nightly-loop \
  --source . \
  --region $REGION \
  --set-env-vars "GEMINI_API_KEY=$GEMINI_API_KEY" \
  --memory 1Gi \
  --timeout 7200 \
  --max-retries 1 \
  --command "python" \
  --args "run.py,--max-iterations,30,--time-limit,7200" \
  --project $PROJECT_ID

# ─── Step 4: Schedule the nightly job ───────────────────────────
echo ""
echo "Step 4: Scheduling nightly run at midnight EST..."
gcloud scheduler jobs create http $SCHEDULER_JOB \
  --location $REGION \
  --schedule "0 5 * * *" \
  --uri "https://$REGION-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/$PROJECT_ID/jobs/nightly-loop:run" \
  --http-method POST \
  --oauth-service-account-email "${PROJECT_ID}@appspot.gserviceaccount.com" \
  --project $PROJECT_ID

echo ""
echo "═══════════════════════════════════════════════════"
echo "  ✅ Deployment Complete!"
echo ""
echo "  Dashboard:  $SERVICE_URL"
echo "  Schedule:   Every night at 12:00 AM EST (5:00 UTC)"
echo "  Job:        nightly-loop (Cloud Run Job)"
echo ""
echo "  Manual trigger:"
echo "    gcloud run jobs execute nightly-loop --region $REGION"
echo ""
echo "  View logs:"
echo "    gcloud run jobs executions list --job nightly-loop --region $REGION"
echo "═══════════════════════════════════════════════════"