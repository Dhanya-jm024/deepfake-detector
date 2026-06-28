# Deepfake Detector Deployment Guide

This guide details how to deploy the Deepfake Detector application to production using containerized deployment.

---

## 🚀 Option A: Google Cloud Run (Recommended)

Google Cloud Run is the best choice for this machine learning app. It automatically scales to zero when not in use (saving you money) and supports custom Docker containers out-of-the-box.

### 1. Install Google Cloud SDK
If you don't have it installed:
* **macOS** (using Homebrew):
  ```bash
  brew install --cask google-cloud-sdk
  ```
* Or download it from: [https://cloud.google.com/sdk/docs/install](https://cloud.google.com/sdk/docs/install)

### 2. Login and Set Project
Run the following commands in your terminal:
```bash
# Log in to Google Cloud
gcloud auth login

# Log in to Container Registry
gcloud auth configure-docker

# Set your active GCP project ID
gcloud config set project YOUR_GCP_PROJECT_ID
```

### 3. Build & Deploy (All-in-One Command)
Run this single command inside the project directory:
```bash
gcloud run deploy deepfake-detector \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 1
```
* **Why `--memory 2Gi`?** PyTorch models and OpenCV video frame sampling require memory. 2GB memory ensures the app runs quickly and stably during analysis.
* Once the command finishes, Google Cloud will provide a secure, public **`https://...` URL** that you can open and share!

---

## 🌐 Option B: Render.com (Easiest PaaS)

Render is a simple developer platform. It supports custom Docker deployments directly from a GitHub repository.

### 1. Push to GitHub
Initialize git (if not done already) and push the code to a GitHub repository:
```bash
git init
git add .
git commit -m "Initial commit for deployment"
# Create a repository on GitHub, then link and push:
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git branch -M main
git push -u origin main
```

### 2. Deploy on Render
1. Go to [https://render.com](https://render.com) and log in.
2. Click **New** > **Web Service**.
3. Connect your GitHub repository.
4. Set the following details:
   * **Language**: `Docker` (It will automatically detect `Dockerfile`)
   * **Instance Type**: `Starter` (or any tier with at least 1GB to 2GB RAM to support PyTorch)
5. Click **Deploy Web Service**.
6. Render will build the container and provide your public `https://...` link!
