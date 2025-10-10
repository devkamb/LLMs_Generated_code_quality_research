#!/bin/bash

echo "Setting up Python virtual environment..."
pip3 install virtualenv
virtualenv -p python3.12 venv
source venv/bin/activate

echo "Installing backend dependencies..."
pip3 install -r research/requirements.txt

echo "Logging in to HuggingFace Hub..."
git config --global credential.helper store
hf auth login --token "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" --add-to-git-credential

echo "Authenticating with OpenAI..."
export OPENAI_API_KEY="***REMOVED_SECRET***"

echo "Establishing connection with GCS..."
export GOOGLE_APPLICATION_CREDENTIALS="research/google-cloud-key.json"

echo "Running application..."
python -m research.src.core.main
