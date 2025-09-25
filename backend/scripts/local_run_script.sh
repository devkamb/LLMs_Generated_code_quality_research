#!/bin/bash

echo "Setting up Python virtual environment..."
pip3 install virtualenv
virtualenv -p python3.12 venv
source venv/bin/activate

echo "Installing backend dependencies..."
pip3 install -r backend/requirements.txt

echo "Generating documentation..."
cd docs
sphinx-apidoc -o . ../backend/src
make html
cd ..

echo "Logging in to HuggingFace Hub..."
git config --global credential.helper store
hf auth login --token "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" --add-to-git-credential

echo "Authenticating with OpenAI..."
export OPENAI_API_KEY="***REMOVED_SECRET***"

echo "Establishing connection with GCS..."
export GOOGLE_APPLICATION_CREDENTIALS="backend/gcs-key.json"

echo "Running application..."
python backend/src/core/main.py
