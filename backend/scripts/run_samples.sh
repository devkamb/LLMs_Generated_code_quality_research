#!/bin/bash

echo "Generating documentation..."
cd docs
sphinx-apidoc -o . ../backend/src
make html
cd ..

echo "Logging in to HuggingFace Hub..."
git config --global credential.helper store
hf auth login --token "$HUGGING_FACE_ACCESS_TOKEN" --add-to-git-credential

echo "Authenticating with OpenAI..."
export OPENAI_API_KEY="$EITANS_OPENAI_API_KEY"

echo "Establishing connection with GCS..."
export GOOGLE_APPLICATION_CREDENTIALS="$(dirname "$0")/../gcs-key.json"

echo "Running application..."
python backend/src/core/main.py
