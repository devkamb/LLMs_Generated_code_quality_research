#!/bin/bash

# login to huggingface hub
git config --global credential.helper store
hf auth login --token "$HUGGING_FACE_ACCESS_TOKEN" --add-to-git-credential
# authenticate with OpenAI
export OPENAI_API_KEY="$EITANS_OPENAI_API_KEY"
# establish connection with GCS
export GOOGLE_APPLICATION_CREDENTIALS="$(dirname "$0")/../gcs-key.json"
python backend/src/main.py
