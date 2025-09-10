#!/bin/bash

# login to huggingface hub
hf auth login --token "$HUGGING_FACE_ACCESS_TOKEN" --add-to-git-credential
# authenticate with OpenAI
export OPENAI_API_KEY="$EITANS_OPENAI_API_KEY"
python src/main.py
