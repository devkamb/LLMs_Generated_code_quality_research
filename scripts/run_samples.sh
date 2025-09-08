#!/bin/bash

# login into huggingface hub
hf auth login --token "$HUGGING_FACE_ACCESS_TOKEN" --add-to-git-credential

python ../src/main.py
