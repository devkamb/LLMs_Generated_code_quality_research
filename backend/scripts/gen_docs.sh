#!/bin/bash

pip install sphinx sphinx-autobuild sphinx-rtd-theme
cd docs
sphinx-apidoc -o . ../backend/src
make html
cd ..

echo "Documentation generated in docs/_build/html"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/../.. && pwd)"
INDEX_HTML="$PROJECT_ROOT/docs/_build/html/index.html"
FILE_URL="file://$INDEX_HTML"

echo
echo "API documentation is ready."
echo "Local path: $INDEX_HTML"
echo "File URL : $FILE_URL"
echo
echo "To view it:"
echo "  macOS: open \"$INDEX_HTML\""
echo "  Linux: xdg-open \"$INDEX_HTML\"  (or copy the File URL into your browser)"
echo
echo "If the path differs, ensure the docs build completed successfully."

