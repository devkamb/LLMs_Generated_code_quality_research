#!/bin/bash

pip install sphinx sphinx-autobuild sphinx-rtd-theme
cd docs
sphinx-apidoc -o . ../backend/src
make html
cd ..

echo "Documentation generated in docs/_build/html"


