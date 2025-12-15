#!/bin/bash

pip install sphinx sphinx-autobuild sphinx-rtd-theme
cd sphinx
sphinx-apidoc -o . ../research/src
make html
cd ..

echo "Documentation generated in sphinx/_build/html"


