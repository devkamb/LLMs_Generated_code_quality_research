# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import os
import sys
sys.path.insert(0, os.path.abspath("../research/src"))  

project = 'Fall 2025 Iowa State University Team 12 COMS 4020 Project Documentation'
copyright = '2025, Eitan Tuchin, Liban Ahmed, Vennela Reddy Singireddy, Prashanth Kambalapally, Tirmidi Mohamed'
author = 'Eitan Tuchin, Liban Ahmed, Vennela Reddy Singireddy, Prashanth Kambalapally, Tirmidi Mohamed'
release = '1.0.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",      
    "sphinx.ext.todo",     
    "sphinx.ext.viewcode",   
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']


autodoc_mock_imports = [
    "numpy",
    "pandas",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "pyarrow",
    "tensorflow",
    "flask",
    "requests",
    "torch",
    "huggingface_hub[cli]",
    "jax",
    "jaxlib",
    "openai",
    "torchvision",
    "torchaudio",
    "mxnet",
    "radon",
    "psutil",
    "scipy",
    "google-genai",
    "google-cloud-storage",
    "backend",
    "google.cloud",
]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_rtd_theme"
html_static_path = ['_static']
