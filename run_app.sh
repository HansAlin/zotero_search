#!/bin/bash

# Path to the virtual environment
VENV_DIR="venv"

# Activate the venv if it exists (Linux/macOS or Windows)
if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
elif [ -f "$VENV_DIR/Scripts/activate" ]; then
    source "$VENV_DIR/Scripts/activate"
else
    echo "Warning: Virtual environment not found at $VENV_DIR — using current environment."
fi

streamlit run app.py --server.headless true --server.port 8502