#!/bin/bash
# Quick activation script for the ML environment

cd "$(dirname "$0")/.."
source ml_env/bin/activate
echo "✓ ML environment activated"
echo "Python version: $(python --version)"
echo "Location: $(which python)"
