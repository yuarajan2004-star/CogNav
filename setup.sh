#!/usr/bin/env bash
# ============================================================
# CogNav — Full Setup + Run Script (no sudo required)
# Run this once on Day 1. Then run individual modules daily.
# ============================================================

set -e  # exit on any error
echo "======================================"
echo "CogNav Setup Script"
echo "======================================"

# ── Check Python ──
python3 --version || { echo "ERROR: Python3 not found"; exit 1; }

# ── Install packages (no sudo) ──
echo ""
echo "[1/4] Installing Python packages..."
pip3 install --user \
    torch torchvision \
    numpy scipy matplotlib \
    scikit-learn \
    2>/dev/null || python3 -m pip install --user \
    torch torchvision numpy scipy matplotlib scikit-learn

# ── Add .local/bin to PATH if not already ──
if [[ ":$PATH:" != *":$HOME/.local/bin:"* ]]; then
    echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
    export PATH="$HOME/.local/bin:$PATH"
fi

# ── Create folder structure ──
echo ""
echo "[2/4] Creating project structure..."
mkdir -p src/perception src/mapping src/planning src/exploration src/evaluation docs

# Create __init__.py files so Python finds the modules
touch src/__init__.py
touch src/perception/__init__.py
touch src/mapping/__init__.py
touch src/planning/__init__.py
touch src/exploration/__init__.py
touch src/evaluation/__init__.py

# ── Git setup ──
echo ""
echo "[3/4] Initializing git..."
if [ ! -d ".git" ]; then
    git init
    git add .
    git commit -m "init: CogNav project scaffold"
fi

# ── Run verification ──
echo ""
echo "[4/4] Verifying imports..."
python3 -c "
import torch, numpy, scipy, matplotlib
print(f'  torch   : {torch.__version__}')
print(f'  numpy   : {numpy.__version__}')
print(f'  scipy   : {scipy.__version__}')
print(f'  matplotlib: {matplotlib.__version__}')
print('  All imports OK')
"

echo ""
echo "======================================"
echo "Setup complete. Daily run order:"
echo ""
echo "  Day 1-2:  python3 src/perception/evidential_net.py"
echo "  Day 3-4:  python3 src/mapping/gp_occupancy_map.py"
echo "  Day 5-6:  python3 src/planning/cvar_planner.py"
echo "  Day 7:    python3 src/pipeline_w1.py"
echo "  Day 8-9:  python3 src/exploration/active_explorer.py"
echo "  Day 12-13:python3 src/evaluation/benchmark.py"
echo ""
echo "All results saved to: docs/"
echo "======================================"
