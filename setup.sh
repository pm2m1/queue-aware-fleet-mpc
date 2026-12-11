#!/bin/bash
# One-time setup on macOS or Linux. Run from the repo root:  bash setup.sh
# Creates .venv (Python 3.11), installs requirements.txt, downloads RL4AMOD at the pinned commit into
# third_party/RL4AMOD, writes env.sh, then runs scripts/check_setup.py.
set -e
cd "$(dirname "$0")"
RL4AMOD_COMMIT=76bea1bae350dd76eccad163051d9fed8f8817d3

# Apple Silicon: PuLP's bundled CBC solver (used by RL4AMOD's rebalancing LP) is an Intel binary -> needs Rosetta 2.
if [ "$(uname)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ] && ! arch -x86_64 /usr/bin/true 2>/dev/null; then
  echo "== installing Rosetta 2 (needed by the CBC solver on Apple Silicon; may ask for your Mac password) =="
  softwareupdate --install-rosetta --agree-to-license
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "== installing uv (Python/package manager) =="
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

if [ "$(uname)" = "Linux" ] && [ -z "$PYPI_TORCH" ]; then export UV_TORCH_BACKEND=cpu; fi   # Linux: CPU torch (avoids ~2.5 GB CUDA libs); PYPI_TORCH=1 to use plain PyPI
echo "== Python 3.11 virtual environment in .venv =="
[ -d .venv ] || uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt

if [ ! -d third_party/RL4AMOD/src ]; then
  echo "== RL4AMOD simulator at commit ${RL4AMOD_COMMIT:0:7} =="
  mkdir -p third_party/RL4AMOD && cd third_party/RL4AMOD
  git init -q && git remote add origin https://github.com/StanfordASL/RL4AMOD.git
  git fetch -q --depth 1 origin $RL4AMOD_COMMIT && git checkout -q FETCH_HEAD
  cd ../..
fi

cat > env.sh <<EOS
# source this in every new terminal:  source env.sh
source "$PWD/.venv/bin/activate"
export RL4AMOD_DIR="$PWD/third_party/RL4AMOD"
EOS

source env.sh
python -W ignore scripts/check_setup.py "$@"
