#!/usr/bin/env bash
# Install the local Hunyuan3D-2 mini pipeline into an existing ComfyUI.
# Usage:
#   ./install.sh                 # install (COMFYUI_PATH, default ~/ComfyUI)
#   COMFYUI_PATH=/path ./install.sh
#   ./install.sh --check         # verify an existing installation, change nothing
set -euo pipefail

COMFYUI_PATH="${COMFYUI_PATH:-$HOME/ComfyUI}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WRAPPER_DIR="$COMFYUI_PATH/custom_nodes/ComfyUI-Hunyuan3DWrapper"
PREP_DIR="$COMFYUI_PATH/custom_nodes/hy3d-prep"
WRAPPER_REPO="https://github.com/kijai/ComfyUI-Hunyuan3DWrapper"
WRAPPER_COMMIT="2609efa38f6a98292476f714839b7c1e5f9b699a"
PATCH="$HERE/patches/hunyuan3d-mini-latents.patch"
CHECK=0
[[ "${1:-}" == "--check" ]] && CHECK=1

say() { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m!! %s\033[0m\n' "$*"; }
ok() { printf '\033[1;32m   ok: %s\033[0m\n' "$*"; }
die() { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# ---------- prerequisites ----------
say "ComfyUI at $COMFYUI_PATH"
[[ -f "$COMFYUI_PATH/main.py" ]] || die "ComfyUI not found at $COMFYUI_PATH. Set COMFYUI_PATH=/path/to/ComfyUI"

PY="$COMFYUI_PATH/venv/bin/python"
[[ -x "$PY" ]] || PY="$COMFYUI_PATH/.venv/bin/python"
[[ -x "$PY" ]] || PY="$(command -v python3 || true)"
[[ -n "$PY" ]] || die "No python found (expected \$COMFYUI_PATH/venv/bin/python)"
ok "python: $PY ($("$PY" -c 'import sys; print(sys.version.split()[0])'))"

command -v git >/dev/null || die "git is required"

# ---------- wrapper ----------
say "Hunyuan3D wrapper (kijai/ComfyUI-Hunyuan3DWrapper @ ${WRAPPER_COMMIT:0:7})"
if [[ -d "$WRAPPER_DIR/.git" ]]; then
  CUR="$(git -C "$WRAPPER_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
  if [[ "$CUR" != "$WRAPPER_COMMIT" ]]; then
    warn "installed commit is ${CUR:0:7}, expected ${WRAPPER_COMMIT:0:7} (upstream may still work)"
  else
    ok "commit matches"
  fi
elif [[ -d "$WRAPPER_DIR" ]]; then
  warn "directory exists but is not a git checkout; leaving it as is"
else
  [[ $CHECK -eq 1 ]] && die "wrapper not installed"
  git clone "$WRAPPER_REPO" "$WRAPPER_DIR"
  git -C "$WRAPPER_DIR" checkout "$WRAPPER_COMMIT"
fi

# ---------- patch ----------
say "Patch: mini model latent count (512 vs hardcoded 3072)"
if git -C "$WRAPPER_DIR" apply --reverse --check "$PATCH" 2>/dev/null; then
  ok "already applied"
elif git -C "$WRAPPER_DIR" apply --check "$PATCH" 2>/dev/null; then
  [[ $CHECK -eq 1 ]] && die "patch not applied (run ./install.sh)"
  git -C "$WRAPPER_DIR" apply "$PATCH"
  ok "applied"
else
  die "patch does not apply — the wrapper checkout differs from the pinned commit"
fi

if [[ $CHECK -eq 0 ]]; then
  say "Python dependencies"
  "$PY" -m pip install -q -r "$WRAPPER_DIR/requirements.txt"
  "$PY" -m pip install -q rembg onnxruntime sentencepiece
  ok "wrapper deps + rembg/onnxruntime/sentencepiece"
fi

# ---------- custom nodes ----------
say "Custom node pack: hy3d-prep"
if [[ $CHECK -eq 1 ]]; then
  if [[ -f "$PREP_DIR/src/nodes.py" ]]; then ok "installed"; else warn "missing: run ./install.sh"; fi
else
  mkdir -p "$COMFYUI_PATH/custom_nodes"
  if command -v rsync >/dev/null; then
    rsync -a --delete --exclude __pycache__ --exclude '*.pyc' "$HERE/nodes/hy3d-prep/" "$PREP_DIR/"
  else
    rm -rf "$PREP_DIR"
    mkdir -p "$PREP_DIR"
    cp -R "$HERE/nodes/hy3d-prep/." "$PREP_DIR/"
    find "$PREP_DIR" -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
  fi
  ok "copied to $PREP_DIR"
fi

# ---------- models ----------
say "Models"
dl() { # url target label
  local url="$1" target="$2" label="$3"
  mkdir -p "$(dirname "$target")"
  if [[ -s "$target" ]]; then
    ok "$label present ($(du -h "$target" | cut -f1))"
    return
  fi
  [[ $CHECK -eq 1 ]] && { warn "$label missing: $target"; return; }
  echo "   downloading $label (~$( [[ $label == *mini* ]] && echo 3.8G || echo 6.9G )), this can take a while..."
  curl -L --fail --progress-bar -C - -o "$target.part" "$url"
  mv "$target.part" "$target"
  ok "$label downloaded"
}
dl "https://huggingface.co/tencent/Hunyuan3D-2mini/resolve/main/hunyuan3d-dit-v2-mini/model.fp16.safetensors" \
   "$COMFYUI_PATH/models/diffusion_models/hunyuan3d-dit-v2-mini-fp16.safetensors" "Hunyuan3D-2mini (3.8G)"
dl "https://huggingface.co/Lykon/dreamshaper-xl-lightning/resolve/main/DreamShaperXL_Lightning-SFW.safetensors" \
   "$COMFYUI_PATH/models/checkpoints/DreamShaperXL_Lightning-SFW.safetensors" "DreamShaperXL Lightning (6.9G)"

say "Model checksums"
if [[ -f "$HERE/models.json" ]]; then
  "$PY" - "$HERE/models.json" "$COMFYUI_PATH" <<'PY'
import hashlib, json, os, sys
spec = json.load(open(sys.argv[1]))
root = sys.argv[2]
for name, s in spec.items():
    path = os.path.join(root, s["target"])
    if not os.path.exists(path):
        print(f"   missing: {name}")
        continue
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    print(f"   {name}: {'OK' if h.hexdigest() == s['sha256'] else 'MISMATCH'}")
PY
fi

# ---------- workflow ----------
say "Workflow"
WF_DIR="$COMFYUI_PATH/user/default/workflows"
mkdir -p "$WF_DIR"
if [[ $CHECK -eq 0 ]]; then
  cp "$HERE/workflows/Hy3D_Unified.json" "$WF_DIR/Hy3D_Unified.json"
fi
if [[ -f "$WF_DIR/Hy3D_Unified.json" ]]; then
  ok "Hy3D_Unified.json in the workflow library"
else
  warn "workflow not installed"
fi

# ---------- summary ----------
say "Done"
cat <<EOF
Next:
  1. Restart ComfyUI.
  2. Open http://127.0.0.1:8188 -> Workflows -> Hy3D_Unified
  3. Type a prompt (RU or EN) in "2 · ПРОМПТ (RU/EN)" node -> Cmd/Ctrl+Enter.

First run downloads two small models automatically:
  - rembg u2net (background removal), ~176 MB
  - Helsinki-NLP/opus-mt-ru-en (RU->EN prompt translation), ~300 MB
EOF