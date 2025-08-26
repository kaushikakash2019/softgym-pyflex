#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "[1/6] Format"
black demo_bridge_inference.py collect_softgym_episode.py mock_env.py || true
isort demo_bridge_inference.py collect_softgym_episode.py mock_env.py || true

echo "[2/6] Remove caches/build junk"
rm -rf third_party/softgym/PyFlex/bindings/build/CMakeFiles || true
rm -f  third_party/softgym/PyFlex/bindings/build/CMakeCache.txt || true
find . -type d -name "__pycache__" -prune -exec rm -rf {} + || true
find . -type f -name "*.pyc" -delete || true

echo "[3/6] Ensure .gitignore"
cat > .gitignore <<'GI'
__pycache__/
*.pyc
.env
.venv
build/
dist/
outputs/
data/softgym_demo/videos/
data/softgym_demo/predictions/
data/softgym_demo/subtitles/
third_party/softgym/PyFlex/bindings/build/
third_party/softgym/Anaconda3-*.sh
submission_bundle.zip
RUN_SUMMARY.txt
DEMO_NOTES.md
GI

echo "[4/6] Recreate minimal docs"
cat > RUN_SUMMARY.txt << 'TXT'
Frames → Caption → SRT pipeline working for cloth / wire / blob.
See outputs/ and data/softgym_demo/* for artifacts.
TXT

cat > DEMO_NOTES.md << 'MD'
# Video → Caption (Deformable Objects) Demo
- **Simulator:** SoftGym (PyFlex) produces RGB frames at 10 FPS.
- **Captioner:** GIT (image captioner). We caption a 2×2 collage + keyframes.
- **Selection:** Rank multiple candidates with a keyword heuristic.
- **Multi-object:** Tiny pre-pass detector (cloth/wire/blob) + optional `--obj_hint` to force class.
- **Outputs:** `predictions/<id>.txt` and `subtitles/<id>.srt`. Subtitles can be burned into MP4s.
MD

echo "[5/6] Freeze deps for reproducibility"
pip freeze > requirements.txt

echo "[6/6] Build release zip"
zip -r submission_bundle.zip \
  README.md requirements.txt \
  demo_bridge_inference.py collect_softgym_episode.py mock_env.py run_random_demo.sh \
  PROJECT_DESCRIPTION.md WEEKLY_LOG.md WORKBOOK.md \
  third_party/softgym

echo "[done] → submission_bundle.zip"
