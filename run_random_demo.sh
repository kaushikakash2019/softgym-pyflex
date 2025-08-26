#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VIDS="$ROOT/data/softgym_demo/videos"
CAPS="$ROOT/data/softgym_demo/captions"
PREDS="$ROOT/data/softgym_demo/predictions"
SUBS="$ROOT/data/softgym_demo/subtitles"
FPS="${FPS:-10}"

# Usage: ./run_random_demo.sh [auto|cloth|wire|blob|random]
HINT="${1:-auto}"

# Pick a random episode folder (e.g., 200, 400, 500)
mapfile -t CANDS < <(find "$VIDS" -maxdepth 1 -mindepth 1 -type d -printf "%f\n" | sort)
[[ ${#CANDS[@]} -gt 0 ]] || { echo "[err] No episodes in $VIDS"; exit 1; }
ID="${CANDS[$((RANDOM % ${#CANDS[@]}))]}"

# If hint is 'random', sample from {auto,cloth,wire,blob}
if [[ "$HINT" == "random" ]]; then
  H=(auto cloth wire blob)
  HINT="${H[$((RANDOM % ${#H[@]}))]}"
fi

# Prefer existing GT; otherwise synthesize based on hint
GT="$CAPS/$ID.txt"
mkdir -p "$CAPS" "$PREDS" "$SUBS"
if [[ ! -f "$GT" ]]; then
  case "$HINT" in
    wire)  echo "A robot bends a flexible wire on a table." > "$GT" ;;
    blob)  echo "A robot molds a clay-like blob on a table." > "$GT" ;;
    *)     echo "A robot spreads a cloth on a table." > "$GT" ;;
  esac
fi

# Unique output names so we don't overwrite previous runs
OUT_TXT="$PREDS/${ID}_${HINT}.txt"
TMP_SRT="$SUBS/${ID}.srt"               # script writes fixed name
OUT_SRT="$SUBS/${ID}_${HINT}.srt"       # we’ll rename to this

echo "[run] id=$ID  hint=$HINT"
python "$ROOT/demo_bridge_inference.py" \
  --frames_dir "$VIDS/$ID" \
  --gt_caption "$GT" \
  --use_collage --save_srt --fps "$FPS" \
  --obj_hint "$HINT" \
  --out_txt "$OUT_TXT"

# Rename the generated SRT to keep per-hint copies
if [[ -f "$TMP_SRT" ]]; then
  mv -f "$TMP_SRT" "$OUT_SRT"
fi

echo "[ok] wrote:"
echo "  $OUT_TXT"
echo "  $OUT_SRT"
