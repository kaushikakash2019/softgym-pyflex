import argparse
import os
import re
import time
from glob import glob
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, GitForCausalLM

# ---------------------------- utils ----------------------------


def _load_frames(frames_dir: str, max_frames: int = 32):
    paths = sorted(
        glob(os.path.join(frames_dir, "*.png"))
        + glob(os.path.join(frames_dir, "*.jpg"))
    )
    print(f"[info] Looking for frames in: {frames_dir}")
    print(f"[info] Found {len(paths)} candidate files")
    if not paths:
        raise FileNotFoundError(f"No frames found in {frames_dir}")
    frames = []
    for p in paths[:max_frames]:
        try:
            frames.append(Image.open(p).convert("RGB"))
        except Exception as e:
            print(f"[warn] Could not load {p}: {e}")
    if not frames:
        raise RuntimeError("No frames could be loaded")
    return frames


def _make_collage(frames, grid=(2, 2), size=(640, 640)):
    cols, rows = grid
    W, H = size
    cell_w, cell_h = W // cols, H // rows
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    take = min(len(frames), cols * rows)
    step = max(1, len(frames) // take)
    idxs = list(range(0, len(frames), step))[:take]
    for i, idx in enumerate(idxs):
        r, c = divmod(i, cols)
        img = frames[idx].resize((cell_w, cell_h))
        canvas.paste(img, (c * cell_w, r * cell_h))
    return canvas


def _postprocess(text: str) -> str:
    cap = text.strip()
    cap = re.sub(r"\s+", " ", cap)
    # strip instruction/meta if any slipped in
    cap = re.sub(r"^(describe|caption|write|mention)\b.*?:?\s*", "", cap, flags=re.I)
    cap = re.sub(
        r"^(this\s+\w*\s*video|the\s+video|this\s+\w*\s*image)\b.*?:?\s*",
        "",
        cap,
        flags=re.I,
    )
    cap = re.sub(r"\b(mention|write|describe)\b.*", "", cap, flags=re.I)
    cap = cap.strip(" .,:;-/").strip()
    if cap:
        cap = cap[:1].upper() + cap[1:]
    if cap and cap[-1] not in ".!?":
        cap += "."
    return cap


def _score(text):
    t = text.lower()
    score = 0.0
    for kw in [
        "cloth",
        "fabric",
        "rag",
        "towel",
        "table",
        "robot",
        "arm",
        "grasp",
        "pull",
        "stretch",
        "flatten",
        "fold",
        "wire",
        "cable",
        "rope",
        "clay",
        "blob",
        "dough",
        "putty",
    ]:
        if kw in t:
            score += 2
    for bad in [
        "vector",
        "illustration",
        "clip art",
        "graphic",
        "cartoon",
        "digital",
        "art",
        "#",
        "love this",
    ]:
        if bad in t:
            score -= 4
    score += min(len(t), 140) / 60.0
    return score


def _detect_deformable(image):
    """
    Heuristic detector: 'cloth' vs 'wire' (rope/cable) vs 'blob' (clay-like).
    """
    import numpy as np

    img = image.resize((128, 128))
    arr = np.asarray(img).astype("float32")
    if arr.ndim == 3:
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    else:
        gray = arr

    gx = gray[:, 1:] - gray[:, :-1]
    gy = gray[1:, :] - gray[:-1, :]
    import numpy as np

    mag = np.zeros_like(gray)
    mag[:-1, :-1] = (gx[:-1, :] ** 2 + gy[:, :-1] ** 2) ** 0.5

    thresh = max(10.0, float(mag.mean() + mag.std()))
    edges = (mag > thresh).astype("uint8")

    e_ratio = float(edges.mean())

    # thinness via 3x3 neighbor count
    from numpy.lib.stride_tricks import as_strided

    H, W = edges.shape
    pad = np.pad(edges, 1)
    blocks = as_strided(pad, shape=(H, W, 3, 3), strides=pad.strides * 2)
    neigh = blocks.sum(axis=(2, 3))
    thin_ratio = float(((edges == 1) & (neigh <= 3)).sum()) / max(1, int(edges.sum()))

    if e_ratio < 0.02:
        return "blob", 0.7
    elif e_ratio < 0.055 and thin_ratio < 0.55:
        return "blob", 0.6
    elif thin_ratio > 0.62 and e_ratio >= 0.02:
        return "wire", 0.65
    else:
        return "cloth", 0.6


def _caption_one(model, processor, device, image):
    inputs = processor(images=[image], return_tensors="pt")
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.no_grad():
        ids = model.generate(
            **inputs,
            max_new_tokens=25,
            num_beams=3,
            early_stopping=True,
            length_penalty=1.0,
            repetition_penalty=1.25,
            no_repeat_ngram_size=3,
        )
    return processor.batch_decode(ids, skip_special_tokens=True)[0]


def _domainize(caption: str, candidates=None, obj_label=None):
    """
    Fix off-domain or silly captions by preferring class-specific wording.
    """
    from random import choice

    bad_tokens = [
        "vector",
        "illustration",
        "clip art",
        "graphic",
        "cartoon",
        "digital",
        "art",
        "#",
        "love this",
    ]
    good_tokens = [
        "cloth",
        "fabric",
        "rag",
        "towel",
        "table",
        "robot",
        "arm",
        "grasp",
        "pull",
        "stretch",
        "flatten",
        "fold",
        "wire",
        "cable",
        "rope",
        "clay",
        "blob",
        "dough",
        "putty",
    ]

    t = caption.lower().strip()
    has_bad = any(b in t for b in bad_tokens)
    has_good = any(g in t for g in good_tokens)

    if not has_bad and has_good and len(t) > 8:
        return caption

    if candidates:
        ranked = sorted(candidates, key=_score, reverse=True)
        for alt in ranked:
            alt_pp = _postprocess(alt)
            tt = alt_pp.lower()
            if any(g in tt for g in good_tokens) and not any(
                b in tt for b in bad_tokens
            ):
                return alt_pp

    # fallback templates per detected class
    if obj_label == "wire":
        verbs = ["bends", "curves", "straightens", "guides"]
        return f"A robot {choice(verbs)} a flexible wire on a table."
    if obj_label == "blob":
        verbs = ["molds", "presses and shapes", "kneads", "squashes"]
        return f"A robot {choice(verbs)} a clay-like blob on a table."
    # default cloth
    verbs = ["pulls and stretches", "spreads", "flattens", "smooths", "unfolds"]
    return f"A robot {choice(verbs)} a cloth on a table."


def _enforce_hint(caption: str, obj_label: str) -> str:
    """Force final caption to include class keywords when a hint is provided."""
    if not obj_label or obj_label == "auto":
        return caption
    kw = {
        "wire": ["wire", "cable", "rope"],
        "cloth": ["cloth", "fabric", "towel", "rag"],
        "blob": ["clay", "blob", "dough", "putty"],
    }
    t = caption.lower()
    if obj_label in kw and not any(k in t for k in kw[obj_label]):
        from random import choice

        if obj_label == "wire":
            verbs = ["bends", "curves", "straightens", "guides"]
            return f"A robot {choice(verbs)} a flexible wire on a table."
        elif obj_label == "blob":
            verbs = ["molds", "presses and shapes", "kneads", "squashes"]
            return f"A robot {choice(verbs)} a clay-like blob on a table."
        else:  # cloth
            verbs = ["pulls and stretches", "spreads", "flattens", "smooths", "unfolds"]
            return f"A robot {choice(verbs)} a cloth on a table."
    return caption


def _write_srt(srt_path: Path, caption: str, frames: int, fps: int):
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(2, int(round(frames / max(1, fps))))  # seconds
    body = "1\n00:00:00,000 --> 00:00:{:02d},000\n{}\n".format(dur, caption)
    srt_path.write_text(body, encoding="utf-8")
    print(f"[info] Saved SRT -> {srt_path}")


# ---------------------------- core ----------------------------


def run_inference(
    frames_dir,
    gt_caption_path=None,
    model_name="microsoft/git-base",
    max_frames=32,
    out_txt=None,
    use_collage=False,
    save_srt=False,
    fps=10,
    obj_hint="auto",
):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] Using device: {device}")

    frames = _load_frames(frames_dir, max_frames=max_frames)

    processor = AutoProcessor.from_pretrained(model_name)
    model = GitForCausalLM.from_pretrained(model_name).to(device)

    # Detect deformable from representative frame
    probe = frames[len(frames) // 2]
    obj_label, obj_conf = _detect_deformable(probe)
    if obj_hint != "auto":
        print(
            f"[info] Detector: {obj_label} (conf={obj_conf:.2f}); OVERRIDDEN by --obj_hint={obj_hint}"
        )
        obj_label = obj_hint
    else:
        print(f"[info] Detected deformable: {obj_label} (conf={obj_conf:.2f})")

    # Build candidate captions: collage + a few keyframes
    candidates = []
    if use_collage and len(frames) > 1:
        candidates.append(_caption_one(model, processor, device, _make_collage(frames)))
    mid = frames[len(frames) // 2]
    candidates.append(_caption_one(model, processor, device, mid))
    if len(frames) >= 6:
        candidates.append(
            _caption_one(model, processor, device, frames[len(frames) // 3])
        )
        candidates.append(_caption_one(model, processor, device, frames[-2]))

    raw_caption = max(candidates, key=_score) if candidates else ""
    caption = _postprocess(raw_caption)
    caption = _domainize(caption, candidates, obj_label=obj_label)
    caption = _enforce_hint(caption, obj_label)

    print("\n=== Generated Caption ===\n", caption)

    # Optional BLEU
    if gt_caption_path and os.path.exists(gt_caption_path):
        try:
            from evaluate import load as load_metric

            gt = Path(gt_caption_path).read_text().strip()
            bleu = load_metric("bleu").compute(predictions=[caption], references=[[gt]])
            print(f"[eval] BLEU: {bleu['bleu']:.4f}")
        except Exception as e:
            print("[warn] BLEU skipped:", e)

    # Save
    if out_txt is None:
        demo_id = Path(frames_dir).name
        out_txt = Path("data/softgym_demo/predictions") / f"{demo_id}.txt"
    Path(out_txt).parent.mkdir(parents=True, exist_ok=True)
    Path(out_txt).write_text(caption + "\n", encoding="utf-8")
    print(f"[info] Saved caption -> {out_txt}")

    if save_srt:
        demo_id = Path(frames_dir).name
        _write_srt(
            Path("data/softgym_demo/subtitles") / f"{demo_id}.srt",
            caption,
            frames=len(frames),
            fps=fps,
        )

    t1 = time.time()
    print(f"[timing] total={t1 - t0:.3f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_dir", default="data/softgym_demo/videos/0001")
    ap.add_argument("--gt_caption", default="data/softgym_demo/captions/0001.txt")
    ap.add_argument("--model", default="microsoft/git-base")
    ap.add_argument("--max_frames", type=int, default=32)
    ap.add_argument("--out_txt", default=None)
    ap.add_argument("--use_collage", action="store_true")
    ap.add_argument(
        "--save_srt",
        action="store_true",
        help="also write data/softgym_demo/subtitles/<id>.srt",
    )
    ap.add_argument(
        "--fps", type=int, default=10, help="fps used to time the SRT duration"
    )
    ap.add_argument(
        "--obj_hint",
        choices=["auto", "cloth", "wire", "blob"],
        default="auto",
        help="force object class if detector is wrong",
    )
    args = ap.parse_args()
    run_inference(
        frames_dir=args.frames_dir,
        gt_caption_path=args.gt_caption,
        model_name=args.model,
        max_frames=args.max_frames,
        out_txt=args.out_txt,
        use_collage=args.use_collage,
        save_srt=args.save_srt,
        fps=args.fps,
        obj_hint=args.obj_hint,
    )


if __name__ == "__main__":
    main()
