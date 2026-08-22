"""Dataset integrity check + manifest builder.

Run this before any training/eval run. It fails loudly on the defects that
previously slipped through silently: zero-byte downloads, the same clip filed
under two ragas, and videos whose description never got joined.

    python src/validate_dataset.py                 # audit only
    python src/validate_dataset.py --write work    # audit, then write manifest
"""
import argparse, csv, hashlib, json, os, subprocess, sys

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def video_files(raga_dir):
    return sorted(f for f in os.listdir(raga_dir) if f.lower().endswith(VIDEO_EXTS))


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def probe_duration(path):
    """Seconds, or None if ffprobe cannot decode the file."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=30,
        )
        return float(out.stdout.strip())
    except (ValueError, subprocess.SubprocessError):
        return None


def audit(video_root, descriptions_json, deep=False):
    errors, warnings, rows = [], [], []

    descs = json.load(open(descriptions_json, encoding="utf-8"))
    by_raga = {e["raga"]: e["songs"] for e in descs["ragas"]}

    ragas = sorted(d for d in os.listdir(video_root)
                   if os.path.isdir(os.path.join(video_root, d))
                   and not d.startswith("."))

    seen_hashes = {}
    for raga in ragas:
        raga_dir = os.path.join(video_root, raga)
        files = video_files(raga_dir)

        if raga not in by_raga:
            errors.append(f"[{raga}] no entry in {os.path.basename(descriptions_json)}")
            continue

        songs = by_raga[raga]
        described = {}
        for s in songs:
            if "file" not in s:
                errors.append(f"[{raga}] song {s['title']!r} has no 'file' field")
                continue
            if s["file"] in described:
                errors.append(f"[{raga}] two descriptions claim {s['file']!r}")
            described[s["file"]] = s

        for fname in files:
            path = os.path.join(raga_dir, fname)

            if os.path.getsize(path) == 0:
                errors.append(f"[{raga}] zero-byte file: {fname}")
                continue

            digest = md5(path)
            if digest in seen_hashes:
                errors.append(
                    f"[{raga}] {fname!r} is byte-identical to "
                    f"{seen_hashes[digest]!r} -- same clip, two labels")
                continue
            seen_hashes[digest] = f"{raga}/{fname}"

            if fname not in described:
                errors.append(f"[{raga}] no description joins to: {fname}")
                continue

            if deep and probe_duration(path) is None:
                errors.append(f"[{raga}] undecodable video: {fname}")
                continue

            rows.append({"video_path": os.path.join(video_root, raga, fname),
                         "raga": raga})

        for fname in described:
            if fname not in files:
                errors.append(f"[{raga}] description points at missing file: {fname}")

        if len(files) < 10:
            warnings.append(f"[{raga}] only {len(files)} videos (expected 10)")

    return rows, errors, warnings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-root", default="dataset/Raga")
    ap.add_argument("--descriptions", default="dataset/Raga/descriptions.json")
    ap.add_argument("--write", metavar="WORK_DIR",
                    help="write video_manifest.csv into this directory")
    ap.add_argument("--deep", action="store_true",
                    help="also ffprobe every file (slow, catches truncation)")
    args = ap.parse_args()

    rows, errors, warnings = audit(args.video_root, args.descriptions, args.deep)

    for w in warnings:
        print(f"WARN  {w}")
    for e in errors:
        print(f"ERROR {e}")

    from collections import Counter
    counts = Counter(r["raga"] for r in rows)
    print(f"\n{len(rows)} usable videos across {len(counts)} ragas")
    for raga, n in sorted(counts.items()):
        print(f"  {raga:<18} {n}")

    if errors:
        print(f"\nFAILED: {len(errors)} error(s). Manifest not written.")
        return 1

    if args.write:
        os.makedirs(args.write, exist_ok=True)
        path = os.path.join(args.write, "video_manifest.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["video_path", "raga"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {path}")

    print("\nPASSED: dataset is clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
