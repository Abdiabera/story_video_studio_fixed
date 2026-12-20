"""Face lock with DeepFace.

1. Reads each reference photo: is there a face? apparent age / gender (helps the Director when the LLM
   can't see images) and a face embedding (the person's "face fingerprint").
2. After every rendered clip, samples a few frames and compares the faces in them with the fingerprint.
   If the person drifted (looks like someone else), the clip is rendered again, and the best try is kept.
3. Before a scene continues from the previous clip's last frame, checks that frame too; if the face has
   drifted, the scene restarts from the original photo instead, so errors don't pile up over 2 minutes.
"""
import os, shutil, tempfile
from pathlib import Path
import video_utils as V

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # quiet TensorFlow

# Cosine-distance thresholds from DeepFace (used if DeepFace's own table can't be read).
_THRESH = {"VGG-Face": 0.68, "Facenet": 0.40, "Facenet512": 0.30, "ArcFace": 0.68, "SFace": 0.593,
           "GhostFaceNet": 0.65, "OpenFace": 0.10, "Dlib": 0.07}
MODELS = ["ArcFace", "Facenet512", "VGG-Face", "SFace"]
DETECTORS = ["retinaface", "mtcnn", "opencv"]

_DF, _REF = None, {}


def _df():
    """Import DeepFace lazily. TensorFlow is kept on the CPU by default so it doesn't take the GPU's
    memory away from ComfyUI (set FACE_ON_GPU=1 in .env to let it use the GPU)."""
    global _DF
    if _DF is None:
        if not os.getenv("FACE_ON_GPU"):
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        try:
            from deepface import DeepFace
        except ImportError as e:
            raise RuntimeError("Face lock needs DeepFace. Run `python -m pip install deepface tf-keras` "
                               "(Python 3.10-3.12), or untick 'Face lock'.") from e
        _DF = DeepFace
    return _DF


def available() -> bool:
    try:
        _df()
        return True
    except Exception:
        return False


def threshold(model: str) -> float:
    try:
        from deepface.modules.verification import find_threshold
        return float(find_threshold(model, "cosine"))
    except Exception:
        return _THRESH.get(model, 0.68)


def _cos(a, b) -> float:
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(1 - a.dot(b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _area(r) -> int:
    fa = r.get("facial_area") or r.get("region") or {}
    return int(fa.get("w", 0)) * int(fa.get("h", 0))


def faces(img, cfg) -> list:
    """Every real face in an image (DeepFace marks 'no face found' with confidence 0)."""
    reps = _df().represent(img_path=str(img), model_name=cfg.face_model, detector_backend=cfg.face_detector,
                           enforce_detection=False, align=True)
    return [r for r in reps if (r.get("face_confidence") or 0) > 0]


def profile(img, cfg) -> dict:
    """{'faces': n, 'age': int, 'gender': 'man'|'woman'} for a reference photo."""
    fs = faces(img, cfg)
    out = {"faces": len(fs)}
    if fs:
        try:
            a = _df().analyze(img_path=str(img), actions=("age", "gender"), detector_backend=cfg.face_detector,
                              enforce_detection=False, silent=True)
            a = max(a, key=_area)
            out.update(age=int(round(a["age"])), gender=str(a.get("dominant_gender", "")).lower())
        except Exception:
            pass
    return out


def describe(p: dict) -> str:
    if not p.get("faces"):
        return ""
    bits = [f"apparent age about {p['age']}" if "age" in p else "", p.get("gender", "")]
    return "Face reference: " + ", ".join(b for b in bits if b) if any(bits) else ""


def reference(img, cfg):
    """Face fingerprint of the largest face in a photo (cached), or None if it has no face."""
    key = (str(img), cfg.face_model, cfg.face_detector)
    if key not in _REF:
        fs = faces(img, cfg)
        _REF[key] = max(fs, key=_area)["embedding"] if fs else None
    return _REF[key]


def distance(img, ref, cfg):
    """Distance from the closest face in img to the reference (lower = more alike); None if no face."""
    fs = faces(img, cfg)
    return min(_cos(f["embedding"], ref) for f in fs) if fs else None


def drifted(img, ref, cfg) -> bool:
    """True only when a face is visible AND it no longer matches (a turned-away head is not drift)."""
    d = distance(img, ref, cfg)
    return d is not None and d > threshold(cfg.face_model)


def check_clip(clip, ref, cfg, secs, samples=3) -> dict:
    """Sample frames across the clip and count how many show the right person."""
    tmp = Path(tempfile.mkdtemp(prefix="facecheck_"))
    th, dists = threshold(cfg.face_model), []
    try:
        for i in range(samples):
            frame = V.frame_at(clip, secs * (i + 0.5) / samples, tmp / f"f{i}.png")
            dists.append(distance(frame, ref, cfg))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    hits = sum(1 for d in dists if d is not None and d <= th)
    seen = [d for d in dists if d is not None]
    match = hits / samples
    return {"hits": hits, "n": samples, "match": match, "dist": min(seen) if seen else None,
            "ok": match >= cfg.face_min_match}


def rank(check):
    """Sort key for picking the best try: more matching frames first, then the closer face."""
    if check is None:
        return (1.0, 0.0)
    return (check["match"], -(check["dist"] if check["dist"] is not None else 9.0))


def summary(check) -> str:
    if check is None:
        return ""
    d = f", distance {check['dist']:.2f}" if check["dist"] is not None else ", no face seen"
    return f" 🧑 face {check['hits']}/{check['n']}{d}" + ("" if check["ok"] else " ⚠️ best try still drifts")
