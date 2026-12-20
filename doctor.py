"""Story Video Studio doctor: finds which part is broken or too slow.

    python doctor.py            quick checks (~30 s)
    python doctor.py --render   also renders ONE short real clip in ComfyUI and estimates the full film time

Run it in the same terminal / venv you use for `python app.py`, from the project folder.
"""
import json, os, platform, shutil, subprocess, sys, tempfile, time
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0, str(Path(__file__).resolve().parent))
OK, WARN, BAD = "✅", "⚠️ ", "❌"
problems = []


def say(mark, msg, fix=""):
    print(f"{mark} {msg}")
    if fix:
        print(f"     → {fix}")
    if mark != OK:
        problems.append((mark, msg, fix))


def section(t):
    print(f"\n── {t} " + "─" * max(0, 60 - len(t)))


# ─── Python & packages ───
section("Python & packages")
v = sys.version_info
say(OK if (3, 10) <= v[:2] <= (3, 12) else WARN, f"Python {platform.python_version()} ({sys.executable})",
    "" if (3, 10) <= v[:2] <= (3, 12) else "DeepFace/TensorFlow need Python 3.10-3.12. Make a venv with 3.11/3.12.")
if sys.prefix == sys.base_prefix:
    say(WARN, "Not running inside a virtual environment",
        "If you installed requirements in .venv, activate it first (.venv\\Scripts\\activate), then rerun.")
for mod, pipname in [("gradio", "gradio"), ("dotenv", "python-dotenv"), ("requests", "requests"), ("pandas", "pandas"),
                     ("edge_tts", "edge-tts")]:
    try:
        __import__(mod)
        say(OK, f"{pipname} installed")
    except Exception as e:
        say(BAD, f"{pipname} not importable: {e}", f"python -m pip install {pipname}")

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass
env = os.getenv
try:
    import requests
except ImportError:
    print("❌ 'requests' is missing, so nothing else can be checked → python -m pip install -r requirements.txt")
    sys.exit(1)

# ─── FFmpeg ───
section("FFmpeg")
try:
    import static_ffmpeg; static_ffmpeg.add_paths()
except Exception:
    pass
ff = shutil.which("ffmpeg")
if ff:
    ver = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    say(OK, f"{ver[:60]}  ({ff})")
else:
    say(BAD, "FFmpeg not found on PATH", "winget install ffmpeg  (then open a NEW terminal)")

# ─── Settings that decide what you get ───
section("Your settings (.env)")
gen = env("GENERATOR", "comfyui")
print(f"   GENERATOR={gen}  HD_PRESET={env('HD_PRESET', '720p HD')}  OLLAMA_MODEL={env('OLLAMA_MODEL', 'llama3.2-vision')}"
      f"  FACE_LOCK={env('FACE_LOCK', '1')}  LIPSYNC={env('LIPSYNC', 'voiceover')}")
print("   NOTE: 'FFmpeg Test Mode' only zooms slowly into your photo — it never makes real motion.")
print("         Real photo-to-video needs ComfyUI (local GPU) or Fal.ai / Replicate (cloud).")

# ─── Ollama ───
section("Ollama (Director)")
ourl, omodel = env("OLLAMA_URL", "http://localhost:11434").rstrip("/"), env("OLLAMA_MODEL", "llama3.2-vision")
try:
    tags = [m["name"] for m in requests.get(f"{ourl}/api/tags", timeout=5).json().get("models", [])]
    say(OK, f"Ollama running, models: {', '.join(tags) or 'none'}")
    if not any(t == omodel or t.split(":")[0] == omodel.split(":")[0] and ":" not in omodel for t in tags):
        say(BAD, f"Model '{omodel}' is not installed", f"ollama pull {omodel}   (or type an installed name in the app)")
    else:
        try:
            caps = requests.post(f"{ourl}/api/show", json={"model": omodel}, timeout=20).json().get("capabilities", [])
            if caps and "vision" not in caps:
                say(WARN, f"'{omodel}' can't see images (capabilities: {caps})",
                    "ollama pull llama3.2-vision, then set OLLAMA_MODEL=llama3.2-vision")
        except Exception:
            pass
        t = time.time()
        r = requests.post(f"{ourl}/api/generate", json={"model": omodel, "prompt": "Reply with OK.", "stream": False,
                                                        "keep_alive": 0}, timeout=600)
        dt = time.time() - t
        say(OK if dt < 60 else WARN, f"Ollama answered in {dt:.0f}s",
            "" if dt < 60 else "Very slow: the model may be running on the CPU. The storyboard step will take minutes.")
except requests.RequestException:
    say(BAD if env("DIRECTOR", "ollama") == "ollama" else WARN, f"Ollama not reachable at {ourl}",
        "Start the Ollama app (or `ollama serve`), or pick OpenAI/Gemini as Director in the app.")

# ─── Voice ───
section("Voice (edge-tts)")
try:
    import asyncio, edge_tts
    out = Path(tempfile.mkdtemp()) / "v.mp3"
    t = time.time()
    asyncio.run(edge_tts.Communicate("Testing one two three.", "en-US-ChristopherNeural").save(str(out)))
    say(OK if out.stat().st_size > 1000 else BAD, f"edge-tts made speech in {time.time() - t:.1f}s")
except Exception as e:
    say(WARN, f"edge-tts failed: {str(e)[:150]}", "Needs internet. Offline? Choose 'Windows built-in voices'.")

# ─── DeepFace ───
section("Face lock (DeepFace)")
if env("FACE_LOCK", "1").lower() in ("0", "false", "no", "off"):
    print("   Face lock is off in .env — skipped.")
else:
    t = time.time()
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        if not env("FACE_ON_GPU"):
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        from deepface import DeepFace  # noqa
        say(OK, f"DeepFace imports in {time.time() - t:.0f}s")
        home = Path(env("DEEPFACE_HOME", str(Path.home()))) / ".deepface" / "weights"
        have = sorted(p.name for p in home.glob("*")) if home.exists() else []
        say(OK if have else WARN, f"DeepFace model files: {', '.join(have) or 'none yet'}",
            "" if have else "First run downloads ~300 MB (ArcFace + RetinaFace) — the first scenes look 'stuck' while it does.")
    except Exception as e:
        say(BAD, f"DeepFace not usable: {str(e)[:200]}", "python -m pip install deepface tf-keras  (Python 3.10-3.12), "
                                                         "or untick 'Face lock' / set FACE_LOCK=0")

# ─── ComfyUI ───
section("ComfyUI (local photo-to-video)")
curl = env("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
wf_path = Path(env("COMFY_WORKFLOW", "workflows/ltxv_i2v_api.json"))
comfy_ok, comfy_bad = False, False
try:
    stats = requests.get(f"{curl}/system_stats", timeout=5).json()
    comfy_ok = True
    for d in stats.get("devices", []):
        vram = d.get("vram_total", 0) / 2**30
        is_cpu = d.get("type") == "cpu"
        say(BAD if is_cpu else (WARN if vram < 10 else OK), f"ComfyUI device: {d.get('name')}  ({vram:.1f} GB VRAM)",
            "ComfyUI is on the CPU: AI video will take hours. Install the NVIDIA (CUDA) build of ComfyUI, or use Fal.ai."
            if is_cpu else "Under 10 GB: use AI render size 768x448 and 20 steps (Draft or 720p)." if vram < 10 else "")
    q = requests.get(f"{curl}/queue", timeout=5).json()
    nq = len(q.get("queue_running", [])) + len(q.get("queue_pending", []))
    say(OK if nq == 0 else WARN, f"ComfyUI queue: {nq} job(s)",
        "" if nq == 0 else "Old jobs are still queued/running — your scenes wait behind them. "
                           "In ComfyUI open the Queue and clear it, or restart ComfyUI.")
except requests.RequestException:
    say(BAD if gen == "comfyui" else WARN, f"ComfyUI not reachable at {curl}",
        "Start ComfyUI and wait until its page opens. Desktop app usually uses port 8000 → COMFY_URL=http://127.0.0.1:8000")

if not wf_path.exists():
    say(BAD, f"Workflow file missing: {wf_path}", "Put ltxv_i2v_api.json in a 'workflows' folder next to app.py.")
elif comfy_ok:
    wf = json.loads(wf_path.read_text())
    info = requests.get(f"{curl}/object_info", timeout=60).json()
    missing = sorted({n["class_type"] for n in wf.values() if n["class_type"] not in info})
    comfy_bad |= bool(missing)
    say(BAD if missing else OK, "Workflow nodes: " + (f"MISSING {', '.join(missing)}" if missing else "all available"),
        "Update ComfyUI (LTXV nodes are built in to recent versions): Manager → Update ComfyUI, then restart." if missing else "")
    for node, key in (("CheckpointLoaderSimple", "ckpt_name"), ("CLIPLoader", "clip_name")):
        try:
            have = info[node]["input"]["required"][key][0]
        except Exception:
            continue
        for n in wf.values():
            want = n.get("inputs", {}).get(key) if n.get("class_type") == node else None
            if want:
                comfy_bad |= want not in have
                folder = "models/checkpoints" if node == "CheckpointLoaderSimple" else "models/text_encoders"
                say(OK if want in have else BAD, f"Model file {want}: {'found' if want in have else 'NOT FOUND'}",
                    "" if want in have else f"Download it into ComfyUI/{folder}/ and restart ComfyUI. "
                                            f"Files ComfyUI sees: {', '.join(have[:6]) or 'none'}")

# ─── One real test render ───
if "--render" in sys.argv:
    section("Test render (1 short clip at 768x448, 20 steps)")
    if not comfy_ok:
        say(BAD, "Skipped: ComfyUI not reachable")
    elif comfy_bad or not wf_path.exists():
        say(WARN, "Skipped: fix the ❌ ComfyUI items above first")
    else:
        import engines as E, video_utils as V
        tmp = Path(tempfile.mkdtemp())
        img = tmp / "test.png"
        V.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc2=s=768x448", "-frames:v", "1", img])
        E.SCENE_SEC = 2  # 49 frames instead of 121
        cfg = E.Settings(generator="comfyui", comfy_url=curl, comfy_workflow=str(wf_path), gen_width=768,
                         gen_height=448, steps=20, render_timeout_min=60)
        last = [0]

        def tick(s, what):
            if s - last[0] >= 15:
                last[0] = s
                print(f"   … {what}: {int(s)}s", flush=True)
        cfg.on_wait = tick
        t = time.time()
        try:
            clip = E.gen_comfyui(cfg, str(img), "a slow camera pan, smooth motion", str(tmp / "out.mp4"))
            dt = time.time() - t
            say(OK, f"Rendered a 2 s test clip in {dt:.0f}s → {clip}")
            for label, w, h, st in (("Draft 480p", 768, 448, 20), ("720p HD", 1280, 704, 30), ("1080p", 1280, 704, 40)):
                per = dt * (121 / 49) * (w * h) / (768 * 448) * (st / 20)
                print(f"   ≈ {label}: {per / 60:.1f} min per scene → {per * 24 / 3600:.1f} h for the full 24-scene film")
        except Exception as e:
            say(BAD, f"Test render failed after {time.time() - t:.0f}s: {str(e)[:300]}",
                "Look at the ComfyUI window: the real error (e.g. 'out of memory', missing model) is printed there.")

# ─── Summary ───
section("Summary")
if not problems:
    print("✅ Everything looks fine." + ("" if "--render" in sys.argv else "  Next: python doctor.py --render"))
else:
    for mark, msg, fix in problems:
        print(f"{mark} {msg}" + (f"\n     → {fix}" if fix else ""))
