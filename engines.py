"""Director brains (Ollama / OpenAI / Gemini), video backends (ComfyUI / Fal.ai / Replicate / FFmpeg),
human voices (male / female presets over edge-tts, Windows, OpenAI TTS, ElevenLabs) and lip-sync."""
import asyncio, json, os, random, re, subprocess, tempfile, time, uuid
from dataclasses import dataclass, field
from pathlib import Path
import requests
import video_utils as V
import face_lock as F

N_SCENES, SCENE_SEC = 24, 5
QUALITY = ("photorealistic, sharp focus, fine skin and fabric detail, high definition, 24fps, consistent facial "
           "identity, cinematic lighting, smooth motion")
FACE_MOTION_GUIDANCE = (
    "same person as the reference photo; preserve their exact facial identity, facial proportions, skin tone, and age "
    "throughout the clip; natural blinking and subtle gaze shifts, small believable changes in expression, and gentle "
    "head movement; do not morph or redesign the face"
)

# ───────────────────────── HD presets ─────────────────────────
# gen = size the AI video model renders at (LTX needs multiples of 32). Output is then scaled to width x height
# with Lanczos (+ light sharpening). Rendering 1920x1080 directly is too heavy for LTX-2B on most GPUs.
HD_PRESETS = {
    "Draft 480p (fast test)": dict(width=854, height=480, gen=(768, 448), steps=20, crf=20),
    "720p HD": dict(width=1280, height=720, gen=(1280, 704), steps=30, crf=16),
    "1080p Full HD": dict(width=1920, height=1080, gen=(1280, 704), steps=40, crf=15),
}
RENDER_SIZES = {"Auto (from quality preset)": None, "768x448 (fastest, least VRAM)": (768, 448),
                "1024x576 (balanced)": (1024, 576), "1280x704 (sharpest, most VRAM)": (1280, 704)}

# ───────────────────────── Voice presets ─────────────────────────
# One preset = one human voice, defined for every engine so switching engines keeps the character.
# edge = (voice id, rate, pitch) for free edge-tts; openai = OpenAI TTS voice; eleven = ElevenLabs voice id
# (override any of them in .env, e.g. ELEVEN_VOICE_DEEP_MALE=..., EDGE_VOICE_DEEP_MALE=...);
# win_rate = Windows speed (-10..10); style = speaking instructions for gpt-4o-mini-tts.
PRESETS = {
    "Deep Male": dict(gender="male", edge=("en-US-ChristopherNeural", "-6%", "-8Hz"), openai="onyx",
                      eleven="pNInz6obpgDQGcFmaJgB", win_rate=-1, stability=0.55,
                      style="a deep, resonant, unhurried adult male voice with authority"),
    "Warm / Friendly Male": dict(gender="male", edge=("en-US-AndrewNeural", "+0%", "-2Hz"), openai="ballad",
                                 eleven="ErXwobaYiN019PkySvjV", win_rate=0, stability=0.45,
                                 style="a warm, friendly, sincere male voice, like talking to a close friend"),
    "Energetic Male": dict(gender="male", edge=("en-US-GuyNeural", "+10%", "+2Hz"), openai="ash",
                           eleven="TxGEqnHWrfWFTfGW9XjX", win_rate=2, stability=0.3,
                           style="an energetic, upbeat, excited male voice with lively intonation"),
    "Calm Narrator Male (UK)": dict(gender="male", edge=("en-GB-RyanNeural", "-4%", "+0Hz"), openai="fable",
                                    eleven="onwK4e9ZLuTAKqWW03F9", win_rate=-1, stability=0.6,
                                    style="a calm, clear British documentary narrator"),
    "Calm / Clear Female": dict(gender="female", edge=("en-US-JennyNeural", "-3%", "+0Hz"), openai="sage",
                                eleven="21m00Tcm4TlvDq8L1JmD", win_rate=-1, stability=0.55,
                                style="a calm, clear, reassuring female voice with precise diction"),
    "Warm / Expressive Female": dict(gender="female", edge=("en-US-AriaNeural", "+0%", "+2Hz"), openai="coral",
                                     eleven="EXAVITQu4vr4xnAQxaQ", win_rate=0, stability=0.3,
                                     style="a warm, expressive female voice full of feeling"),
    "Crisp / Announcer Female": dict(gender="female", edge=("en-GB-SoniaNeural", "+6%", "+0Hz"), openai="nova",
                                     eleven="AZnzlk1XvdvUeBnXmlld", win_rate=1, stability=0.5,
                                     style="a crisp, confident female announcer with bright projection"),
    "Bright / Young Female": dict(gender="female", edge=("en-US-MichelleNeural", "+4%", "+4Hz"),
                                  openai="shimmer", eleven="MF3mGyEYCl7XYWbV9V6O", win_rate=1, stability=0.4,
                                  style="a bright, youthful, cheerful female voice"),
}


def _env_key(name):
    return re.sub(r"[^A-Z0-9]+", "_", name.upper()).strip("_")


def _load_presets():
    """Apply per-preset .env overrides and add CUSTOM_VOICES entries.
    CUSTOM_VOICES=Name:gender:engine:voice_id[:rate:pitch], ...   engine = edge | openai | eleven | windows"""
    for name, p in PRESETS.items():
        k = _env_key(name)
        if os.getenv(f"ELEVEN_VOICE_{k}"):
            p["eleven"] = os.getenv(f"ELEVEN_VOICE_{k}")
        if os.getenv(f"OPENAI_VOICE_{k}"):
            p["openai"] = os.getenv(f"OPENAI_VOICE_{k}")
        if os.getenv(f"EDGE_VOICE_{k}"):
            p["edge"] = (os.getenv(f"EDGE_VOICE_{k}"),) + tuple(p["edge"][1:])
    for item in re.split(r"[,;\n]", os.getenv("CUSTOM_VOICES", "")):
        f = [x.strip() for x in item.split(":")]
        if len(f) < 4 or f[1].lower() not in ("male", "female") or f[2] not in ("edge", "openai", "eleven", "windows"):
            continue
        name, gender, engine, vid = f[:4]
        p = dict(gender=gender.lower(), engine=engine, style=f"a natural {gender.lower()} voice", stability=0.45,
                 win_rate=0, edge=(vid, f[4] if len(f) > 4 else "+0%", f[5] if len(f) > 5 else "+0Hz"))
        p.update({"openai": vid} if engine == "openai" else {"eleven": vid} if engine == "eleven"
                 else {"windows": vid} if engine == "windows" else {})
        PRESETS[f"{name} (custom)"] = p


def presets_for(gender=None):
    return [n for n, p in PRESETS.items() if gender in (None, p["gender"])]


def gender_of(preset):
    return PRESETS.get(preset, {}).get("gender", "")


@dataclass
class Settings:
    director: str = "ollama"            # ollama | openai | gemini
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    openai_key: str = ""
    openai_model: str = "gpt-4o"
    gemini_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    generator: str = "ffmpeg"           # comfyui | fal | replicate | ffmpeg
    comfy_url: str = "http://127.0.0.1:8188"
    comfy_workflow: str = "workflows/ltxv_i2v_api.json"
    fal_key: str = ""
    fal_model: str = "fal-ai/kling-video/v1.6/standard/image-to-video"
    replicate_key: str = ""
    replicate_model: str = "kwaivgi/kling-v1.6-standard"
    replicate_image_key: str = "start_image"
    # voices
    talk: str = "off"                   # off | voiceover | fal | replicate   (fal/replicate = lip-sync)
    voice_mode: str = "auto"            # auto | male | female | upload | silent
    tts: str = "edge"                   # edge | windows | openai | eleven
    tts_fallback: bool = True           # if the engine fails, try free edge-tts, then Windows voices
    male_preset: str = "Deep Male"
    female_preset: str = "Calm / Clear Female"
    narrator_preset: str = "Calm Narrator Male (UK)"
    person_presets: dict = field(default_factory=dict)   # {"Alex": "Energetic Male"}
    scene_overrides: dict = field(default_factory=dict)  # {3: "female", 5: "silent", 7: "Deep Male"}
    upload_audio: str = ""
    eleven_key: str = ""
    eleven_model: str = "eleven_multilingual_v2"
    openai_tts_model: str = "gpt-4o-mini-tts"
    # lip-sync & expression
    ls_model: str = "fal-ai/sadtalker"
    ls_image_key: str = "source_image_url"
    ls_audio_key: str = "driven_audio_url"
    ls_expression: float = 1.0          # facial expression strength (SadTalker expression_scale)
    ls_still: bool = False              # True = less head motion (steadier face, better face lock)
    ls_enhance: bool = True             # GFPGAN face enhancer: sharper HD mouth/teeth/eyes
    ls_extra: str = ""                  # JSON of extra lip-sync model inputs
    talk_motion: bool = True            # without lip-sync: ask the video model for natural speaking motion
    # face lock
    face_lock: bool = False
    face_model: str = "ArcFace"
    face_detector: str = "retinaface"
    face_tries: int = 2
    face_min_match: float = 0.66
    # HD quality
    width: int = 1280
    height: int = 720
    fps: int = 24
    gen_width: int = 1280
    gen_height: int = 704
    steps: int = 30
    crf: int = 16
    x264_preset: str = "slow"
    mbps: float = 0.0
    sharpen: bool = True
    loudnorm: bool = True
    render_timeout_min: int = 30        # max minutes for ONE 5-second scene before giving up
    on_wait: object = field(default=None, repr=False, compare=False)  # callback(seconds, what) while waiting

    def q(self) -> V.Quality:
        return V.Quality(self.width, self.height, self.fps, self.crf, self.x264_preset, self.mbps, self.sharpen)


_load_presets()


# ───────────────────────── Director brain ─────────────────────────
def small_image(path, max_side=1024) -> str:
    """Shrink a photo before sending it to the Director: a 4K screenshot sent as-is can make a local vision
    model take many minutes per photo. Faces/details for a description need ~1024 px at most."""
    out = str(Path(tempfile.gettempdir()) / f"director_{uuid.uuid4().hex[:8]}.jpg")
    try:
        V.run(["ffmpeg", "-y", "-i", path, "-vf", f"scale='min({max_side},iw)':'min({max_side},ih)'"
               ":force_original_aspect_ratio=decrease,format=yuvj420p", "-frames:v", "1", "-q:v", "3", out])
        return out
    except Exception:
        return path


def llm(cfg: Settings, prompt: str, image: str = None, json_mode=False, what="thinking") -> str:
    if cfg.director == "ollama":
        msg = {"role": "user", "content": prompt}
        if image:
            msg["images"] = [V.b64(small_image(image))]
        model = (os.getenv("OLLAMA_TEXT_MODEL") or cfg.ollama_model) if not image else cfg.ollama_model
        body = {"model": model, "messages": [msg], "stream": True,
                "keep_alive": "5m"}  # stays loaded for the photos + storyboard; unloaded before rendering
        if json_mode:
            body["format"] = "json"
        start, parts = time.time(), []
        try:  # streamed, so we can show progress and notice a stall (no output for 5 min)
            with requests.post(f"{cfg.ollama_url.rstrip('/')}/api/chat", json=body, stream=True,
                               timeout=(10, 300)) as r:
                if r.status_code == 404:
                    raise RuntimeError(f"Ollama model '{model}' not found. Run `ollama list` and type an "
                                       "installed model name exactly, or `ollama pull " + model + "`.")
                if r.status_code >= 400:
                    raise RuntimeError(f"Ollama error {r.status_code}: {r.text[:300]}")
                for line in r.iter_lines():
                    if not line:
                        continue
                    j = json.loads(line)
                    if j.get("error"):
                        raise RuntimeError(f"Ollama: {j['error']}")
                    parts.append(j.get("message", {}).get("content", ""))
                    if cfg.on_wait:
                        cfg.on_wait(time.time() - start, f"Ollama {what} ({len(''.join(parts).split())} words)")
                    if j.get("done"):
                        break
        except requests.ConnectionError:
            raise RuntimeError(f"Ollama is not running at {cfg.ollama_url}. Start the Ollama app and try again.")
        except requests.ReadTimeout:
            raise RuntimeError(f"Ollama ({model}) produced nothing for 5 minutes — it is too slow on this PC "
                               "(probably running on the CPU). Use a smaller model, or OpenAI/Gemini as Director.")
        return "".join(parts)

    if cfg.director == "openai":
        content = [{"type": "text", "text": prompt}]
        if image:
            content.append({"type": "image_url", "image_url": {"url": V.data_uri(image)}})
        body = {"model": cfg.openai_model, "messages": [{"role": "user", "content": content}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = requests.post("https://api.openai.com/v1/chat/completions",
                          headers={"Authorization": f"Bearer {cfg.openai_key}"}, json=body, timeout=300)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    if cfg.director == "gemini":
        parts = [{"text": prompt}]
        if image:
            parts.append({"inline_data": {"mime_type": V.mime(image), "data": V.b64(image)}})
        body = {"contents": [{"parts": parts}]}
        if json_mode:
            body["generationConfig"] = {"responseMimeType": "application/json"}
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{cfg.gemini_model}:generateContent",
                          headers={"x-goog-api-key": cfg.gemini_key}, json=body, timeout=300)
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    raise ValueError(f"Unknown director: {cfg.director}")


def unload_llm(cfg: Settings):
    """Free the Ollama model's VRAM before video rendering starts."""
    if cfg.director == "ollama":
        try:
            requests.post(f"{cfg.ollama_url.rstrip('/')}/api/generate",
                          json={"model": cfg.ollama_model, "keep_alive": 0}, timeout=30)
        except Exception:
            pass


def _wait(cfg, start, what):
    if cfg.on_wait:
        cfg.on_wait(time.time() - start, what)
    if time.time() - start > cfg.render_timeout_min * 60:
        raise TimeoutError(f"{what} took over {cfg.render_timeout_min} min for one {SCENE_SEC}s scene. Your GPU is "
                           "too slow for these settings: lower 'AI render size' and 'Render steps', or use a cloud "
                           "generator. Run `python doctor.py --render` to measure your speed.")


def parse_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"[\[{]", text)
    if not m:
        raise ValueError("LLM returned no JSON")
    return json.JSONDecoder().raw_decode(text[m.start():])[0]


def ollama_can_see(cfg: Settings) -> bool:
    """Ask Ollama whether the model reads images. Text-only models (llama3.2:3b) get no photos at all."""
    if cfg.director != "ollama":
        return True
    try:
        caps = requests.post(f"{cfg.ollama_url.rstrip('/')}/api/show", json={"model": cfg.ollama_model},
                             timeout=20).json().get("capabilities")
        return "vision" in caps if caps else True  # unknown -> try
    except Exception:
        return True


def extract_identities(cfg: Settings, photos: list, progress=None) -> dict:
    """photos: [{'name','path'}] -> Master Character & Asset Dictionary."""
    master = {}
    sees = ollama_can_see(cfg)
    for i, p in enumerate(photos, 1):
        if progress:
            progress(i, len(photos), p["name"])
        if not sees:  # text-only model: don't send the photo, use the name (+ DeepFace hints below)
            entry = {"photo_index": i, "file_path": p["path"], "text_only_director": True,
                     "description": f"{p['name']}, exactly as shown in the reference photo"}
            if cfg.face_lock or (cfg.voice_mode == "auto" and F.available()):
                entry["face"] = F.profile(p["path"], cfg)
                extra = F.describe(entry["face"])
                if extra:
                    entry["description"] += f" {extra}."
            master[p["name"]] = entry
            continue
        prompt = (f"This photo is labelled '{p['name']}'. Write ONE dense paragraph (max 80 words) locking its "
                  "visual identity for video generation: if a person, face shape, skin tone, hair, eyes, age, build, "
                  "clothing; if an object or place, shape, colours, materials, layout, lighting. Visible facts only.")
        vision_error = ""
        try:
            desc = llm(cfg, prompt, image=p["path"], what=f"describing {p['name']}").strip()
            if not desc:
                raise RuntimeError("the model returned an empty description")
        except Exception as e:
            if "not found" in str(e) or "not running" in str(e) or cfg.director != "ollama":
                raise
            # model can't (or couldn't) read the photo: fall back to a name-only description, and SAY why
            desc, vision_error = f"{p['name']}, exactly as shown in the reference photo", str(e)[:300]
        entry = {"photo_index": i, "file_path": p["path"], "description": desc}
        if vision_error:
            entry["vision_error"] = vision_error
        if cfg.face_lock or (cfg.voice_mode == "auto" and F.available()):  # face check / voice gender hint
            entry["face"] = F.profile(p["path"], cfg)
            extra = F.describe(entry["face"])
            if extra:
                entry["description"] = f"{desc} {extra}."
        master[p["name"]] = entry
    return master


def has_face(entry: dict) -> bool:
    """True if DeepFace found a face (or face lock is off and we simply don't know)."""
    return entry.get("face", {"faces": 1}).get("faces", 0) > 0




def build_storyboard(cfg: Settings, master: dict, story: str) -> list:
    prompt = f"""You are a film director. Using the asset dictionary and story, write exactly {N_SCENES} sequential
{SCENE_SEC}-second scenes ({N_SCENES * SCENE_SEC}s total) that tell the story with a clear arc.

ASSET DICTIONARY:
{json.dumps({k: v['description'] for k, v in master.items()}, indent=1)}

STORY:
{story}

Return ONLY a JSON object: {{"scenes": [ ... {N_SCENES} items ... ]}}. Each item:
{{"scene_number": int 1-{N_SCENES},
 "dialogue": the exact words spoken in this scene by referenced_name (max 14 words; keep the story's own
   quoted lines word for word, splitting long lines across scenes), or "" if nobody speaks,
 "speaker_gender": "male" or "female" for the person speaking, as the story describes them, or "",
 "emotion": one or two words for the face and voice in this scene (e.g. "joyful", "worried", "calm"),
 "narration": one short sentence (max 14 words) a narrator could read aloud to describe this scene,
 "referenced_name": one of {list(master)} (exact spelling),
 "continue_from_previous": true if same shot continues, false if cutting to a different photo/character,
 "video_prompt": cinematic prompt that repeats the referenced asset's exact physical details, realistic motion,
   facial expression, camera movement, and ends with: {QUALITY}}}"""
    last = None
    for _ in range(3):
        try:
            data = parse_json(llm(cfg, prompt, json_mode=True, what="writing the storyboard"))
            scenes = data.get("scenes", data) if isinstance(data, dict) else data
            return normalize_storyboard(scenes, master)
        except Exception as e:
            last = e
    raise RuntimeError(f"Storyboard generation failed: {last}")


def _clean_gender(g):
    g = str(g or "").strip().lower()
    return "male" if g in ("male", "man", "m", "boy") else "female" if g in ("female", "woman", "f", "girl") else ""


def normalize_storyboard(scenes: list, master: dict) -> list:
    names = list(master)
    lower = {n.lower(): n for n in names}
    if not scenes:
        raise ValueError("empty storyboard")
    scenes = (scenes * N_SCENES)[:N_SCENES] if len(scenes) < N_SCENES else scenes[:N_SCENES]
    out = []
    for i, s in enumerate(scenes, 1):
        name = lower.get(str(s.get("referenced_name", "")).strip().lower()) or names[(i - 1) % len(names)]
        vp = str(s.get("video_prompt", "")).strip() or master[name]["description"]
        if "photorealistic" not in vp.lower():
            vp += f", {QUALITY}"
        out.append({"scene_number": i, "referenced_name": name,
                    "dialogue": " ".join(str(s.get("dialogue") or "").split()[:30]),
                    "speaker_gender": _clean_gender(s.get("speaker_gender")),
                    "emotion": " ".join(str(s.get("emotion") or "").split()[:3]),
                    "narration": " ".join(str(s.get("narration") or "").split()[:30]),
                    "continue_from_previous": bool(s.get("continue_from_previous")) and i > 1,
                    "video_prompt": vp})
    return out


# ───────────────────────── Video backends ─────────────────────────
def _download(url, out):
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return out




def _comfy_patch(wf: dict, image_name: str, prompt: str, cfg: Settings):
    """Patch an API-format workflow: LoadImage, positive prompt, seeds, frame count, render size, steps."""
    if "nodes" in wf:
        raise ValueError("Workflow is UI format. In ComfyUI use 'Save (API Format)'.")
    frames = cfg.fps * SCENE_SEC + 1
    frames = (frames - 1) // 8 * 8 + 1  # LTX needs 8n+1 frames (121 at 24fps x 5s)
    w, h = cfg.gen_width // 32 * 32, cfg.gen_height // 32 * 32
    clips = [(k, n) for k, n in wf.items() if n.get("class_type") == "CLIPTextEncode"]
    pos = next((k for k, n in clips if "positive" in n.get("_meta", {}).get("title", "").lower()),
               clips[0][0] if clips else None)
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    for k, n in wf.items():
        ct, inp = n.get("class_type", ""), n.setdefault("inputs", {})
        if ct == "LoadImage":
            inp["image"] = image_name
        if k == pos:
            inp["text"] = prompt
        for key in ("seed", "noise_seed"):
            if key in inp and num(inp[key]):
                inp[key] = random.randint(0, 2**32 - 1)
        if num(inp.get("steps")):
            inp["steps"] = int(cfg.steps)
        if re.search(r"LTXV|Wan|SVD|Hunyuan|Cog|EmptyLatentVideo", ct):
            for key in ("length", "num_frames", "video_frames", "frame_count"):
                if num(inp.get(key)):
                    inp[key] = frames
            if num(inp.get("width")) and num(inp.get("height")):
                inp["width"], inp["height"] = w, h
        if re.search(r"SaveWEBM|SaveVideo|VHS_VideoCombine|CreateVideo", ct):
            for key in ("fps", "frame_rate"):
                if num(inp.get(key)):
                    inp[key] = cfg.fps
    return wf

def gen_comfyui(cfg, image, prompt, out):
    base = cfg.comfy_url.rstrip("/")
    name = f"{uuid.uuid4().hex[:8]}_{Path(image).name}"
    with open(image, "rb") as f:
        r = requests.post(f"{base}/upload/image", files={"image": (name, f, V.mime(image))}, timeout=120)
    r.raise_for_status()
    wf = _comfy_patch(json.loads(Path(cfg.comfy_workflow).read_text()), r.json()["name"], prompt, cfg)
    r = requests.post(f"{base}/prompt", json={"prompt": wf, "client_id": uuid.uuid4().hex}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"ComfyUI rejected workflow: {r.text[:500]}")
    pid, start = r.json()["prompt_id"], time.time()
    while True:
        h = requests.get(f"{base}/history/{pid}", timeout=30).json().get(pid)
        if h and h.get("status", {}).get("status_str") == "error":
            raise RuntimeError(f"ComfyUI error: {h['status']}")
        if h and h.get("outputs"):
            files = [f for o in h["outputs"].values() for key in ("videos", "gifs", "images") for f in o.get(key, [])]
            if files:
                f = files[-1]
                dst = str(Path(out).with_suffix(Path(f["filename"]).suffix))
                return _download(f"{base}/view?filename={f['filename']}&subfolder={f.get('subfolder','')}"
                                 f"&type={f.get('type','output')}", dst)
            raise RuntimeError("ComfyUI finished but saved no video. Check the workflow ends in a Save Video node.")
        if h is None:  # not finished: is it running, waiting behind other jobs, or gone?
            try:
                qd = requests.get(f"{base}/queue", timeout=10).json()
                running = any(pid in map(str, j) for j in qd.get("queue_running", []))
                pending = [j for j in qd.get("queue_pending", []) if pid in map(str, j)]
                if not running and not pending and time.time() - start > 20:
                    h2 = requests.get(f"{base}/history/{pid}", timeout=30).json().get(pid)
                    if not h2:
                        raise RuntimeError("ComfyUI dropped the job (it may have crashed or run out of memory). "
                                           "Look at the ComfyUI window for the error.")
                    continue
                what = "ComfyUI rendering" if running else f"ComfyUI queue ({len(qd.get('queue_running', []))} job(s) ahead)"
            except requests.RequestException:
                what = "ComfyUI (not answering — busy or crashed?)"
            _wait(cfg, start, what)
        time.sleep(3)


def _fal_run(cfg, model, body, out):
    h = {"Authorization": f"Key {cfg.fal_key}"}
    r = requests.post(f"https://queue.fal.run/{model}", headers=h, json=body, timeout=300)
    r.raise_for_status()
    job, start = r.json(), time.time()
    while True:
        _wait(cfg, start, f"Fal.ai {model.split('/')[-1]}")
        s = requests.get(job["status_url"], headers=h, timeout=60).json()
        if s.get("status") == "COMPLETED":
            break
        if s.get("status") in ("FAILED", "ERROR"):
            raise RuntimeError(f"Fal.ai failed: {s}")
        time.sleep(4)
    res = requests.get(job["response_url"], headers=h, timeout=60).json()
    return _download(res["video"]["url"], out)


def _rep_run(cfg, model, inp, out):
    h = {"Authorization": f"Bearer {cfg.replicate_key}"}
    if "<" in model:
        raise ValueError("Paste the real Replicate model version in the lip-sync model box (owner/name:version).")
    if ":" in model:
        name, ver = model.split(":", 1)
        url, body = "https://api.replicate.com/v1/predictions", {"version": ver, "input": inp}
    else:
        url, body = f"https://api.replicate.com/v1/models/{model}/predictions", {"input": inp}
    r = requests.post(url, headers=h, json=body, timeout=300)
    r.raise_for_status()
    pred = r.json()
    start = time.time()
    while pred["status"] not in ("succeeded", "failed", "canceled"):
        _wait(cfg, start, f"Replicate ({pred['status']})")
        time.sleep(4)
        pred = requests.get(pred["urls"]["get"], headers=h, timeout=60).json()
    if pred["status"] != "succeeded":
        raise RuntimeError(f"Replicate failed: {pred.get('error')}")
    o = pred["output"]
    return _download(o[0] if isinstance(o, list) else o, out)


def gen_fal(cfg, image, prompt, out):
    return _fal_run(cfg, cfg.fal_model, {"prompt": prompt, "image_url": V.data_uri(image),
                                         "duration": str(SCENE_SEC)}, out)


def gen_replicate(cfg, image, prompt, out):
    return _rep_run(cfg, cfg.replicate_model, {"prompt": prompt, cfg.replicate_image_key: V.data_uri(image),
                                               "duration": SCENE_SEC}, out)




# ───────────────────────── Human voices ─────────────────────────
GENDER_WORDS = {"male": ("male", "man", "boy", "m", "he", "him", "his", "uncle", "father", "dad", "brother",
                         "husband", "son", "king", "mr"),
                "female": ("female", "woman", "girl", "f", "she", "her", "aunt", "mother", "mom", "mum",
                           "sister", "wife", "daughter", "queen", "mrs", "ms")}


def _gender_from_story(name, story):
    """'Alex (male)', 'Maria [woman]', 'Alex, a man', 'Maria is his wife' style hints right next to the name."""
    for m in re.finditer(rf"{re.escape(name)}\W{{1,3}}(?:is\s+|a\s+|an\s+|the\s+|his\s+|her\s+){{0,3}}(\w+)",
                         story, flags=re.I):
        w = m[1].lower()
        for g, words in GENDER_WORDS.items():
            if w in words and w not in ("he", "she", "him", "her", "his"):
                return g
    return ""


def voice_cast(cfg: Settings, master: dict, scenes: list, story: str) -> dict:
    """One fixed voice preset per person for the whole film (so a voice never changes mid-story).
    Your per-person choice wins; then Male/Female mode; in Auto: story hint > Director's speaker_gender >
    DeepFace's apparent gender > alternate. People of the same gender get different presets."""
    if cfg.voice_mode in ("silent", "upload"):
        return {}
    cast, used = {}, {"male": [], "female": []}
    for name in master:
        if cfg.person_presets.get(name) in PRESETS:
            cast[name] = cfg.person_presets[name]
            used.setdefault(gender_of(cast[name]), []).append(cast[name])
    for i, name in enumerate(master):
        if name in cast:
            continue
        if cfg.voice_mode in ("male", "female"):
            g = cfg.voice_mode
        else:
            said = [s["speaker_gender"] for s in scenes if s["referenced_name"] == name and s["speaker_gender"]]
            face = {"man": "male", "woman": "female"}.get(master[name].get("face", {}).get("gender", ""), "")
            g = (_gender_from_story(name, story) or (max(set(said), key=said.count) if said else "") or face
                 or ("male" if i % 2 == 0 else "female"))
        first = cfg.male_preset if g == "male" else cfg.female_preset
        order = [first] + [p for p in presets_for(g) if p != first]
        pick = next((p for p in order if p not in used[g]), order[len(used[g]) % len(order)])
        used[g].append(pick)
        cast[name] = pick
    return cast


def parse_overrides(text: str) -> dict:
    """'3=Female', '6-8=Deep Male', '10=Silent' (one per line or comma-separated) -> {scene: value}."""
    out = {}
    for item in re.split(r"[,;\n]", text or ""):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"Scene voice override '{item.strip()}' needs the form 3=Female")
        k, v = (x.strip() for x in item.split("=", 1))
        m = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", k)
        if not m:
            raise ValueError(f"Bad scene number in override '{item.strip()}'")
        vl = v.lower().replace(" voice", "")
        if vl in ("male", "female", "silent"):
            val = vl
        else:
            val = next((p for p in PRESETS if p.lower() == vl), None) or \
                  next((p for p in PRESETS if vl and vl in p.lower()), None)
            if not val:
                raise ValueError(f"Unknown voice '{v}' in scene override. Use Male, Female, Silent or a preset name.")
        for n in range(int(m[1]), int(m[2] or m[1]) + 1):
            out[n] = val
    return out


def scene_preset(cfg: Settings, scene: dict, who: str, cast: dict):
    """Voice preset for one scene's line, or None for silence."""
    base = cfg.narrator_preset if who == "Narrator" else cast.get(who)
    ov = cfg.scene_overrides.get(scene["scene_number"])
    if ov is None:
        return base
    if ov == "silent":
        return None
    if ov in ("male", "female"):
        return base if base and gender_of(base) == ov else (cfg.male_preset if ov == "male" else cfg.female_preset)
    return ov


def _tts_edge(cfg, text, p, stem, emotion):
    try:
        import edge_tts
    except ImportError:
        raise RuntimeError("edge-tts is not installed (python -m pip install edge-tts)")
    vid, rate, pitch = p["edge"]
    out = stem + ".mp3"

    async def go():
        await edge_tts.Communicate(text, vid, rate=rate, pitch=pitch).save(out)
    asyncio.run(go())
    if not os.path.exists(out) or os.path.getsize(out) < 500:
        raise RuntimeError(f"edge-tts returned no audio for {vid} (no internet?)")
    return out


def _tts_openai(cfg, text, p, stem, emotion):
    if not cfg.openai_key.strip():
        raise RuntimeError("no OpenAI API key")
    body = {"model": cfg.openai_tts_model, "voice": p["openai"], "input": text, "response_format": "wav"}
    if "gpt-4o" in cfg.openai_tts_model:  # only the gpt-4o TTS models take speaking instructions
        body["instructions"] = f"Speak as {p['style']}." + (f" Emotion: {emotion}." if emotion else "")
    r = requests.post("https://api.openai.com/v1/audio/speech", json=body, timeout=120,
                      headers={"Authorization": f"Bearer {cfg.openai_key}"})
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI TTS {r.status_code}: {r.text[:200]}")
    Path(stem + ".wav").write_bytes(r.content)
    return stem + ".wav"


def _tts_eleven(cfg, text, p, stem, emotion):
    if not cfg.eleven_key.strip():
        raise RuntimeError("no ElevenLabs API key")
    st = p.get("stability", 0.45)
    r = requests.post(f"https://api.elevenlabs.io/v1/text-to-speech/{p['eleven']}?output_format=mp3_44100_192",
                      headers={"xi-api-key": cfg.eleven_key}, timeout=120,
                      json={"text": text, "model_id": cfg.eleven_model,
                            "voice_settings": {"stability": st, "similarity_boost": 0.8,
                                               "style": round(1 - st, 2) * 0.6, "use_speaker_boost": True}})
    if r.status_code != 200:
        raise RuntimeError(f"ElevenLabs {r.status_code}: {r.text[:200]} (check the voice id in .env)")
    Path(stem + ".mp3").write_bytes(r.content)
    return stem + ".mp3"


def _tts_windows(cfg, text, p, stem, emotion):
    if os.name != "nt":
        raise RuntimeError("Windows voices only exist on Windows")
    out = stem + ".wav"
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$v = @($s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }); "
          "if ($env:TTS_VOICE -and ($v -contains $env:TTS_VOICE)) { $s.SelectVoice($env:TTS_VOICE) } "
          "else { $s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::$env:TTS_GENDER) }; "
          "$s.Rate = [int]$env:TTS_RATE; $s.SetOutputToWaveFile($env:TTS_OUT); $s.Speak($env:TTS_TEXT); $s.Dispose()")
    env = {**os.environ, "TTS_TEXT": text, "TTS_OUT": out, "TTS_VOICE": p.get("windows", ""),
           "TTS_GENDER": "Female" if p["gender"] == "female" else "Male", "TTS_RATE": str(p.get("win_rate", 0))}
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], env=env, capture_output=True, text=True)
    if r.returncode or not os.path.exists(out):
        raise RuntimeError(f"Windows speech failed: {r.stderr[-300:]}")
    return out


TTS_ENGINES = {"edge": _tts_edge, "openai": _tts_openai, "eleven": _tts_eleven, "windows": _tts_windows}
TTS_NAMES = {"edge": "edge-tts", "openai": "OpenAI TTS", "eleven": "ElevenLabs", "windows": "Windows voices"}


def synthesize(cfg: Settings, text: str, preset: str, out_stem: str, emotion: str = "") -> tuple:
    """Speak one line with a voice preset. Tries the preset's own engine (custom voices) or the chosen engine,
    then (if fallback is on) free edge-tts and Windows voices, keeping the same gender. -> (file, note)"""
    p = PRESETS.get(preset)
    if not p:
        raise ValueError(f"Unknown voice preset '{preset}'")
    first = p.get("engine") or cfg.tts
    order = [first] + ([e for e in ("edge", "windows") if e != first] if cfg.tts_fallback else [])
    errors = []
    for eng in order:
        try:
            out = TTS_ENGINES[eng](cfg, text, p, f"{out_stem}_{eng}", emotion)
            note = f"{TTS_NAMES[first]} failed ({errors[0][:90]}), used {TTS_NAMES[eng]}" if errors else ""
            return out, note
        except Exception as e:
            errors.append(str(e))
    raise RuntimeError("No voice engine worked: " + " | ".join(f"{TTS_NAMES[e]}: {m[:120]}"
                                                               for e, m in zip(order, errors)))


# ───────────────────────── Lip-sync & expression ─────────────────────────
LS_DEFAULTS = {
    "fal": ("fal-ai/sadtalker", "source_image_url", "driven_audio_url",
            {"preprocess": "full", "face_model_resolution": "512"}),
    "replicate": ("cjwbw/sadtalker:<paste-version-id-from-replicate.com>", "source_image", "driven_audio",
                  {"preprocess": "full"}),
}


def ls_inputs(cfg: Settings, image, audio) -> dict:
    """Talking-face inputs: mouth/jaw driven by the speech track; expression strength, head motion and face
    enhancement from the UI. Extra JSON (ls_extra) can add or override any model input."""
    try:
        extra = json.loads(cfg.ls_extra) if cfg.ls_extra.strip() else {}
    except json.JSONDecodeError as e:
        raise ValueError(f"Lip-sync extra inputs is not valid JSON: {e}")
    if cfg.talk == "fal":
        inp = {"expression_scale": float(cfg.ls_expression), "still_mode": bool(cfg.ls_still),
               "face_enhancer": "gfpgan" if cfg.ls_enhance else None}
    else:  # Replicate cjwbw/sadtalker names
        inp = {"still": bool(cfg.ls_still), "enhancer": "gfpgan" if cfg.ls_enhance else None}
    inp = {k: v for k, v in inp.items() if v is not None}
    inp.update(extra)
    inp[cfg.ls_image_key] = V.data_uri(image)
    inp[cfg.ls_audio_key] = V.data_uri(audio)
    return inp


def lipsync_fal(cfg, image, audio, out):
    return _fal_run(cfg, cfg.ls_model, ls_inputs(cfg, image, audio), out)


def lipsync_rep(cfg, image, audio, out):
    return _rep_run(cfg, cfg.ls_model, ls_inputs(cfg, image, audio), out)


LIPSYNC = {"fal": lipsync_fal, "replicate": lipsync_rep}


def speaking_prompt(emotion=""):
    """Added to the AI video prompt when a face speaks but isn't lip-synced (voice-over mode)."""
    return (f", the person is speaking, natural mouth and jaw movement while talking, subtle head motion, "
            f"{emotion or 'natural'} facial expression")


def gen_ffmpeg(cfg, image, prompt, out):
    return V.image_to_clip(image, out, SCENE_SEC, cfg.q())


BACKENDS = {"comfyui": gen_comfyui, "fal": gen_fal, "replicate": gen_replicate, "ffmpeg": gen_ffmpeg}


def _render(cfg, image, prompt, stem, audio, lipsync, talk_prompt=""):
    """One render (talking face when a line is spoken and lip-sync is on), normalised to HD, no audio yet."""
    note, raw = "", None
    if audio and lipsync and cfg.talk in LIPSYNC:
        try:
            raw = LIPSYNC[cfg.talk](cfg, image, audio, stem + "_raw.mp4")
        except Exception as e:
            note = f"lip-sync failed ({str(e)[:120]}); used voice-over instead"
    if raw is None:
        raw = BACKENDS[cfg.generator](cfg, image, prompt + talk_prompt, stem + "_raw.mp4")
    final = V.normalize(raw, stem + ".mp4", cfg.q(), SCENE_SEC)
    if Path(raw) != Path(final):
        Path(raw).unlink(missing_ok=True)
    return final, note


def generate_clip(cfg: Settings, image: str, prompt: str, out_stem: str, audio: str = None, lipsync: bool = True,
                  face_ref=None, talk_prompt: str = ""):
    """Render one clip, check the face with DeepFace (re-render up to face_tries times, keep the best),
    then mux the scene's WAV for a per-clip preview. -> (path, note, face_check)"""
    if face_ref is not None:
        prompt = f"{prompt}, {FACE_MOTION_GUIDANCE}"
    one_shot = cfg.generator == "ffmpeg" or (audio and lipsync and cfg.talk in LIPSYNC)  # nothing random to retry
    tries = 1 if face_ref is None or one_shot else max(1, int(cfg.face_tries))
    best = None  # (rank, clip, note, check)
    for k in range(tries):
        stem = out_stem if tries == 1 else f"{out_stem}_try{k + 1}"
        clip, note = _render(cfg, image, prompt, stem, audio, lipsync, talk_prompt)
        check = F.check_clip(clip, face_ref, cfg, SCENE_SEC) if face_ref is not None else None
        if check and k:
            note = (note + "; " if note else "") + f"re-rendered {k}x for face match"
        if best is None or F.rank(check) > best[0]:
            if best:
                Path(best[1]).unlink(missing_ok=True)
            best = (F.rank(check), clip, note, check)
        else:
            Path(clip).unlink(missing_ok=True)
        if check is None or check["ok"]:
            break
    _, clip, note, check = best
    final = out_stem + ".mp4"
    if Path(clip) != Path(final):
        os.replace(clip, final)
    if audio:
        av = V.add_audio(final, audio, out_stem + "_av.mp4", SCENE_SEC)
        os.replace(av, final)
    return final, note, check


def check_backend(cfg):
    """Fail fast, with a clear message, before any slow work starts."""
    if cfg.face_lock:
        F._df()  # raises a clear install message if DeepFace is missing
    if cfg.voice_mode == "upload" and not (cfg.upload_audio and Path(cfg.upload_audio).exists()):
        raise RuntimeError("Voice mode is 'Upload Audio': upload an audio file first.")
    if cfg.voice_mode not in ("silent", "upload") and not cfg.tts_fallback:
        if cfg.tts == "openai" and not cfg.openai_key.strip():
            raise RuntimeError("Voice engine is OpenAI TTS: paste your OpenAI key, or turn on fallback.")
        if cfg.tts == "eleven" and not cfg.eleven_key.strip():
            raise RuntimeError("Voice engine is ElevenLabs: paste your ElevenLabs key, or turn on fallback.")
    if cfg.talk == "fal" and not cfg.fal_key.strip():
        raise RuntimeError("Lip-sync via Fal.ai needs your Fal.ai key (or choose 'Voice-over only').")
    if cfg.talk == "replicate" and not cfg.replicate_key.strip():
        raise RuntimeError("Lip-sync via Replicate needs your Replicate token (or choose 'Voice-over only').")
    if cfg.talk in LIPSYNC:
        ls_inputs(cfg, __file__, __file__)  # validates the extra-inputs JSON early
    if cfg.generator == "comfyui":
        base = cfg.comfy_url.rstrip("/")
        if not Path(cfg.comfy_workflow).exists():
            raise RuntimeError(f"Workflow file not found: {cfg.comfy_workflow}. Put ltxv_i2v_api.json in a "
                               "'workflows' folder next to app.py.")
        try:
            requests.get(f"{base}/system_stats", timeout=5).raise_for_status()
        except Exception:
            raise RuntimeError(f"ComfyUI is not running at {base}. Install and START ComfyUI first, "
                               "wait until it opens in your browser, then click Generate again. "
                               "If it uses another port (the desktop app often uses 8000), change 'ComfyUI URL'.")
        wf = json.loads(Path(cfg.comfy_workflow).read_text())
        for node, key in (("CheckpointLoaderSimple", "ckpt_name"), ("CLIPLoader", "clip_name")):
            try:
                have = requests.get(f"{base}/object_info/{node}", timeout=15).json()[node]["input"]["required"][key][0]
            except Exception:
                continue
            for n in wf.values():
                want = n.get("inputs", {}).get(key) if n.get("class_type") == node else None
                if want and isinstance(have, list) and want not in have:
                    raise RuntimeError(f"ComfyUI is missing the model file '{want}'. Download it into the right "
                                       "ComfyUI models folder, restart ComfyUI, and try again.")
    elif cfg.generator == "fal" and not cfg.fal_key.strip():
        raise RuntimeError("Paste your Fal.ai API key first.")
    elif cfg.generator == "replicate" and not cfg.replicate_key.strip():
        raise RuntimeError("Paste your Replicate token first.")