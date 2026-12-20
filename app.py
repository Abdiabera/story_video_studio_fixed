"""Story Video Studio — named photos + story -> 2-minute HD MP4 with male/female human voices."""
import json, os, re, shutil, sys, tempfile, traceback
from pathlib import Path
from dotenv import load_dotenv

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()  # before importing engines: voice presets read .env overrides at import
import gradio as gr
import engines as E
import face_lock as F
import video_utils as V

env = os.getenv
on = lambda k, d="1": str(env(k, d)).strip().lower() not in ("0", "false", "no", "off", "")
DIRECTORS = {"Ollama (Local Vision)": "ollama", "OpenAI (Cloud Vision)": "openai", "Gemini (Cloud Vision)": "gemini"}
GENERATORS = {"ComfyUI (Local)": "comfyui", "Fal.ai (Cloud)": "fal", "Replicate (Cloud)": "replicate",
              "FFmpeg Test Mode": "ffmpeg"}
VOICE_MODES = {"Auto from Prompt": "auto", "Male Voice": "male", "Female Voice": "female",
               "Upload Audio": "upload", "Silent": "silent"}
TTS = {"edge-tts natural voices (free, needs internet)": "edge", "Windows built-in voices (free, offline)": "windows",
       "OpenAI TTS (API key, most expressive)": "openai", "ElevenLabs (API key, most human)": "eleven"}
LIPSYNC = {"Voice-over only (free, no lip-sync)": "voiceover", "Lip-sync via Fal.ai SadTalker (cloud, paid)": "fal",
           "Lip-sync via Replicate SadTalker (cloud, paid)": "replicate"}
HEAD = {"Natural head motion": False, "Still head (steadier face, best with face lock)": True}
pick = lambda d, v, default: next((k for k, x in d.items() if x == v), default)


# ── voices ──
def people_update(s):
    return gr.update(choices=[x["name"] for x in s] + ["Narrator"])


def generation_ready(photos, prompt):
    return gr.update(interactive=bool(photos and str(prompt or "").strip()))


def voice_rows(v): return [[k, val, E.gender_of(val)] for k, val in v.items()]


def assign_voice(person, preset, v):
    v = dict(v)
    if person and preset:
        v[person] = preset
    return v, voice_rows(v)


def preview_voice(preset, text, tts_label, fallback, openai_key, eleven_key, tts_model):
    try:
        cfg = E.Settings(tts=TTS[tts_label], tts_fallback=fallback, openai_key=openai_key, eleven_key=eleven_key,
                         openai_tts_model=tts_model)
        out, note = E.synthesize(cfg, text or "Hello, this is how I sound.", preset,
                                 str(Path(tempfile.mkdtemp()) / "preview"))
        return out, f"▶ {preset}" + (f" — ⚠️ {note}" if note else "")
    except Exception as e:
        return None, f"❌ {e}"


def ls_defaults(mode):
    d = E.LS_DEFAULTS.get(LIPSYNC[mode])
    if not d:
        return gr.update(), gr.update(), gr.update(), gr.update()
    return d[0], d[1], d[2], json.dumps(d[3])


def hd_defaults(label):
    p = E.HD_PRESETS[label]
    return p["crf"], p["steps"]


def _phase_progress(start, span, elapsed, estimate):
    portion = min(max(elapsed, 0) / max(estimate, 1), 0.95)
    return start + span * portion


def _estimate_scene_seconds(cfg):
    if cfg.generator != "comfyui":
        return 180.0
    frames = cfg.fps * E.SCENE_SEC + 1
    # Calibrated from the local 2-second, 768x448, 20-step ComfyUI test render.
    return 33.0 * (frames / 49) * (cfg.gen_width * cfg.gen_height / (768 * 448)) * (cfg.steps / 20)


def check_faces(s, model, det):
    """Show what DeepFace sees in each uploaded photo before a long render."""
    if not s:
        return "Upload photos first."
    try:
        cfg = E.Settings(face_lock=True, face_model=model, face_detector=det)
        lines = ["| # | Name | DeepFace result |", "|---|---|---|"]
        for i, x in enumerate(s, 1):
            p = F.profile(x["path"], cfg)
            n = p["faces"]
            res = ("no face — treated as a place/object (no lip-sync)" if n == 0 else
                   F.describe(p).replace("Face reference: ", "✅ face found, ") +
                   (f" ⚠️ {n} faces: the largest is used" if n > 1 else ""))
            lines.append(f"| {i} | {x['name']} | {res} |")
        return "\n".join(lines)
    except Exception as e:
        return f"❌ {e}"


# ── photo manager ──
def pretty(p): return Path(p).stem.replace("_", " ").replace("-", " ").title()
def rows(s): return [[i + 1, Path(x["path"]).name, x["name"]] for i, x in enumerate(s)]
def gallery(s): return [(x["path"], f"Photo {i+1}: {x['name']}") for i, x in enumerate(s)]
def view(s): return s, rows(s), gallery(s)


def add_photos(files, s):
    have = {x["path"] for x in s}
    s = s + [{"path": f, "name": pretty(f)} for f in (files or []) if f not in have]
    return (*view(s), None)


def edit_names(df, s):
    s = [dict(x) for x in s]
    for i, v in enumerate(df.iloc[:, 2].tolist() if len(df) else []):
        if i < len(s):
            s[i]["name"] = str(v).strip()
    return s, gallery(s)


def bulk_name(s): return view([{**x, "name": pretty(x["path"])} for x in s])
def remove(i, s): return view([x for k, x in enumerate(s, 1) if k != int(i or 0)])


# ── pipeline ──
def settings_from(g) -> E.Settings:
    hd = E.HD_PRESETS[g("hd")]
    gen = E.RENDER_SIZES[g("gen_size")] or hd["gen"]
    mode = VOICE_MODES[g("voice_mode")]
    return E.Settings(
        director=DIRECTORS[g("director")], ollama_url=g("ollama_url"), ollama_model=g("ollama_model"),
        openai_key=g("openai_key"), openai_model=g("openai_model"),
        gemini_key=g("gemini_key"), gemini_model=g("gemini_model"),
        generator=GENERATORS[g("generator")], comfy_url=g("comfy_url"), comfy_workflow=g("comfy_wf"),
        fal_key=g("fal_key"), fal_model=g("fal_model"),
        replicate_key=g("rep_key"), replicate_model=g("rep_model"), replicate_image_key=g("rep_img"),
        voice_mode=mode, talk="off" if mode == "silent" else LIPSYNC[g("lipsync")], tts=TTS[g("tts")],
        tts_fallback=bool(g("fallback")), male_preset=g("male_preset"), female_preset=g("female_preset"),
        narrator_preset=g("narr_preset"), person_presets=dict(g("vstate")),
        scene_overrides=E.parse_overrides(g("overrides")), upload_audio=g("upload") or "",
        eleven_key=g("eleven_key"), openai_tts_model=g("tts_model"),
        ls_model=g("ls_model"), ls_image_key=g("ls_img"), ls_audio_key=g("ls_aud"),
        ls_expression=float(g("ls_expr")), ls_still=HEAD[g("ls_head")], ls_enhance=bool(g("ls_enh")),
        ls_extra=g("ls_extra") or "", talk_motion=bool(g("talk_motion")),
        face_lock=bool(g("face_lock")), face_model=g("face_model"), face_detector=g("face_det"),
        face_tries=int(g("face_tries")), face_min_match=float(g("face_min")),
        width=hd["width"], height=hd["height"], gen_width=gen[0], gen_height=gen[1], steps=int(g("steps")),
        crf=int(g("crf")), x264_preset=g("x264"), mbps=float(g("mbps") or 0), sharpen=bool(g("sharpen")),
        loudnorm=bool(g("loudnorm")))


def generate(d, C, progress=gr.Progress()):
    g = lambda k: d[C[k]]
    log = []

    def out(msg, vid=None, path=""):
        log.append(msg)
        print(msg.replace("**", ""), flush=True)  # same log in the terminal
        return "\n\n".join(log[-14:]), vid, path

    try:
        photos = [dict(x) for x in g("state")]
        for i, x in enumerate(g("df").iloc[:, 2].tolist() if len(g("df")) else []):
            if i < len(photos):
                photos[i]["name"] = str(x).strip()
        story_l = g("story").lower()
        for i, p in enumerate(photos, 1):  # "Photo 1", "Photo 2"... in the story = 1st, 2nd... uploaded photo
            if p["name"].lower() not in story_l and re.search(rf"\bphoto\s*{i}\b", story_l):
                p["name"] = f"Photo {i}"
        names = [p["name"] for p in photos]
        if len(photos) < 1:
            raise ValueError("No photos are loaded in this Studio session. Upload at least one photo, then try again.")
        if "" in names or len(set(n.lower() for n in names)) != len(names):
            raise ValueError("Every photo needs a unique, non-empty name.")
        if not g("story").strip(): raise ValueError("Enter a prompt before generating.")
        fname = (g("fname").strip() or "final_2min_video.mp4")
        fname = fname if fname.lower().endswith(".mp4") else fname + ".mp4"

        V.check_ffmpeg()
        root, clips_dir = V.prepare_dirs(g("folder"))
        cfg = settings_from(g)
        if cfg.generator == "ffmpeg":
            yield out("⚠️ FFmpeg Test Mode only pans and zooms the photo; select ComfyUI, Fal.ai, or Replicate "
                      "for genuine AI-generated facial and body motion.")
        n_render = E.N_SCENES
        E.check_backend(cfg)
        stage = {"start": 0.0, "span": 0.0, "estimate": 60.0}

        def wait_progress(secs, what):
            frac = _phase_progress(stage["start"], stage["span"], secs, stage["estimate"])
            progress(frac, desc=f"{what} — {int(secs // 60)}m{int(secs % 60):02d}s elapsed")

        cfg.on_wait = wait_progress
        missing = [nm for nm in names if nm.lower() not in g("story").lower()]
        if missing:
            yield out("⚠️ Your story never mentions: " + ", ".join(f"**{m}**" for m in missing) +
                      ". Rename each photo (Name column) to the name you use in the story, e.g. Alex or Maria — "
                      "otherwise the Director can't tell who is who.")
        yield out(f"📁 Output: `{root}` — 🎬 {g('hd')} ({cfg.width}×{cfg.height}, AI render "
                  f"{cfg.gen_width}×{cfg.gen_height}, {'%.0f Mbps' % cfg.mbps if cfg.mbps else f'CRF {cfg.crf}'})")
        progress(0.0, desc="Extracting identities")

        def identity_progress(i, count, name):
            stage.update(start=0.08 * (i - 1) / count, span=0.08 / count, estimate=60.0)
            progress(stage["start"], desc=f"Analysing photo {i}/{count}: {name}")

        master = E.extract_identities(
            cfg, photos, identity_progress)
        (root / "characters.json").write_text(json.dumps(master, indent=2))
        yield out(f"🧬 Identified {len(master)} assets: {', '.join(master)}")
        if any(m.get("text_only_director") for m in master.values()):
            yield out(f"ℹ️ {cfg.ollama_model} reads text only, so it doesn't look at the photos (that's fine: the video "
                      "model still uses your real photos). Describe each person in the story for better scenes.")
        for nm, m in master.items():
            if m.get("vision_error"):
                yield out(f"⚠️ The Director couldn't read the photo **{nm}**: {m['vision_error']} — it only knows "
                          "the name. Check `ollama list` shows a vision model (llama3.2-vision), or use OpenAI/Gemini.")
        refs = {}
        if cfg.face_lock:
            total = len(master)
            for i, (nm, m) in enumerate(master.items(), 1):
                progress(0.08 + 0.02 * (i - 1) / total, desc=f"Checking face reference {i}/{total}: {nm}")
                refs[nm] = F.reference(m["file_path"], cfg) if E.has_face(m) else None
                progress(0.08 + 0.02 * i / total, desc=f"Checked face reference {i}/{total}: {nm}")
            yield out("🧑 Face lock: " + ", ".join(
                f"{nm} {'✓' if refs[nm] is not None else '— no face'}" for nm in master))

        stage.update(start=0.10, span=0.05, estimate=60.0)
        progress(0.10, desc="Writing 24-scene storyboard")
        scenes = E.build_storyboard(cfg, master, g("story"))
        (root / "storyboard.json").write_text(json.dumps(scenes, indent=2))
        E.unload_llm(cfg)  # give the GPU back to ComfyUI
        cast = E.voice_cast(cfg, master, scenes, g("story"))
        (root / "voices.json").write_text(json.dumps(cast, indent=2))
        yield out("🎬 Storyboard ready (24 × 5s)." + (
            " 🗣 Voices: " + ", ".join(f"{k} → {v}" for k, v in cast.items()) if cast else
            " 🎵 Using your uploaded audio." if cfg.voice_mode == "upload" else " 🔇 Silent."))

        clips, wavs, prev, prev_name = [], [], None, None
        t0 = __import__("time").time()
        scene_estimate = _estimate_scene_seconds(cfg)
        for sc in scenes[:n_render]:
            n, name = sc["scene_number"], sc["referenced_name"]
            frac = 0.15 + 0.75 * (n - 1) / n_render
            scene_span = 0.75 / n_render
            last_print = [0]

            def waiting(secs, what, n=n, frac=frac, last_print=last_print):
                progress(_phase_progress(frac, scene_span, secs, scene_estimate),
                         desc=f"Scene {n}/{n_render}: {what} — {int(secs // 60)}m{int(secs % 60):02d}s elapsed")
                if secs - last_print[0] >= 30:
                    last_print[0] = secs
                    print(f"   … scene {n}: {what}, {int(secs)}s so far", flush=True)
            cfg.on_wait = waiting
            progress(frac, desc=f"Rendering scene {n}/{n_render}")
            ref, anchor = refs.get(name), ""
            if sc["continue_from_previous"] and prev and prev_name == name:  # only chain the same person/place
                start = V.last_frame(prev, str(clips_dir / f"scene_{n:02d}_start.png"))
                if ref is not None and F.drifted(start, ref, cfg):  # don't build on a face that already drifted
                    start, anchor = master[name]["file_path"], " ↺ restarted from photo (face drifted)"
            else:
                start = master[name]["file_path"]
            stem = str(clips_dir / f"scene_{n:02d}")

            # ── this scene's sound: exactly SCENE_SEC of speech / uploaded audio / silence ──
            audio, said, notes, speaking = None, "", [], False
            if cfg.voice_mode == "upload":
                audio = V.slice_audio(cfg.upload_audio, (n - 1) * E.SCENE_SEC, E.SCENE_SEC, stem + "_voice.wav")
                speaking = V.has_speech(audio)
                said = " 🎵 uploaded audio" if speaking else ""
            elif cfg.talk != "off":
                line, who = sc["dialogue"], name
                if not line and g("narrate") and sc["narration"]:
                    line, who = sc["narration"], "Narrator"  # narrator reads the scene when nobody speaks
                preset = E.scene_preset(cfg, sc, who, cast) if line else None
                if preset:
                    try:
                        raw, tnote = E.synthesize(cfg, line, preset, stem + "_tts", sc["emotion"])
                        audio, fnote = V.fit_audio(raw, stem + "_voice.wav", E.SCENE_SEC)
                        notes += [x for x in (tnote, fnote) if x]
                        speaking = who != "Narrator"
                        said = f" 🗣 {who} ({preset}): “{line}”"
                    except Exception as e:
                        notes.append(f"no voice for this scene: {str(e)[:160]}")
                if audio is None:
                    audio = V.silence(stem + "_voice.wav", E.SCENE_SEC)

            face = E.has_face(master[name])
            talking_face = speaking and face  # lip-sync only on faces; never on a house or a car
            talk_prompt = E.speaking_prompt(sc["emotion"]) if talking_face and cfg.talk_motion else ""
            prev, note, check = E.generate_clip(cfg, start, sc["video_prompt"], stem, audio,
                                                lipsync=talking_face, face_ref=ref, talk_prompt=talk_prompt)
            clips.append(prev)
            if audio:
                wavs.append(audio)
            prev_name = name
            notes = [note] + notes if note else notes
            took = __import__("time").time() - t0
            eta = took / n * (n_render - n)
            yield out(f"✅ Scene {n}/{n_render} — {name}{said}{anchor}{F.summary(check)}" +
                      (f" ⚠️ {'; '.join(notes)}" if notes else "") +
                      (f"  ⏱ ~{int(eta // 60)} min left" if n < n_render else ""))

        progress(0.92, desc="Stitching final HD video")
        final = V.concat(clips, str(root / fname), cfg.q(), wavs if len(wavs) == len(clips) else None, cfg.loudnorm)
        preview = Path(tempfile.mkdtemp()) / fname
        shutil.copy(final, preview)
        progress(1.0, desc="Done")
        yield out(f"🎉 **Saved:** `{final}` ({cfg.width}×{cfg.height})", str(preview), str(final))
    except Exception as e:
        traceback.print_exc()
        yield out(f"❌ {e}")


# ── UI ──
ALL_PRESETS = E.presets_for()
with gr.Blocks(title="Story Video Studio") as demo:
    gr.Markdown("# 🎥 Story Video Studio\nNamed photos + story → continuous 2-minute HD MP4 with human voices.")
    state = gr.State([])
    vstate = gr.State({})
    with gr.Row():
        with gr.Column(scale=3):
            up = gr.File(label="Add photos (repeat as often as you like — no limit)", file_count="multiple",
                         file_types=["image"], type="filepath")
            df = gr.Dataframe(headers=["#", "File", "Name (editable)"], datatype=["number", "str", "str"],
                              column_count=(3, "fixed"), interactive=True, static_columns=[0, 1], label="Photos & names")
            with gr.Row():
                bulk = gr.Button("Bulk Auto-Name from Filenames")
                rm_i = gr.Number(label="Photo # to remove", precision=0, minimum=0, value=0)
                rm = gr.Button("Remove")
                clr = gr.Button("Clear all")
            gal = gr.Gallery(label="Previews", columns=6, height=260, object_fit="cover")
            story = gr.Textbox(label="Story / video prompt (use your photo names; tag voices like 'Alex (male)')",
                               lines=6, placeholder='Alex (male) meets Maria (female) at the Beach House at sunset. '
                                                   'Alex says "I never thought I would see you again."')
            with gr.Row():
                folder = gr.Textbox(label="Output folder path", value=env("OUTPUT_DIR", str(Path.home() / "Videos" / "StoryVideo")))
                fname = gr.Textbox(label="Output filename", value="final_2min_video.mp4")
            go = gr.Button("🚀 Generate 2-Minute HD Video", variant="primary", interactive=False)
            gr.Markdown("Generates all 24 scenes for a 120-second video and saves it in the selected output folder. "
                        "Realistic local AI rendering can take longer than 2 minutes; speed depends on your GPU "
                        "and model. Use `python doctor.py --render` to estimate your local render time.")
            status = gr.Markdown("Ready.")
            video = gr.Video(label="Preview")
            saved = gr.Textbox(label="Saved file path", interactive=False)

        with gr.Column(scale=2):
            with gr.Accordion("🎬 HD video quality", open=True):
                hd = gr.Radio(list(E.HD_PRESETS), value=env("HD_PRESET", "720p HD"), label="Output resolution")
                gen_size = gr.Dropdown(list(E.RENDER_SIZES), value="Auto (from quality preset)",
                                       label="AI render size (ComfyUI) — bigger = sharper but slower / more VRAM")
                with gr.Row():
                    steps = gr.Slider(10, 60, value=E.HD_PRESETS[env("HD_PRESET", "720p HD")]["steps"], step=1,
                                      label="Render steps (more = cleaner, slower)")
                    crf = gr.Slider(12, 28, value=int(env("VIDEO_CRF", E.HD_PRESETS[env("HD_PRESET", "720p HD")]["crf"])),
                                    step=1, label="CRF (lower = sharper, bigger file)")
                with gr.Row():
                    x264 = gr.Dropdown(["medium", "slow", "slower"], value=env("VIDEO_PRESET", "slow"), label="Encoder speed")
                    mbps = gr.Number(value=float(env("VIDEO_BITRATE_MBPS", "0")), label="Target bitrate Mbps (0 = use CRF)")
                with gr.Row():
                    sharpen = gr.Checkbox(value=on("VIDEO_SHARPEN"), label="Sharpen upscaled clips")
                    loudnorm = gr.Checkbox(value=on("AUDIO_LOUDNORM"), label="Even out speech loudness")

            with gr.Accordion("🗣 Voices (male / female)", open=True):
                voice_mode = gr.Radio(list(VOICE_MODES), value=pick(VOICE_MODES, env("VOICE_MODE", "auto"), "Auto from Prompt"),
                                      label="Voice gender / persona")
                tts = gr.Radio(list(TTS), value=pick(TTS, env("TTS_ENGINE", "edge"), list(TTS)[0]), label="Voice engine")
                fallback = gr.Checkbox(value=on("TTS_FALLBACK"), label="If the engine fails, fall back to free voices (same gender)")
                with gr.Row():
                    male_preset = gr.Dropdown(E.presets_for("male"), value=env("MALE_PRESET", "Deep Male"), label="Male voice")
                    female_preset = gr.Dropdown(E.presets_for("female"), value=env("FEMALE_PRESET", "Calm / Clear Female"),
                                                label="Female voice")
                sample = gr.Textbox(label="Preview text", value="No way, uncle! What is going on here?")
                with gr.Row():
                    prev_m = gr.Button("▶ Preview male")
                    prev_f = gr.Button("▶ Preview female")
                prev_audio = gr.Audio(label="Preview", type="filepath")
                prev_note = gr.Markdown()
                gr.Markdown("**Per person** (overrides the above; others are cast automatically, each with a different voice)")
                with gr.Row():
                    person = gr.Dropdown(["Narrator"], label="Person / photo name", value=None)
                    person_preset = gr.Dropdown(ALL_PRESETS, value=ALL_PRESETS[0], label="Voice preset")
                with gr.Row():
                    prev_p = gr.Button("▶ Preview")
                    assign_btn = gr.Button("✔ Assign to person")
                vtable = gr.Dataframe(headers=["Person", "Voice", "Gender"], interactive=False, label="Assigned voices")
                overrides = gr.Textbox(label="Per-scene voice overrides (optional)", lines=2,
                                       placeholder="3=Female, 6-8=Deep Male, 12=Silent")
                with gr.Row():
                    narrate = gr.Checkbox(label="Narrator reads the scene when nobody speaks", value=False)
                    narr_preset = gr.Dropdown(ALL_PRESETS, value=env("NARRATOR_PRESET", "Calm Narrator Male (UK)"),
                                              label="Narrator voice")
                upload = gr.Audio(label="Upload Audio mode: your voice/dialogue track (cut into 5-second scenes)",
                                  type="filepath")
                eleven_key = gr.Textbox(label="ElevenLabs API key", type="password", value=env("ELEVENLABS_API_KEY", ""))
                tts_model = gr.Textbox(label="OpenAI TTS model", value=env("OPENAI_TTS_MODEL", "gpt-4o-mini-tts"))

            with gr.Accordion("👄 Lip-sync & facial expression", open=True):
                lipsync = gr.Radio(list(LIPSYNC), value=pick(LIPSYNC, env("LIPSYNC", "voiceover"), list(LIPSYNC)[0]),
                                   label="Mouth movement")
                ls_expr = gr.Slider(0.0, 2.0, value=1.0, step=0.1, label="Facial expression strength")
                ls_head = gr.Radio(list(HEAD), value=list(HEAD)[0], label="Head motion")
                ls_enh = gr.Checkbox(value=True, label="Face enhancer (GFPGAN): sharper HD mouth, teeth and eyes")
                talk_motion = gr.Checkbox(value=True, label="Voice-over mode: ask the video model for natural speaking motion")
                ls_model = gr.Textbox(label="Lip-sync model (cloud)", value="fal-ai/sadtalker")
                with gr.Row():
                    ls_img = gr.Textbox(label="Image input key", value="source_image_url")
                    ls_aud = gr.Textbox(label="Audio input key", value="driven_audio_url")
                ls_extra = gr.Textbox(label="Extra lip-sync inputs (JSON)", value=json.dumps(E.LS_DEFAULTS["fal"][3]))

            with gr.Accordion("🧑 Face lock (DeepFace)", open=False):
                gr.Markdown("Adds identity-preserving motion guidance to AI prompts, checks rendered frames against "
                            "each person's photo, and retries scenes where the face drifts. This is not face swapping "
                            "and cannot guarantee a perfect match. Needs `pip install deepface tf-keras`.")
                face_lock = gr.Checkbox(label="Face lock on", value=on("FACE_LOCK"))
                with gr.Row():
                    face_model = gr.Dropdown(F.MODELS, value=env("FACE_MODEL", "ArcFace"), label="Face model")
                    face_det = gr.Dropdown(F.DETECTORS, value=env("FACE_DETECTOR", "retinaface"), label="Face detector")
                face_tries = gr.Slider(1, 4, value=2, step=1, label="Max renders per scene (cloud retries cost money)")
                face_min = gr.Slider(0.33, 1.0, value=0.66, step=0.01, label="Share of frames that must match")
                face_btn = gr.Button("🔍 Check faces in my photos")
                face_info = gr.Markdown()

            with gr.Accordion("⚙️ Engine settings", open=False):
                director = gr.Radio(list(DIRECTORS), value="Ollama (Local Vision)", label="Director Brain")
                ollama_url = gr.Textbox(label="Ollama URL", value=env("OLLAMA_URL", "http://localhost:11434"))
                ollama_model = gr.Textbox(label="Ollama vision model", value=env("OLLAMA_MODEL", "llama3.2-vision"))
                openai_key = gr.Textbox(label="OpenAI API key (Director + OpenAI TTS)", type="password", value=env("OPENAI_API_KEY", ""))
                openai_model = gr.Textbox(label="OpenAI model", value=env("OPENAI_MODEL", "gpt-4o"))
                gemini_key = gr.Textbox(label="Gemini API key", type="password", value=env("GEMINI_API_KEY", ""))
                gemini_model = gr.Textbox(label="Gemini model", value=env("GEMINI_MODEL", "gemini-2.0-flash"))
                generator = gr.Radio(list(GENERATORS), value=pick(GENERATORS, env("GENERATOR", "comfyui"), "ComfyUI (Local)"),
                                     label="Video Generator")
                comfy_url = gr.Textbox(label="ComfyUI URL", value=env("COMFY_URL", "http://127.0.0.1:8188"))
                comfy_wf = gr.Textbox(label="ComfyUI workflow (API-format JSON)", value=env("COMFY_WORKFLOW", "workflows/ltxv_i2v_api.json"))
                gr.Markdown("For genuine AI motion choose ComfyUI, Fal.ai, or Replicate. FFmpeg Test Mode only pans "
                            "and zooms the photo; output upscaling cannot restore detail missing from the AI render.")
                fal_key = gr.Textbox(label="Fal.ai key", type="password", value=env("FAL_KEY", ""))
                fal_model = gr.Textbox(label="Fal.ai model", value=env("FAL_MODEL", "fal-ai/kling-video/v1.6/standard/image-to-video"))
                rep_key = gr.Textbox(label="Replicate token", type="password", value=env("REPLICATE_API_TOKEN", ""))
                rep_model = gr.Textbox(label="Replicate model", value=env("REPLICATE_MODEL", "kwaivgi/kling-v1.6-standard"))
                rep_img = gr.Textbox(label="Replicate image input key", value=env("REPLICATE_IMAGE_KEY", "start_image"))

    up.upload(add_photos, [up, state], [state, df, gal, up])
    df.change(edit_names, [df, state], [state, gal])
    bulk.click(bulk_name, state, [state, df, gal])
    rm.click(remove, [rm_i, state], [state, df, gal])
    clr.click(lambda: view([]), None, [state, df, gal])

    hd.change(hd_defaults, hd, [crf, steps])
    lipsync.change(ls_defaults, lipsync, [ls_model, ls_img, ls_aud, ls_extra])
    state.change(people_update, state, person)
    state.change(generation_ready, [state, story], go)
    story.change(generation_ready, [state, story], go)
    assign_btn.click(assign_voice, [person, person_preset, vstate], [vstate, vtable])
    pv = [sample, tts, fallback, openai_key, eleven_key, tts_model]
    prev_m.click(preview_voice, [male_preset, *pv], [prev_audio, prev_note])
    prev_f.click(preview_voice, [female_preset, *pv], [prev_audio, prev_note])
    prev_p.click(preview_voice, [person_preset, *pv], [prev_audio, prev_note])
    face_btn.click(check_faces, [state, face_model, face_det], face_info)

    C = dict(state=state, df=df, story=story, folder=folder, fname=fname,
             hd=hd, gen_size=gen_size, steps=steps, crf=crf, x264=x264, mbps=mbps, sharpen=sharpen, loudnorm=loudnorm,
             voice_mode=voice_mode, tts=tts, fallback=fallback, male_preset=male_preset, female_preset=female_preset,
             vstate=vstate, overrides=overrides, narrate=narrate, narr_preset=narr_preset, upload=upload,
             eleven_key=eleven_key, tts_model=tts_model,
             lipsync=lipsync, ls_expr=ls_expr, ls_head=ls_head, ls_enh=ls_enh, talk_motion=talk_motion,
             ls_model=ls_model, ls_img=ls_img, ls_aud=ls_aud, ls_extra=ls_extra,
             face_lock=face_lock, face_model=face_model, face_det=face_det, face_tries=face_tries, face_min=face_min,
             director=director, ollama_url=ollama_url, ollama_model=ollama_model, openai_key=openai_key,
             openai_model=openai_model, gemini_key=gemini_key, gemini_model=gemini_model, generator=generator,
             comfy_url=comfy_url, comfy_wf=comfy_wf, fal_key=fal_key, fal_model=fal_model, rep_key=rep_key,
             rep_model=rep_model, rep_img=rep_img)

    def run(d, progress=gr.Progress()):
        yield from generate(d, C, progress)

    go.click(run, set(C.values()), [status, video, saved])

if __name__ == "__main__":
    demo.queue().launch()