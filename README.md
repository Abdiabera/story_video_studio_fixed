# Story Video Studio

Named photos + a story → a continuous 2-minute **HD (720p / 1080p)** MP4 with **male and female human voices**,
optional lip-sync, and a DeepFace face lock that keeps every person looking like themselves.

## Setup
1. **Python 3.10–3.12** and **FFmpeg** on PATH (`winget install ffmpeg` / `brew install ffmpeg` / `sudo apt install ffmpeg`).
2. `python -m venv .venv` then activate (`.venv\Scripts\activate` or `source .venv/bin/activate`).
3. `pip install -r requirements.txt`
4. `cp .env.example .env` (Windows: `copy .env.example .env`) and fill in only the keys you'll use.
5. `python app.py` → open http://127.0.0.1:7860

## Engines
- **Director (writes the 24-scene storyboard):** Ollama with a *vision* model (`ollama pull llama3.2-vision`),
  or an OpenAI / Gemini key.
- **Video, free and local:** ComfyUI (`--listen`) with an image-to-video workflow. The included
  `workflows/ltxv_i2v_api.json` uses LTX-Video 2B (`ltx-video-2b-v0.9.5.safetensors` + `t5xxl_fp16.safetensors`).
  To use your own: *Settings → Enable Dev mode → Save (API Format)* → save it as `workflows/ltxv_i2v_api.json`.
  The app patches the LoadImage node, the positive prompt (title it "Positive" if you have several), seeds,
  frame count, **render width/height and sampler steps**.
- **Video, cloud:** Fal.ai or Replicate key. For 1080p from Fal use `fal-ai/kling-video/v1.6/pro/image-to-video`.
- **FFmpeg Test Mode:** no AI video, slow zooms on your photos at full HD. Tests voices, lip-sync wiring and HD
  export for free.

## 🎬 HD video quality
| Preset | Final file | AI render size (ComfyUI) | Steps | CRF |
|---|---|---|---|---|
| Draft 480p (fast test) | 854×480 | 768×448 | 20 | 20 |
| 720p HD | 1280×720 | 1280×704 | 30 | 16 |
| 1080p Full HD | 1920×1080 | 1280×704 → Lanczos upscale + light sharpen | 40 | 15 |

- **AI render size** is the biggest factor in sharpness *and* speed/VRAM. If ComfyUI runs out of memory, choose
  `1024x576` or `768x448`; the output is still 720p/1080p, just softer.
- **CRF** 14–18 looks lossless; lower = sharper but bigger. Or set **Target bitrate** (e.g. 12 Mbps for 1080p,
  8 for 720p) for predictable file sizes.
- Output is H.264 High profile, BT.709 HD colour, AAC 256 kb/s 48 kHz, `faststart` for web playback.
- Clips that aren't 16:9 (a portrait photo, a square talking-head) are centred over a blurred copy of themselves
  instead of being cropped, so heads and chins are never cut off.
- Every clip is encoded once with the final settings and then joined **without re-encoding**, so there's no
  second round of quality loss.

**Balancing quality, faces and cost:** steps and render size → sharpness vs speed. Face lock "Max renders per
scene" → consistency vs time (and money on Fal/Replicate). "Still head" → steadier faces in lip-sync.

## 🗣 Voices
**Voice gender / persona**
- **Auto from Prompt**: each person gets one fixed voice for the whole film. Gender comes from your story
  (`Alex (male)`, `Maria (female)`, `Maria, his wife`), then from the Director, then from DeepFace on the photo.
  Two men get two different male voices.
- **Male Voice / Female Voice**: everyone speaks with male (or female) presets, still a different one per person.
- **Upload Audio**: your own recording is cut into 5-second pieces, one per scene (scene 1 = 0–5 s,
  scene 2 = 5–10 s, …). Pieces that contain sound are lip-synced on faces.
- **Silent**: no sound.

**Presets** (the same voice character on every engine):

| Preset | edge-tts (free) | OpenAI TTS | Windows |
|---|---|---|---|
| Deep Male | Christopher, slower, lower | onyx | male voice, slower |
| Warm / Friendly Male | Andrew | ballad | male voice |
| Energetic Male | Guy, faster, higher | ash | male voice, faster |
| Calm Narrator Male (UK) | Ryan (UK) | fable | male voice |
| Calm / Clear Female | Jenny | sage | female voice |
| Warm / Expressive Female | Aria | coral | female voice |
| Crisp / Announcer Female | Sonia (UK), faster | nova | female voice, faster |
| Bright / Young Female | Michelle, higher | shimmer | female voice |

ElevenLabs uses premade library voices by default. Replace any of them with `ELEVEN_VOICE_<PRESET>=<id>` in `.env`
(see `.env.example`), and add your own presets with `CUSTOM_VOICES`.

**Voice engines:** edge-tts (free, natural, needs internet) · Windows voices (free, offline, robotic) · OpenAI TTS
(`gpt-4o-mini-tts` also follows the scene's emotion) · ElevenLabs (most human). With *fallback* on, a missing key
or no internet falls back to edge-tts, then Windows, with the **same gender**, and the log says so. If no engine
works, that scene is silent and the render continues.

**Fine control**
- *Per person*: pick a name, pick a preset, ▶ Preview, ✔ Assign.
- *Per scene*: `3=Female, 6-8=Deep Male, 12=Silent` (scene numbers are in `storyboard.json` and in the log).
- *Narrator*: tick "Narrator reads the scene when nobody speaks" and pick its voice.
- Lines are timed to start 0.15 s into the scene. A line that's too long is sped up by at most 1.3× and then cut,
  with a warning in the log, so keep spoken lines to ~12 words per 5-second scene.

## 👄 Lip-sync & facial expression
- **Voice-over only** (free): the voice plays over the clip. With "natural speaking motion" ticked, the video
  model is asked for mouth and jaw movement and the scene's emotion, but the mouth is not synced to the words.
- **Fal.ai / Replicate SadTalker** (paid): the speech track drives the mouth, jaw and expression on the face.
  - *Facial expression strength* 0–2 (1 = natural; 1.3–1.5 = livelier).
  - *Head motion*: natural, or **still** (steadier face, best together with face lock).
  - *Face enhancer (GFPGAN)*: sharper mouth, teeth and eyes at HD.
  - *Extra inputs (JSON)*: any other model input. The defaults use `preprocess: full` (whole photo, not just a
    face crop) and `face_model_resolution: 512`.
  - Replicate: paste the real version id (`cjwbw/sadtalker:<version>` from replicate.com).
- Lip-sync only runs on photos where DeepFace finds a face. Places and objects get voice-over (or narration).
  Face lock still checks every lip-synced clip.

## 🧑 Face lock (DeepFace)
`pip install deepface tf-keras`. On first use DeepFace downloads its models (~100–300 MB) into `~/.deepface`.
When a face reference is available, the AI prompt asks for subtle natural facial motion while preserving that
person's identity. DeepFace checks 3 frames of every clip against the person's photo, retries a drifting scene (up
to "Max renders per scene") and keeps the best try. If a continuing shot has already drifted, the scene restarts
from the original photo. This guides and checks identity consistency; it is not face swapping and cannot guarantee
a perfect match. Click **🔍 Check faces in my photos** before a long render. TensorFlow runs on the CPU so ComfyUI
keeps the GPU (`FACE_ON_GPU=1` to change).

## ✅ Test a male voice and a female voice at HD
Use 2 photos with one clear face each, named `Alex` and `Maria` (edit the name column, or Bulk Auto-Name).

**1. Voice check (10 seconds, free)**
1. Open **🗣 Voices**. Engine: *edge-tts*. Male voice: *Deep Male*. Female voice: *Warm / Expressive Female*.
2. Click **▶ Preview male**, then **▶ Preview female**. You should hear a deep man, then a warm woman.
   (Offline? Pick *Windows built-in voices*.)

**2. Male voice at 1080p (free, ~2 minutes)**
1. 🎬 HD video quality: **1080p Full HD**. ⚙️ Engine settings → Video Generator: **FFmpeg Test Mode**.
2. 🗣 Voices → Voice gender / persona: **Male Voice**. 👄 Lip-sync: **Voice-over only**.
3. Story:
   ```
   Alex (male) stands on the balcony at sunset. Alex says "I have waited ten years for this moment."
   Alex smiles and says "Tonight, everything changes."
   ```
4. Output filename `test_male_1080p.mp4` → **Generate**.
5. Check: the log shows `🗣 Alex (Deep Male): "…"` and `Saved … (1920×1080)`. Play the file: a male voice,
   with every line starting at the beginning of its scene.

**3. Female voice at 1080p**
1. Voice gender / persona: **Female Voice** (preset *Warm / Expressive Female*, or try *Crisp / Announcer Female*).
2. Story:
   ```
   Maria (female) walks through the garden in the morning light. Maria says "Every flower here was planted by my mother."
   Maria laughs and says "And she still tells me I water them wrong."
   ```
3. Filename `test_female_1080p.mp4` → **Generate**. Log: `🗣 Maria (Warm / Expressive Female)`. Saved at 1920×1080.

**4. Both in one film (Auto)**: upload both photos, Voice gender: **Auto from Prompt**, story:
```
Alex (male) meets Maria (female) at the Beach House. Alex says "I never thought I would see you again."
Maria says "Neither did I." They walk inside together.
```
The log shows `🗣 Voices: Alex → Deep Male, Maria → Warm / Expressive Female`.

**5. Real AI video + lip-sync**: switch the generator to ComfyUI (or Fal.ai), Lip-sync to *Fal.ai SadTalker*,
paste your Fal key, Head motion *Still* and Face lock on, then run step 4 again. Each lip-synced scene's log shows
the voice, `🧑 face 3/3`, and any re-renders.

Check the file's specs (optional): `ffprobe -v error -show_entries stream=codec_type,width,height,duration -of compact test_male_1080p.mp4`
→ video 1920×1080, video and audio both 120.000 s.

## 🩺 It runs for a long time but no video appears
Run the checker in the same terminal/venv as the app (ComfyUI and Ollama running):
```
python doctor.py            # checks everything in ~30 s and tells you exactly what to fix
python doctor.py --render   # also renders one short clip and estimates how long your full film will take
```
Use `python doctor.py --render` for a **quick test** of one real AI-generated clip and a local render-time
estimate. The app itself always renders the full 24 scenes (120 seconds); the status line reports what it is
waiting for and the estimated time remaining. Local render time depends on your GPU and can greatly exceed the
two-minute video duration.

Common causes:
- **Photo names aren't used in the story.** Photos named `Screenshot 2026 12 14 031532` must be renamed (Name
  column) to the names your story uses, e.g. `Alex`, `Maria`. The app now warns you.
- **The Director can't read your photos** (`characters.json` descriptions say only "exactly as shown in the
  reference photo"). The log now shows the reason. Fix: `ollama pull llama3.2-vision` and set
  `OLLAMA_MODEL=llama3.2-vision`, or use OpenAI/Gemini. On a PC without a strong GPU, an 11B vision model is
  very slow: add `OLLAMA_TEXT_MODEL=llama3.2:3b` to `.env` so the storyboard uses the small, fast model.
- **ComfyUI is very slow or on the CPU.** A 5-second scene can take 5–30 minutes on a mid-range GPU, and hours on
  a CPU, × 24 scenes. `doctor.py --render` gives you the real number. Lower *AI render size* / *steps*, or use
  Fal.ai. A scene that takes longer than 30 minutes now stops with an explanation instead of waiting forever.
- **FFmpeg Test Mode** never makes real motion: it only zooms slowly into the photo. Real photo-to-video needs
  ComfyUI (with the LTX model files) or Fal.ai / Replicate.

## Usage & outputs
Upload photos (repeat uploads append) → name them → write the story using those names → choose quality and voices →
Generate. Outputs in the output folder: the final MP4; `clips/` (each scene's MP4 with its sound, plus the
`_voice.wav` used for the final mix); `storyboard.json`; `characters.json`; `voices.json` (who got which voice).
