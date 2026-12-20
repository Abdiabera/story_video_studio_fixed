"""FFmpeg helpers: folders, frame chaining, HD normalising/encoding, speech timing, final assembly.

Audio sync rule: every scene gets a WAV that is *exactly* SCENE_SEC long (speech, uploaded audio or silence).
The final film joins the video streams without re-encoding and joins the WAVs sample-exactly, then encodes
the audio to AAC once. Encoding AAC per clip and joining those adds a few ms of padding per clip, which
drifts by about half a second over 24 clips; this way it can't drift.
"""
import base64, mimetypes, os, re, shutil, subprocess, uuid
from dataclasses import dataclass
from pathlib import Path

try:  # optional: bundled FFmpeg via `pip install static-ffmpeg`
    import static_ffmpeg; static_ffmpeg.add_paths()
except Exception:
    pass

SR = 48000  # audio sample rate used everywhere


@dataclass
class Quality:
    width: int = 1280
    height: int = 720
    fps: int = 24
    crf: int = 16            # lower = sharper/bigger (14-18 is visually lossless for most footage)
    preset: str = "slow"     # x264 speed: medium | slow | slower
    mbps: float = 0.0        # > 0 = target bitrate in Mbit/s instead of CRF
    sharpen: bool = True     # light sharpening when a clip is upscaled


def run(cmd):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{cmd[0]} failed:\n{p.stderr[-1000:]}")
    return p


def check_ffmpeg():
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg not found on PATH. Install it (see README) and restart.")


def prepare_dirs(folder: str):
    """Create output + clips folders and verify write permission."""
    root = Path(os.path.expanduser(folder.strip()))
    os.makedirs(root, exist_ok=True)
    clips = root / "clips"
    os.makedirs(clips, exist_ok=True)
    probe = root / f".write_test_{uuid.uuid4().hex}"
    try:
        probe.write_text("ok")
        probe.unlink()
    except OSError as e:
        raise PermissionError(f"Cannot write to '{root}': {e}")
    return root, clips


def b64(path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def mime(path) -> str:
    p = str(path).lower()
    if p.endswith(".wav"):
        return "audio/wav"
    if p.endswith(".mp3"):
        return "audio/mpeg"
    return mimetypes.guess_type(p)[0] or "image/png"


def data_uri(path) -> str:
    return f"data:{mime(path)};base64,{b64(path)}"


def _probe(path) -> str:
    return subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr


def video_size(path):
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", _probe(path))
    return (int(m[1]), int(m[2])) if m else None


def audio_duration(path) -> float:
    """Duration in seconds (parsed from ffmpeg output, no ffprobe needed)."""
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", _probe(path))
    if not m:
        raise RuntimeError(f"Cannot read duration of {path}")
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])


# ───────────────────────── video ─────────────────────────
def venc(q: Quality) -> list:
    """H.264 High profile, BT.709 HD colour tags, CRF or target-bitrate rate control."""
    rate = (["-b:v", f"{q.mbps}M", "-maxrate", f"{q.mbps * 1.5:.1f}M", "-bufsize", f"{q.mbps * 2:.1f}M"]
            if q.mbps and q.mbps > 0 else ["-crf", str(q.crf)])
    return ["-c:v", "libx264", "-preset", q.preset, *rate, "-profile:v", "high", "-pix_fmt", "yuv420p",
            "-g", str(q.fps * 2), "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv"]


def last_frame(clip, out):
    """Grab the final frame of a clip (lossless PNG) to seed the next clip."""
    run(["ffmpeg", "-y", "-sseof", "-0.1", "-i", clip, "-frames:v", "1", out])
    return out


def frame_at(clip, t, out):
    """Grab one frame at t seconds (used by the face check)."""
    run(["ffmpeg", "-y", "-ss", f"{t:.2f}", "-i", clip, "-frames:v", "1", out])
    return out


def _fit_graph(src_size, q: Quality) -> str:
    """Filter graph from [0:v] to [v]: fill the HD frame. Footage that's already about the right shape is
    cropped to fill; very different shapes (a square talking-head, a portrait photo) are centred over a
    blurred copy of themselves instead of black bars, so faces are never cut off."""
    w, h = q.width, q.height
    sw, sh = src_size or (w, h)
    upscale = max(w / sw, h / sh)
    fill = f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}"
    if abs((sw / sh) / (w / h) - 1) <= 0.12:
        graph = f"[0:v]{fill}"
    else:
        bw, bh = w // 16 * 2, h // 16 * 2  # blur at 1/8 size: cheap and smooth
        graph = (f"[0:v]split[a][b];[a]scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},"
                 f"boxblur=4,scale={w}:{h}[bg];[b]scale={w}:{h}:force_original_aspect_ratio=decrease:"
                 f"flags=lanczos[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2")
        upscale = min(w / sw, h / sh)
    if q.sharpen and upscale > 1.15:
        graph += ",unsharp=5:5:0.6:5:5:0"
    return graph


def normalize(src, dst, q: Quality, secs):
    """Force every clip to identical HD size/fps/frame count/encoder settings, so the final join can copy
    the video without re-encoding (no second generation of quality loss)."""
    frames = int(round(secs * q.fps))
    graph = (_fit_graph(video_size(src), q) +
             f",fps={q.fps},tpad=stop_mode=clone:stop_duration={secs},setsar=1,"
             "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[v]")
    run(["ffmpeg", "-y", "-i", src, "-filter_complex", graph, "-map", "[v]", "-frames:v", frames, "-an",
         *venc(q), dst])
    return dst


def image_to_clip(img, dst, secs, q: Quality):
    """FFmpeg Test Mode: slow Ken Burns zoom on the reference image, rendered at the HD size."""
    w, h, frames = q.width, q.height, int(round(secs * q.fps))
    vf = (f"scale={w*2}:{h*2}:force_original_aspect_ratio=increase:flags=lanczos,crop={w*2}:{h*2},"
          f"zoompan=z='min(zoom+0.0015,1.3)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}"
          f":fps={q.fps},format=yuv420p")
    run(["ffmpeg", "-y", "-loop", "1", "-i", img, "-vf", vf, "-frames:v", frames, *venc(q), dst])
    return dst


# ───────────────────────── speech / audio ─────────────────────────
def _exact(secs):
    """Pad/cut by sample count (not timestamps), so every scene WAV is exactly secs*48000 samples long."""
    n = int(round(secs * SR))
    return f"asetpts=N/SR/TB,apad=whole_len={n},atrim=end_sample={n}"


def _wav_out():
    return ["-ar", SR, "-ac", "2", "-c:a", "pcm_s16le"]


def fit_audio(src, dst, secs, lead=0.15, max_speed=1.3):
    """Place a spoken line in a scene: short lead-in, gentle speed-up (max 1.3x, still natural) if it's too
    long, soft fade at the cut, padded to exactly `secs`. -> (wav, note)"""
    room = secs - lead - 0.1
    d = audio_duration(src)
    af, note = [], ""
    if d > room:
        speed = min(d / room, max_speed)
        af.append(f"atempo={speed:.3f}")
        if d / room > max_speed:
            note = f"line too long for {secs}s, last {d / max_speed - room:.1f}s cut; shorten it"
    af += [f"aresample={SR}", "aformat=channel_layouts=stereo", f"adelay={int(lead * 1000)}:all=1", _exact(secs),
           f"afade=t=out:st={secs - 0.08:.2f}:d=0.08"]
    run(["ffmpeg", "-y", "-i", src, "-af", ",".join(af), *_wav_out(), dst])
    return dst, note


def silence(dst, secs):
    run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=stereo", "-af", _exact(secs), *_wav_out(), dst])
    return dst


def slice_audio(src, start, secs, dst):
    """Cut [start, start+secs) out of an uploaded track, padded with silence to exactly `secs`."""
    run(["ffmpeg", "-y", "-ss", f"{start}", "-i", src, "-af",
         f"aresample={SR},aformat=channel_layouts=stereo,{_exact(secs)}", *_wav_out(), dst])
    return dst


def mean_volume(path) -> float:
    p = subprocess.run(["ffmpeg", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = re.search(r"mean_volume:\s*(-?[\d.]+|-inf) dB", p.stderr)
    return -99.0 if not m or m[1] == "-inf" else float(m[1])


def has_speech(path, floor_db=-45.0) -> bool:
    return mean_volume(path) > floor_db


def add_audio(video, wav, out, secs):
    """Mux a scene's WAV onto its clip (per-clip preview files; the final film re-joins the WAVs itself)."""
    run(["ffmpeg", "-y", "-i", video, "-i", wav, "-map", "0:v", "-map", "1:a", "-t", f"{secs}",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", SR, out])
    return out


def _list_file(paths, out):
    lst = Path(out)
    lst.write_text("".join("file '{}'\n".format(str(Path(c).resolve()).replace("'", "'\\''")) for c in paths))
    return lst


def concat(clips, out, q: Quality, wavs=None, loudnorm=True):
    """Join clips. Video: stream copy (clips share identical encoder settings); re-encode only if that fails.
    Audio: per-scene WAVs joined sample-exactly, loudness-levelled for speech, encoded to AAC once."""
    vl = _list_file(clips, Path(out).with_suffix(".videos.txt"))
    al = _list_file(wavs, Path(out).with_suffix(".audio.txt")) if wavs else None
    total = f"{audio_duration(clips[0]) * len(clips):.3f}" if clips else "0"
    ins = ["-f", "concat", "-safe", "0", "-i", vl] + (["-f", "concat", "-safe", "0", "-i", al] if al else [])
    aud = (["-map", "1:a", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11" if loudnorm else "anull",
            "-c:a", "aac", "-b:a", "256k", "-ar", SR] if al else [])
    try:
        try:
            run(["ffmpeg", "-y", *ins, "-map", "0:v", "-c:v", "copy", *aud, "-t", total,
                 "-movflags", "+faststart", out])
        except RuntimeError:
            run(["ffmpeg", "-y", *ins, "-map", "0:v", *venc(q), *aud, "-t", total, "-movflags", "+faststart", out])
    finally:
        vl.unlink(missing_ok=True)
        if al:
            al.unlink(missing_ok=True)
    return out
