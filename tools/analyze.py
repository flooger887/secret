"""Cut the song for the sun page and write sun/sync.js with curves that drive the animation.

Usage: python tools/analyze.py <original.mp3> [--print]

Writes sun/song.mp3 (the fragment with a reverb tail) and sun/sync.js.
Needs ffmpeg in PATH. Standard library only.
All curves are sampled at FPS frames per second and stored as integers 0..255.
"""
import json
import math
import subprocess
import sys
from array import array
from pathlib import Path

SR = 11025            # analysis sample rate, plenty for voice energy
FPS = 20              # curve resolution: one value per 50 ms
VOICE_START = 13.7    # seconds: the vocal enters here (first detected onset)
CHORUS_START = 27.0   # seconds: energy jump into the chorus

# The fragment ends right after "наши сшитые имена": the next phrase starts at 56.2.
CUT = 56.1
# Instead of a hard fade the last line is sent into a long reverb that rings out.
SEND_FROM, SEND_FULL = 53.6, 54.6   # reverb send fades in over the last sung line
DRY_FADE_FROM = 54.8                # the original fades out under the reverb...
TAIL = 4.5                          # ...and the reverb rings this long after the cut
REVERB_LEN = 5.0                    # length of the synthetic room (seconds)
RT60 = 5.0                          # seconds for the reverb to fall by 60 dB
WET_DB = 30                         # convolution comes out ~30 dB quieter, bring it back up
SONG_END = CUT + TAIL

# One word at a time, each starts on a vocal onset: Ты, моё, солнышко, Ясенька, then the full text.
PART_STARTS = [13.7, 20.45, 26.65, 41.05, 53.8]
FINAL_BURN_END = 55.0  # the full text is completely burnt in when the chorus ends
HOLD = 1.4             # seconds a finished word stays on screen before it leaves

ROOT = Path(__file__).resolve().parent.parent
OUT_JS = ROOT / "sun" / "sync.js"
OUT_SONG = ROOT / "sun" / "song.mp3"


def make_song(original):
    """Fragment + reverb tail. The reverb is pink noise with an exponential decay,
    convolved with the music - a cheap but natural sounding room."""
    decay = math.log(1000) / RT60   # amplitude exp(-decay*t) is -60 dB at RT60
    graph = (
        "[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,asplit=2[dry][send];"
        f"anoisesrc=d={REVERB_LEN}:c=pink:r=44100:a=0.5:s=11[nl];"
        f"anoisesrc=d={REVERB_LEN}:c=pink:r=44100:a=0.5:s=23[nr];"
        f"[nl][nr]join=inputs=2:channel_layout=stereo,volume='exp(-{decay:.4f}*t)':eval=frame[ir];"
        f"[send]volume='clip((t-{SEND_FROM})/{SEND_FULL - SEND_FROM},0,1)':eval=frame,"
        f"apad=pad_dur={TAIL}[sendp];"
        "[sendp][ir]afir=gtype=gn[wetraw];"
        f"[wetraw]highpass=f=150,lowpass=f=5000,volume={WET_DB}dB[wet];"
        f"[dry]afade=t=out:st={DRY_FADE_FROM}:d={CUT - DRY_FADE_FROM},apad=pad_dur={TAIL}[dryp];"
        f"[dryp][wet]amix=inputs=2:normalize=0:duration=first,"
        # the reverb on top of a loud chorus would clip: shave only the peaks, keep timing
        "alimiter=limit=0.93:level=false:latency=true,"
        f"afade=t=out:st={SONG_END - 1.2}:d=1.2,atrim=0:{SONG_END}[out]"
    )
    cmd = ["ffmpeg", "-v", "error", "-y", "-t", str(CUT), "-i", original,
           "-filter_complex", graph, "-map", "[out]", "-map_metadata", "-1",
           "-b:a", "128k", str(OUT_SONG)]
    subprocess.run(cmd, check=True)


def decode(song, pan):
    """Decode one mono mix (pan expression) limited to the vocal band."""
    cmd = [
        "ffmpeg", "-v", "error", "-t", str(CUT), "-i", song,
        "-af", f"pan=mono|c0={pan},highpass=f=200,lowpass=f=4000,aresample={SR}",
        "-f", "s16le", "-acodec", "pcm_s16le", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    samples = array("h")
    samples.frombytes(raw)
    return samples


def frame_rms(samples):
    n = SR // FPS
    out = []
    for i in range(0, len(samples) - n + 1, n):
        seg = samples[i:i + n]
        out.append(math.sqrt(sum(x * x for x in seg) / n))
    return out


def normalize(values, pct=0.95):
    """Scale so the given percentile becomes 1.0 (a few peaks may exceed 1)."""
    ref = sorted(values)[int(len(values) * pct)] or 1.0
    return [v / ref for v in values]


def smooth(values, attack, release):
    """Envelope follower: rises with `attack`, falls with `release` (0..1 per frame)."""
    out, level = [], 0.0
    for v in values:
        k = attack if v > level else release
        level += (v - level) * k
        out.append(level)
    return out


def find_onsets(env, min_gap=0.5):
    """Moments where the voice jumps up: a line starts or the chorus hits."""
    onsets, last = [], -10.0
    look_back = int(0.35 * FPS)
    for k in range(look_back, len(env)):
        t = k / FPS
        rise = env[k] - min(env[k - look_back:k])
        if rise > 0.28 and env[k] > 0.45 and t - last >= min_gap and t >= VOICE_START - 0.3:
            onsets.append((t, min(1.0, rise / 0.6)))
            last = t
    return onsets


def ramp(frames, start, end):
    """0 before start, rises at a constant speed, 1 from end on."""
    return [min(1.0, max(0.0, (k / FPS - start) / (end - start))) for k in range(frames)]


def part_windows():
    """Time plan of every part: when it shows up, grows roots, burns and leaves."""
    windows = []
    for i, start in enumerate(PART_STARTS):
        final = i == len(PART_STARTS) - 1
        end = SONG_END if final else PART_STARTS[i + 1]
        if i == 0:
            roots = (0.0, start)            # the intro is all about roots growing
        elif final:
            roots = (start, start + 0.6)    # roots shoot out fast for the finale
        else:
            roots = (start + 0.3, start + 1.6)
        burn_end = FINAL_BURN_END if final else end - HOLD
        windows.append({"show": 0.0 if i == 0 else start, "start": start, "end": end,
                        "roots": roots, "burn": (roots[1], burn_end)})
    return windows


def to_bytes(values):
    return [max(0, min(255, round(v * 255))) for v in values]


def main():
    original = sys.argv[1]
    make_song(original)
    print(f"wrote {OUT_SONG}")

    mid = frame_rms(decode(original, "0.5*c0+0.5*c1"))    # centre: voice + band
    side = frame_rms(decode(original, "0.5*c0-0.5*c1"))   # sides: the centred voice cancels out
    frames = int(SONG_END * FPS)
    mid += [0.0] * (frames - len(mid))                    # the reverb tail counts as silence
    side += [0.0] * (frames - len(side))
    loud = normalize(mid)
    # crude voice estimate: what is in the centre but not on the sides
    voice = normalize([max(0.0, m - 0.9 * s) for m, s in zip(mid, side)])
    voice_env = smooth(voice, attack=0.6, release=0.12)
    onsets = find_onsets(voice_env)
    # the chorus entry is the biggest moment of the fragment, make sure it flares
    if not any(abs(t - CHORUS_START) < 0.6 for t, _ in onsets):
        onsets.append((CHORUS_START, 1.0))
        onsets.sort()

    flare = [0.0] * frames
    for t0, strength in onsets:
        for k in range(int(t0 * FPS), frames):
            flare[k] += strength * math.exp(-(k / FPS - t0) / 0.45)
    flare = [min(1.0, f) for f in flare]

    # roots and fire move at a steady speed; the music only changes how bright they are
    windows = part_windows()
    roots, burn = [0.0] * frames, [0.0] * frames
    for i, w in enumerate(windows):
        r = ramp(frames, *w["roots"])
        b = ramp(frames, *w["burn"])
        last = i == len(windows) - 1
        for k in range(frames):
            if w["show"] <= k / FPS < (math.inf if last else w["end"]):
                roots[k], burn[k] = r[k], b[k]
    glow = [min(1.0, 0.2 + 0.45 * min(v, 1.2) + 0.7 * f) for v, f in zip(voice_env, flare)]

    loud_slow = smooth(loud, attack=0.05, release=0.02)
    sun = []
    for k in range(frames):
        t = k / FPS
        level = 0.0 if t < VOICE_START - 1 else 0.35 * min(loud_slow[k], 1.2)
        if t >= CHORUS_START:
            level += 0.35 * min(1.0, (t - CHORUS_START) / 2.0)   # sunrise at the chorus
        if t >= FINAL_BURN_END:
            # final bloom, then settle to a calm glow while the reverb rings out
            level = 0.35 + 0.65 * math.exp(-(t - FINAL_BURN_END) / 0.6)
        sun.append(min(1.0, level))

    data = {
        "fps": FPS,
        "end": round(SONG_END, 2),
        "parts": [[w["show"], w["start"], w["end"], w["burn"][1]] for w in windows],
        "roots": to_bytes(roots),
        "burn": to_bytes(burn),
        "glow": to_bytes(glow),
        "sun": to_bytes(sun),
        "onsets": [round(t, 2) for t, _ in onsets],
    }
    OUT_JS.write_text(
        "// Generated by tools/analyze.py - do not edit by hand.\n"
        f"const SYNC = {json.dumps(data, separators=(',', ':'))};\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT_JS} ({frames} frames, {len(onsets)} onsets)")

    if "--print" in sys.argv:
        print("onsets:", ", ".join(f"{t:.2f}({s:.2f})" for t, s in onsets))
        for k in range(0, frames, FPS // 2):
            t = k / FPS
            print(f"{int(t)//60}:{t%60:04.1f} roots {roots[k]:.2f} burn {burn[k]:.2f} "
                  f"glow {glow[k]:.2f} sun {sun[k]:.2f} {'*' * int(30 * glow[k])}")


if __name__ == "__main__":
    main()
