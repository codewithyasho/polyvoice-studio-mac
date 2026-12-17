"""Audio post-processing, mastering, effects, and multi-track stitching via FFmpeg."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def probe_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return 0.0
    try:
        info = json.loads(res.stdout)
        return round(float(info.get("format", {}).get("duration", 0.0)), 3)
    except Exception:
        return 0.0


def convert_audio_file(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-i", str(src), str(dst)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion error: {res.stderr[-400:]}")
    return dst


def apply_audio_effects(
    src: Path,
    dst: Path,
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
    preset: str = "none",
    normalize_lufs: bool = True,
    trim_silence: bool = False,
) -> dict[str, Any]:
    """Apply speed, pitch, studio EQ/reverb presets, silence trimming, and LUFS mastering."""
    filters: list[str] = []

    if trim_silence:
        filters.append("silenceremove=start_periods=1:start_threshold=-45dB:stop_periods=-1:stop_duration=0.3:stop_threshold=-45dB")

    # Pitch shift via asetrate + atempo compensation
    if abs(pitch_semitones) > 0.05:
        factor = 2.0 ** (pitch_semitones / 12.0)
        filters.append(f"asetrate=24000*{factor:.5f},aresample=24000")
        inv = 1.0 / factor
        # Chain atempo within [0.5, 2.0]
        while inv > 2.0:
            filters.append("atempo=2.0")
            inv /= 2.0
        while inv < 0.5:
            filters.append("atempo=0.5")
            inv *= 2.0
        filters.append(f"atempo={inv:.5f}")

    # Speed adjustment
    if abs(speed - 1.0) > 0.02:
        sp = max(0.5, min(2.0, speed))
        filters.append(f"atempo={sp:.4f}")

    # Studio EQ / FX presets
    if preset == "warm_podcast":
        filters.append("highpass=f=80,equalizer=f=180:t=q:w=1.2:g=3,equalizer=f=5500:t=q:w=1.5:g=2,acompressor=threshold=-18dB:ratio=3:attack=10:release=120")
    elif preset == "radio_broadcast":
        filters.append("highpass=f=100,equalizer=f=220:t=q:w=1.0:g=4,equalizer=f=3200:t=q:w=1.4:g=4,acompressor=threshold=-20dB:ratio=4.5:attack=5:release=80")
    elif preset == "telephone":
        filters.append("highpass=f=300,lowpass=f=3400,acompressor=threshold=-16dB:ratio=4")
    elif preset == "studio_reverb":
        filters.append("aecho=0.8:0.88:45:0.22")
    elif preset == "clean_voice":
        filters.append("highpass=f=85,lowpass=f=12000,afftdn=nf=-25")

    if normalize_lufs:
        filters.append("loudnorm=I=-14:TP=-1.5:LRA=11")

    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-i", str(src)]
    if filters:
        cmd.extend(["-af", ",".join(filters)])
    cmd.extend(["-ar", "24000", "-ac", "1", str(dst)])

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg audio FX error: {res.stderr[-500:]}")

    return {
        "path": str(dst),
        "duration": probe_duration(dst),
        "preset": preset,
    }


def stitch_audio_segments(
    segment_paths: list[Path],
    output_path: Path,
    gap_ms: int = 350,
    normalize_lufs: bool = True,
) -> dict[str, Any]:
    """Concatenate multiple voice clips with silence padding and optional loudness mastering."""
    if not segment_paths:
        raise ValueError("No audio segments to stitch.")

    tmp_dir = output_path.parent / f"_stitch_{output_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        gap_wav = tmp_dir / "gap.wav"
        if gap_ms > 0:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=24000:cl=mono",
                    "-t",
                    f"{gap_ms / 1000.0:.3f}",
                    "-c:a",
                    "pcm_s16le",
                    str(gap_wav),
                ],
                capture_output=True,
                check=True,
            )

        normalized_parts: list[Path] = []
        for idx, seg in enumerate(segment_paths):
            norm_seg = tmp_dir / f"seg_{idx:03d}.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(seg),
                    "-ar",
                    "24000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(norm_seg),
                ],
                capture_output=True,
                check=True,
            )
            normalized_parts.append(norm_seg)
            if gap_ms > 0 and idx < len(segment_paths) - 1:
                normalized_parts.append(gap_wav)

        concat_file = tmp_dir / "list.txt"
        concat_file.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in normalized_parts),
            encoding="utf-8",
        )

        raw_out = tmp_dir / "raw_stitched.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-c",
                "copy",
                str(raw_out),
            ],
            capture_output=True,
            check=True,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        if normalize_lufs:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(raw_out),
                    "-af",
                    "loudnorm=I=-14:TP=-1.5:LRA=11",
                    str(output_path),
                ],
                capture_output=True,
                check=True,
            )
        else:
            raw_out.replace(output_path)

        return {"path": str(output_path), "duration": probe_duration(output_path)}
    finally:
        for p in tmp_dir.glob("*"):
            p.unlink(missing_ok=True)
        tmp_dir.rmdir()
