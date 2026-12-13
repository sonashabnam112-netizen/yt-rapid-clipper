import json
import os
import re
import subprocess
import sys
import time
import cv2
import requests

BASE_NAME = os.environ["BASE_NAME"].strip()
CLIP_COUNT = int(os.environ.get("CLIP_COUNT", "10"))
VIDEO_FORMAT = os.environ.get("VIDEO_FORMAT", "vertical")
FRAMING_MODE = os.environ.get("FRAMING_MODE", "face_track")
CHAT_ID = os.environ.get("CHAT_ID", "")
BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]


def load_face_cascade():
    candidates = []
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        candidates.append(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    candidates.extend([
        "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
        "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
    ])
    for path in candidates:
        if os.path.exists(path):
            cascade = cv2.CascadeClassifier(path)
            if not cascade.empty():
                return cascade
    raise RuntimeError("haarcascade_frontalface_default.xml file nahi mili.")


FACE_CASCADE = load_face_cascade()


def notify_telegram(text):
    if BOT_TOKEN and CHAT_ID:
        try:
            requests.post(
                f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                json={"chat_id": CHAT_ID, "text": text[:4000]},
                timeout=10,
            )
        except Exception:
            pass


def parse_timestamp(val):
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if ":" in s:
        parts = [float(p) for p in s.split(":")]
        if len(parts) == 2:
            return parts[0] * 60.0 + parts[1]
        if len(parts) == 3:
            return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    return float(s)


def get_rclone_remote():
    res = subprocess.run(["rclone", "listremotes"], capture_output=True, text=True)
    remotes = [r.strip() for r in (res.stdout or "").splitlines() if r.strip()]
    if not remotes:
        raise RuntimeError("RCLONE_CONF mein koi remote nahi mila.")
    for r in remotes:
        if r.lower() in ("gdrive:", "drive:", "google:", "mydrive:"):
            return r
    return remotes[0]


def locate_input_videos_dir(remote):
    # 1. Check root input_videos directly
    chk = subprocess.run(["rclone", "lsf", f"{remote}input_videos"], capture_output=True, text=True)
    if chk.returncode == 0:
        return "input_videos", []

    # 2. Search nested folders in My Drive
    res_dirs = subprocess.run(["rclone", "lsf", "--dirs-only", "-R", remote], capture_output=True, text=True)
    if res_dirs.returncode == 0:
        for d in (res_dirs.stdout or "").splitlines():
            clean = d.strip().rstrip("/")
            if clean.endswith("input_videos"):
                return clean, []

    # 3. Check Shared with me (for cross-account setups)
    chk_shared = subprocess.run(
        ["rclone", "lsf", "--drive-shared-with-me", f"{remote}input_videos"],
        capture_output=True,
        text=True,
    )
    if chk_shared.returncode == 0:
        return "input_videos", ["--drive-shared-with-me"]

    # Diagnostics: list what is actually at Drive root
    root_res = subprocess.run(["rclone", "lsf", "--dirs-only", remote], capture_output=True, text=True)
    root_dirs = [d.strip() for d in (root_res.stdout or "").splitlines() if d.strip()]
    raise RuntimeError(
        f"Drive mein 'input_videos' folder nahi mila. Root folders: {root_dirs or 'Empty'}. "
        f"Check karein ki RCLONE_CONF usi Google account ka ho."
    )


def find_video_file(remote, folder_path, extra_flags, base_name):
    exts = {".mp4", ".mkv", ".mov", ".webm"}
    res = subprocess.run(
        ["rclone", "lsf", "--files-only"] + extra_flags + [f"{remote}{folder_path}"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        err = (res.stderr or "").strip().splitlines()[-1:] or ["rclone lsf failed"]
        raise RuntimeError(f"Folder '{folder_path}' read nahi ho paaya ({err[0]}).")

    files = [f.strip() for f in (res.stdout or "").splitlines() if f.strip()]
    norm_target = re.sub(r"[^a-z0-9]", "", base_name.lower())

    for fname in files:
        stem, ext = os.path.splitext(fname)
        if ext.lower() in exts and stem.strip() == base_name:
            return fname

    for fname in files:
        stem, ext = os.path.splitext(fname)
        if ext.lower() in exts:
            norm_stem = re.sub(r"[^a-z0-9]", "", stem.lower())
            if norm_stem == norm_target or (len(norm_target) > 12 and norm_target[:20] in norm_stem):
                return fname

    raise RuntimeError(f"'{folder_path}' mein '{base_name}' video nahi mili. Available files: {files[:5]}")


def fetch_video_and_extract_audio():
    os.makedirs("work", exist_ok=True)
    remote = get_rclone_remote()
    folder_path, extra_flags = locate_input_videos_dir(remote)
    vid_fname = find_video_file(remote, folder_path, extra_flags, BASE_NAME)

    local_video = os.path.join("work", vid_fname)
    subprocess.run(
        ["rclone", "copyto"] + extra_flags + [f"{remote}{folder_path}/{vid_fname}", local_video],
        check=True,
    )

    notify_telegram("🎵 Video se FFmpeg ke zariye audio extract ho raha hai...")
    local_audio = f"work/{BASE_NAME}.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-i", local_video, "-vn", "-acodec", "libmp3lame", "-q:a", "4", local_audio],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    base_parent = os.path.dirname(folder_path)
    out_remote_dir = f"{remote}{base_parent}/output_shorts/{BASE_NAME}" if base_parent else f"{remote}output_shorts/{BASE_NAME}"
    return out_remote_dir, extra_flags, local_audio, local_video


def upload_audio_to_gemini(audio_path):
    file_size = os.path.getsize(audio_path)
    init_url = f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={GEMINI_API_KEY}"
    init_headers = {
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(file_size),
        "X-Goog-Upload-Header-Content-Type": "audio/mpeg",
        "Content-Type": "application/json",
    }
    init_res = requests.post(
        init_url,
        headers=init_headers,
        json={"file": {"display_name": os.path.basename(audio_path)}},
        timeout=30,
    )
    if not init_res.ok:
        raise RuntimeError(f"Gemini upload init error ({init_res.status_code}): {init_res.text[:250]}")
    upload_url = init_res.headers["X-Goog-Upload-URL"]

    with open(audio_path, "rb") as f:
        upload_headers = {
            "Content-Length": str(file_size),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        }
        up_res = requests.post(upload_url, headers=upload_headers, data=f, timeout=300)
        if not up_res.ok:
            raise RuntimeError(f"Gemini upload error ({up_res.status_code}): {up_res.text[:250]}")
        file_info = up_res.json()["file"]

    file_uri = file_info["uri"]
    file_name = file_info["name"]

    for _ in range(60):
        status_res = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={GEMINI_API_KEY}",
            timeout=15,
        )
        if not status_res.ok:
            raise RuntimeError(f"Gemini file status error ({status_res.status_code}): {status_res.text[:250]}")
        state = status_res.json().get("state")
        if state == "ACTIVE":
            return file_uri, file_name
        if state == "FAILED":
            raise RuntimeError("Gemini audio file processing failed.")
        time.sleep(2)

    raise RuntimeError("Gemini audio processing timed out.")


def get_best_clips_from_audio(file_uri, count):
    prompt = f"""
Listen carefully to this full audio track and identify the {count} best viral short/reel segments (each 30 to 60 seconds long).
Pick moments with strong hooks, emotional or high-value insights, and complete sentences (do not cut mid-sentence).
Return ONLY a valid JSON array where each item has:
- "index": integer (1 to {count})
- "title": short filename-safe title (max 35 chars)
- "start": float (exact start time in seconds)
- "end": float (exact end time in seconds)
"""
    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{
            "parts": [
                {"file_data": {"mime_type": "audio/mpeg", "file_uri": file_uri}},
                {"text": prompt},
            ]
        }],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    res = requests.post(api_url, json=payload, timeout=300)
    if not res.ok:
        raise RuntimeError(f"Gemini API error ({res.status_code}): {res.text[:300]}")
    raw_text = res.json()["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(raw_text)


def delete_gemini_file(file_name):
    try:
        requests.delete(
            f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={GEMINI_API_KEY}",
            timeout=15,
        )
    except Exception:
        pass


def get_target_dimensions(fmt):
    if fmt == "square":
        return 1080, 1080
    elif fmt == "horizontal":
        return 1920, 1080
    return 1080, 1920


def detect_faces_in_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))


def render_face_tracked_clip(raw_clip_path, out_file, target_w, target_h):
    cap = cv2.VideoCapture(raw_clip_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    crop_h = src_h
    crop_w = min(src_w, int(crop_h * (target_w / target_h)))

    temp_silent = raw_clip_path.replace(".mp4", "_silent.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(temp_silent, fourcc, fps, (target_w, target_h))

    current_cx = src_w / 2.0
    target_cx = src_w / 2.0
    hold_frames = 0
    min_hold = int(fps * 1.5)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % 5 == 0:
            faces = detect_faces_in_frame(frame)
            if len(faces) > 0:
                largest = max(faces, key=lambda b: b[2] * b[3])
                best_x = largest[0] + largest[2] / 2.0
                if abs(best_x - target_cx) > (crop_w * 0.25) and hold_frames >= min_hold:
                    target_cx = best_x
                    hold_frames = 0
                elif abs(best_x - target_cx) <= (crop_w * 0.25):
                    target_cx = 0.8 * target_cx + 0.2 * best_x

        hold_frames += 1
        current_cx = 0.88 * current_cx + 0.12 * target_cx

        x1 = int(max(0, min(src_w - crop_w, current_cx - crop_w / 2.0)))
        cropped = frame[0:crop_h, x1:x1 + crop_w]
        resized = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)
        writer.write(resized)
        frame_idx += 1

    cap.release()
    writer.release()

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", temp_silent,
            "-i", raw_clip_path,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-c:a", "aac", "-b:a", "128k",
            out_file,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.remove(temp_silent)


def detect_dual_speaker_centers(raw_clip_path):
    cap = cv2.VideoCapture(raw_clip_path)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 30
    sample_indices = [int(total_frames * r) for r in (0.15, 0.35, 0.55, 0.75, 0.85)]

    left_xs, right_xs = [], []
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        faces = detect_faces_in_frame(frame)
        for (x, y, w, h) in faces:
            cx = x + w / 2.0
            if cx < src_w * 0.5:
                left_xs.append(cx)
            else:
                right_xs.append(cx)
    cap.release()

    left_cx = int(sum(left_xs) / len(left_xs)) if left_xs else int(src_w * 0.28)
    right_cx = int(sum(right_xs) / len(right_xs)) if right_xs else int(src_w * 0.72)
    return left_cx, right_cx


def render_split_screen_clip(raw_clip_path, out_file, target_w, target_h):
    cap = cv2.VideoCapture(raw_clip_path)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    half_h = target_h // 2
    box_w = min(src_w, int(src_h * (target_w / half_h)))
    left_cx, right_cx = detect_dual_speaker_centers(raw_clip_path)

    x_left = max(0, min(src_w - box_w, left_cx - box_w // 2))
    x_right = max(0, min(src_w - box_w, right_cx - box_w // 2))

    vf = (
        f"[0:v]crop={box_w}:{src_h}:{x_left}:0,scale={target_w}:{half_h}[top];"
        f"[0:v]crop={box_w}:{src_h}:{x_right}:0,scale={target_w}:{half_h}[bot];"
        f"[top][bot]vstack=inputs=2[v]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", raw_clip_path,
            "-filter_complex", vf,
            "-map", "[v]", "-map", "0:a:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-c:a", "aac", "-b:a", "128k",
            out_file,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def render_center_clip(raw_clip_path, out_file, fmt, target_w, target_h):
    if fmt == "square":
        vf = f"crop=min(iw\\,ih):min(iw\\,ih),scale={target_w}:{target_h}"
    elif fmt == "horizontal":
        vf = f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,pad={target_w}:{target_h}:(ow-iw)/2:(ih-oh)/2"
    else:
        vf = f"crop=min(iw\\,ih*9/16):ih,scale={target_w}:{target_h}"

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", raw_clip_path,
            "-vf", vf,
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-c:a", "aac", "-b:a", "128k",
            out_file,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def process_and_upload_clips(out_remote_dir, extra_flags, local_video, clips):
    os.makedirs("shorts_out", exist_ok=True)
    target_w, target_h = get_target_dimensions(VIDEO_FORMAT)

    for c in clips:
        idx = int(c["index"])
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", str(c.get("title", f"clip_{idx}")))[:35]
        start = parse_timestamp(c["start"])
        end = parse_timestamp(c["end"])
        duration = max(10.0, end - start)

        raw_segment = f"work/raw_{idx:02d}.mp4"
        out_file = f"shorts_out/{idx:02d}_{safe_name}.mp4"

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-ss", str(start),
                "-i", local_video,
                "-t", str(duration),
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                "-c:a", "aac", "-b:a", "128k",
                raw_segment,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        if FRAMING_MODE == "face_track" and VIDEO_FORMAT != "horizontal":
            render_face_tracked_clip(raw_segment, out_file, target_w, target_h)
        elif FRAMING_MODE == "split_screen" and VIDEO_FORMAT == "vertical":
            render_split_screen_clip(raw_segment, out_file, target_w, target_h)
        else:
            render_center_clip(raw_segment, out_file, VIDEO_FORMAT, target_w, target_h)

        if os.path.exists(raw_segment):
            os.remove(raw_segment)

    subprocess.run(["rclone", "copy", "shorts_out", out_remote_dir] + extra_flags, check=True)


def main():
    start_time = time.time()
    notify_telegram(f"📥 Drive se '{BASE_NAME}' video fetch ho rahi hai...")
    out_remote_dir, extra_flags, local_audio, local_video = fetch_video_and_extract_audio()

    notify_telegram(f"🎧 Gemini 2.5 Flash audio sun kar {CLIP_COUNT} best moments nikal raha hai...")
    file_uri, file_name = upload_audio_to_gemini(local_audio)
    try:
        clips = get_best_clips_from_audio(file_uri, CLIP_COUNT)
    finally:
        delete_gemini_file(file_name)

    notify_telegram(f"🎬 {len(clips)} clips ({VIDEO_FORMAT} | {FRAMING_MODE}) render ho rahi hain...")
    process_and_upload_clips(out_remote_dir, extra_flags, local_video, clips)

    mins, secs = divmod(int(time.time() - start_time), 60)
    notify_telegram(
        f"✅ Complete! ({mins}m {secs}s)\n"
        f"• Folder: Drive -> output_shorts/{BASE_NAME}/\n"
        f"• Clips: {len(clips)} | Format: {VIDEO_FORMAT} | Framing: {FRAMING_MODE}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        notify_telegram(f"❌ Error: {e}")
        sys.exit(1)
