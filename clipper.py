import json
import os
import re
import subprocess
import sys
import time
import cv2
import mediapipe as mp
import requests

BASE_NAME = os.environ["BASE_NAME"]
CLIP_COUNT = int(os.environ.get("CLIP_COUNT", "10"))
VIDEO_FORMAT = os.environ.get("VIDEO_FORMAT", "vertical")
FRAMING_MODE = os.environ.get("FRAMING_MODE", "face_track")
CHAT_ID = os.environ.get("CHAT_ID", "")
BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

mp_face_mesh = mp.solutions.face_mesh
mp_face_det = mp.solutions.face_detection


def notify_telegram(text):
    if BOT_TOKEN and CHAT_ID:
        try:
            requests.post(
                f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                json={"chat_id": CHAT_ID, "text": text},
                timeout=10,
            )
        except Exception:
            pass


def fetch_from_drive():
    os.makedirs("work", exist_ok=True)
    audio_remote = f"gdrive:input_audios/{BASE_NAME}.mp3"
    video_remote = f"gdrive:input_videos/{BASE_NAME}.mp4"

    local_audio = f"work/{BASE_NAME}.mp3"
    local_video = f"work/{BASE_NAME}.mp4"

    res_aud = subprocess.run(["rclone", "copyto", audio_remote, local_audio], capture_output=True, text=True)
    if res_aud.returncode != 0 or not os.path.exists(local_audio):
        raise RuntimeError(f"input_audios mein '{BASE_NAME}.mp3' nahi mila.")

    res_vid = subprocess.run(["rclone", "copyto", video_remote, local_video], capture_output=True, text=True)
    if res_vid.returncode != 0 or not os.path.exists(local_video):
        raise RuntimeError(f"input_videos mein '{BASE_NAME}.mp4' nahi mila.")

    return local_audio, local_video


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
    init_res.raise_for_status()
    upload_url = init_res.headers["X-Goog-Upload-URL"]

    with open(audio_path, "rb") as f:
        upload_headers = {
            "Content-Length": str(file_size),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        }
        up_res = requests.post(upload_url, headers=upload_headers, data=f, timeout=180)
        up_res.raise_for_status()
        file_info = up_res.json()["file"]

    file_uri = file_info["uri"]
    file_name = file_info["name"]

    for _ in range(30):
        status_res = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={GEMINI_API_KEY}",
            timeout=15,
        )
        status_res.raise_for_status()
        if status_res.json().get("state") == "ACTIVE":
            return file_uri, file_name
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
    res = requests.post(api_url, json=payload, timeout=180)
    res.raise_for_status()
    return json.loads(res.json()["candidates"][0]["content"]["parts"][0]["text"])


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

    with mp_face_mesh.FaceMesh(
        max_num_faces=3,
        refine_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % 5 == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = face_mesh.process(rgb)
                if res.multi_face_landmarks:
                    best_x = None
                    best_score = -1.0
                    for lm_list in res.multi_face_landmarks:
                        lip_open = abs(lm_list.landmark[13].y - lm_list.landmark[14].y)
                        nose_x = lm_list.landmark[1].x * src_w
                        score = lip_open * 100.0 + 0.1
                        if score > best_score:
                            best_score = score
                            best_x = nose_x

                    if best_x is not None:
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
    with mp_face_det.FaceDetection(model_selection=1, min_detection_confidence=0.5) as detector:
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            res = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.detections:
                for det in res.detections:
                    bbox = det.location_data.relative_bounding_box
                    cx = (bbox.xmin + bbox.width / 2.0) * src_w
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
        vf = f"crop=ih*9/16:ih,scale={target_w}:{target_h}"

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


def process_and_upload_clips(local_video, clips):
    os.makedirs("shorts_out", exist_ok=True)
    target_w, target_h = get_target_dimensions(VIDEO_FORMAT)

    for c in clips:
        idx = c["index"]
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", c["title"])[:35]
        start = float(c["start"])
        duration = max(10.0, float(c["end"]) - start)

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

    subprocess.run(["rclone", "copy", "shorts_out", f"gdrive:output_shorts/{BASE_NAME}"], check=True)


def main():
    start_time = time.time()
    notify_telegram(f"📥 Drive se '{BASE_NAME}' ka audio aur video fetch ho raha hai...")
    local_audio, local_video = fetch_from_drive()

    notify_telegram(f"🎧 Gemini 2.5 Flash audio sun kar {CLIP_COUNT} best moments nikal raha hai...")
    file_uri, file_name = upload_audio_to_gemini(local_audio)
    try:
        clips = get_best_clips_from_audio(file_uri, CLIP_COUNT)
    finally:
        delete_gemini_file(file_name)

    notify_telegram(f"🎬 {len(clips)} clips ({VIDEO_FORMAT} | {FRAMING_MODE}) render ho rahi hain...")
    process_and_upload_clips(local_video, clips)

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
