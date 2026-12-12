import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import requests

VIDEO_URL = os.environ["VIDEO_URL"]
CLIP_COUNT = int(os.environ.get("CLIP_COUNT", "20"))
CHAT_ID = os.environ.get("CHAT_ID", "")
BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
RAPIDAPI_KEY = os.environ["RAPIDAPI_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]


def extract_video_id(url):
    parsed = urllib.parse.urlparse(url)
    if parsed.hostname in ("youtu.be", "www.youtu.be"):
        return parsed.path.lstrip("/").split("/")[0]
    qs = urllib.parse.parse_qs(parsed.query)
    if "v" in qs:
        return qs["v"][0]
    match = re.search(r"(?:shorts/|embed/|v/)([a-zA-Z0-9_-]{11})", url)
    if match:
        return match.group(1)
    raise ValueError(f"Invalid YouTube URL: {url}")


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


def get_server_country():
    """Detects the ISO 3166 country code of the GitHub runner IP for RapidAPI cgeo."""
    for ip_service in ("https://ipapi.co/country/", "https://ifconfig.co/country-iso"):
        try:
            res = requests.get(ip_service, timeout=8)
            code = res.text.strip().upper()
            if len(code) == 2 and code.isalpha():
                return code
        except Exception:
            continue
    return "US"


def extract_mp4_from_response(data):
    """Extracts the best combined MP4 URL (video+audio) or highest MP4."""
    if not isinstance(data, dict):
        return None

    # 1. Direct non-googlevideo proxy URLs first (not IP-locked)
    for direct_key in ("downloadUrl", "download_url", "mp4", "file", "link", "url", "videoUrl"):
        val = data.get(direct_key)
        if isinstance(val, str) and val.startswith("http") and "googlevideo.com" not in val:
            return val

    # 2. YT-API / YTStream: formats (has audio+video combined) first, then adaptiveFormats
    for key in ("formats", "adaptiveFormats"):
        items = data.get(key, [])
        if isinstance(items, list):
            mp4s = [
                f for f in items
                if "video/mp4" in str(f.get("mimeType", "")) and f.get("url")
            ]
            if mp4s:
                mp4s.sort(key=lambda x: int(x.get("height") or 0), reverse=True)
                return mp4s[0]["url"]

    # 3. YouTube Media Downloader: videos.items list
    videos_obj = data.get("videos", {})
    if isinstance(videos_obj, dict) and isinstance(videos_obj.get("items"), list):
        mp4s = [
            v for v in videos_obj["items"]
            if v.get("extension") == "mp4" and v.get("hasAudio") and v.get("url")
        ]
        if not mp4s:
            mp4s = [
                v for v in videos_obj["items"]
                if v.get("extension") == "mp4" and v.get("url")
            ]
        if mp4s:
            mp4s.sort(key=lambda x: int(x.get("height") or 0), reverse=True)
            return mp4s[0]["url"]

    # 4. Nested containers (e.g., YT-API Video Download response)
    for container_key in ("links", "data", "result", "downloads", "streams"):
        container = data.get(container_key)
        if isinstance(container, list):
            mp4s = [
                item for item in container
                if isinstance(item, dict)
                and (
                    "mp4" in str(item.get("ext", "")).lower()
                    or "mp4" in str(item.get("format", "")).lower()
                    or "mp4" in str(item.get("type", "")).lower()
                    or "mp4" in str(item.get("mimeType", "")).lower()
                )
                and (item.get("url") or item.get("link"))
            ]
            if mp4s:
                return mp4s[0].get("url") or mp4s[0].get("link")
        elif isinstance(container, dict):
            for k, v in container.items():
                if isinstance(v, str) and v.startswith("http") and "mp4" in k.lower():
                    return v
                if isinstance(v, dict) and v.get("url") and ("mp4" in k.lower() or "mp4" in str(v).lower()):
                    return v["url"]

    # 5. Any direct URL fallback
    for direct_key in ("url", "link", "download_url", "downloadUrl", "videoUrl", "mp4"):
        val = data.get(direct_key)
        if isinstance(val, str) and val.startswith("http"):
            return val

    return None


def download_with_fallback(video_id, output_path):
    server_geo = get_server_country()
    full_url = f"https://www.youtube.com/watch?v={video_id}"
    print(f"Detected GitHub Runner Geo (cgeo): {server_geo}")

    providers = [
        {
            "name": "YT-API (cgeo matched)",
            "host": "yt-api.p.rapidapi.com",
            "url": "https://yt-api.p.rapidapi.com/dl",
            "params": {"id": video_id, "cgeo": server_geo},
        },
        {
            "name": "YTStream (cgeo matched)",
            "host": "ytstream-download-youtube-videos.p.rapidapi.com",
            "url": "https://ytstream-download-youtube-videos.p.rapidapi.com/dl",
            "params": {"id": video_id, "cgeo": server_geo},
        },
        {
            "name": "YouTube Media Downloader",
            "host": "youtube-media-downloader.p.rapidapi.com",
            "url": "https://youtube-media-downloader.p.rapidapi.com/v2/video/details",
            "params": {"videoId": video_id},
        },
        {
            "name": "YT-API Video Download (v1)",
            "host": "yt-api-video-download.p.rapidapi.com",
            "url": "https://yt-api-video-download.p.rapidapi.com/get-download-urls",
            "params": {"video_url": full_url},
        },
        {
            "name": "YT-API Video Download (alt)",
            "host": "yt-api-video-download.p.rapidapi.com",
            "url": "https://yt-api-video-download.p.rapidapi.com/download",
            "params": {"video_url": full_url},
        },
    ]

    for idx, p in enumerate(providers, start=1):
        print(f"[{idx}/{len(providers)}] Trying {p['name']}...")
        headers = {
            "x-rapidapi-key": RAPIDAPI_KEY,
            "x-rapidapi-host": p["host"],
        }
        try:
            res = requests.get(p["url"], headers=headers, params=p["params"], timeout=45)
            if res.status_code == 429:
                print(f"⚠️ {p['name']} quota exceeded (429). Switching...")
                continue
            if res.status_code != 200:
                print(f"⚠️ {p['name']} HTTP {res.status_code}: {res.text[:150]}")
                continue

            data = res.json()
            stream_url = extract_mp4_from_response(data)
            if not stream_url:
                print(f"⚠️ {p['name']} no MP4 URL. Keys: {list(data.keys())} | Sample: {str(data)[:180]}")
                continue

            print(f"✅ Got URL from {p['name']}. Downloading...")
            dl = subprocess.run(
                [
                    "curl", "-sS", "-f", "-L",
                    "-H", "User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                    "-o", output_path,
                    stream_url,
                ],
                capture_output=True,
                text=True,
            )
            if dl.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 100_000:
                return p["name"]
            else:
                print(f"⚠️ curl failed ({dl.returncode}): {dl.stderr.strip()[:160]}. Switching...")
        except Exception as e:
            print(f"⚠️ {p['name']} error: {e}. Switching...")

    raise RuntimeError("Saare RapidAPI providers fail ho gaye ya sabka quota khatam ho gaya.")


def extract_compressed_audio(local_video, audio_path):
    cmd = [
        "ffmpeg", "-y",
        "-i", local_video,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-b:a", "32k",
        audio_path,
    ]
    subprocess.run(cmd, check=True)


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
        state = status_res.json().get("state")
        if state == "ACTIVE":
            return file_uri, file_name
        time.sleep(2)

    raise RuntimeError("Gemini audio file processing timed out.")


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


def cut_and_upload(local_video, video_id, clips):
    os.makedirs("shorts_out", exist_ok=True)
    for c in clips:
        idx = c["index"]
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", c["title"])[:35]
        start = float(c["start"])
        duration = max(10.0, float(c["end"]) - start)
        out_file = f"shorts_out/{idx:02d}_{safe_name}.mp4"

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start),
            "-i", local_video,
            "-t", str(duration),
            "-vf", "crop=ih*9/16:ih,scale=1080:1920",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-c:a", "aac", "-b:a", "128k",
            out_file,
        ]
        subprocess.run(cmd, check=True)

    subprocess.run(["rclone", "copy", "shorts_out", f"gdrive:output_shorts/{video_id}"], check=True)


def main():
    video_id = extract_video_id(VIDEO_URL)
    notify_telegram(f"⏳ Video fetch ho raha hai ({video_id})...")

    os.makedirs("work", exist_ok=True)
    local_video = f"work/{video_id}.mp4"
    used_provider = download_with_fallback(video_id, local_video)

    notify_telegram(f"📥 '{used_provider}' se download ho gaya! Full video 'input_videos/{video_id}' mein upload ho raha hai...")
    subprocess.run(["rclone", "copy", local_video, f"gdrive:input_videos/{video_id}/"], check=True)

    notify_telegram(f"🎧 Audio extract karke Gemini AI ko sunaya ja raha hai ({CLIP_COUNT} best reels ke liye)...")
    audio_path = f"work/{video_id}.mp3"
    extract_compressed_audio(local_video, audio_path)

    file_uri, file_name = upload_audio_to_gemini(audio_path)
    try:
        clips = get_best_clips_from_audio(file_uri, CLIP_COUNT)
    finally:
        delete_gemini_file(file_name)

    notify_telegram(f"✂️ {len(clips)} reels cut ho rahi hain...")
    cut_and_upload(local_video, video_id, clips)

    notify_telegram(
        f"✅ Complete!\n"
        f"• Full Video: Drive -> input_videos/{video_id}/\n"
        f"• {len(clips)} Reels: Drive -> output_shorts/{video_id}/"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        notify_telegram(f"❌ Error: {e}")
        sys.exit(1)
