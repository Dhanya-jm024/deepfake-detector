"""
DeepFake Detection API Client

Usage:
    python client.py <path_to_video_or_image>

Example:
    python client.py test.mp4
    python client.py photo.jpg
"""

import sys
import os
import requests

API_URL = "http://127.0.0.1:8000/predict"


def analyze_file(filepath):
    """Send a file to the deepfake detection API and print results."""
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        return

    ext = os.path.splitext(filepath)[1].lower()
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

    if ext in video_exts:
        field = "video"
    elif ext in image_exts:
        field = "image"
    else:
        print(f"❌ Unsupported file format: {ext}")
        return

    file_size = os.path.getsize(filepath) / (1024 * 1024)
    print(f"📤 Uploading {os.path.basename(filepath)} ({file_size:.1f} MB)...")

    try:
        with open(filepath, "rb") as f:
            response = requests.post(API_URL, files={field: f})

        if response.status_code == 200:
            data = response.json()

            if "error" in data:
                print(f"⚠️  Error: {data['error']}")
                return

            result = data["result"]
            confidence = data["confidence"]
            emoji = "🟢" if result == "REAL" else "🔴"

            print(f"\n{'='*40}")
            print(f"  {emoji} Verdict: {result}")
            print(f"  📊 Confidence: {confidence}%")
            if "frames_analyzed" in data:
                print(f"  🎞️  Frames analyzed: {data['frames_analyzed']}")
            if "faces_detected" in data:
                print(f"  👤 Faces detected: {data['faces_detected']}")
            if "model" in data:
                print(f"  🧠 Model: {data['model']}")
            print(f"{'='*40}\n")
        else:
            print(f"❌ Server error: {response.status_code}")
            print(response.text)

    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API. Is the server running?")
        print(f"   Start it with: python app.py")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python client.py <path_to_video_or_image>")
        print("Example: python client.py test.mp4")
        sys.exit(1)

    analyze_file(sys.argv[1])