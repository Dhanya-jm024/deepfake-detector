import os
import sys
import uuid
import traceback
import urllib.parse
import requests
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from facenet_pytorch import MTCNN
import yt_dlp
import google.generativeai as genai

# Configure Google Gemini API key
genai.configure(api_key="AIzaSyDwhT0ugoEs7ciwpuZciy-2QJmhFbzwGHw")

# ==============================
# APP SETUP
# ==============================
app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100MB max

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🔧 Using device: {device}")

# ==============================
# IMAGENET NORMALIZATION
# ==============================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ==============================
# LOAD MODEL
# ==============================
print("🧠 Loading model...")
try:
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(torch.load("model.pth", map_location=device))
    model_name = "EfficientNet-B0"
except Exception:
    try:
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load("model.pth", map_location=device))
        model_name = "ResNet-50"
    except Exception:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(512, 2)
        model.load_state_dict(torch.load("model.pth", map_location=device))
        model_name = "ResNet-18"

model.to(device)
model.eval()
print(f"✅ Model loaded: {model_name}")

# ==============================
# FACE DETECTOR (MTCNN)
# ==============================
mtcnn = MTCNN(keep_all=False, select_largest=True, post_process=False, device="cpu")

# ==============================
# PREPROCESSING (matches training)
# ==============================
inference_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def preprocess_frame(frame):
    """Preprocess a BGR frame for model inference."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = inference_transform(rgb)
    return tensor.unsqueeze(0).to(device)


def extract_face(frame):
    """Extract face region from frame using MTCNN with margin."""
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, _ = mtcnn.detect(rgb)

        if boxes is not None and len(boxes) > 0:
            box = boxes[0]
            x1, y1, x2, y2 = [int(b) for b in box]

            # Add margin
            w, h = x2 - x1, y2 - y1
            margin = int(0.2 * max(w, h))

            y1_m = max(0, y1 - margin)
            x1_m = max(0, x1 - margin)
            y2_m = min(frame.shape[0], y2 + margin)
            x2_m = min(frame.shape[1], x2 + margin)

            # Ensure valid dimensions
            if y2_m > y1_m and x2_m > x1_m:
                return frame[y1_m:y2_m, x1_m:x2_m], True
    except Exception as e:
        print(f"⚠️ Face detection warning: {e}")

    return frame, False


# ==============================
# PREDICTION FUNCTIONS
# ==============================
def predict_image(image_path):
    """Predict if a single image is real or fake."""
    frame = cv2.imread(image_path)
    if frame is None:
        return {"error": "Could not read image file"}

    face, detected = extract_face(frame)
    inp = preprocess_frame(face)

    with torch.no_grad():
        out = model(inp)
        probs = torch.softmax(out, dim=1)[0]
        fake_prob = probs[1].item()

    is_fake = fake_prob > 0.5
    confidence = (fake_prob if is_fake else 1 - fake_prob) * 100

    return {
        "result": "FAKE" if is_fake else "REAL",
        "confidence": round(confidence, 2),
        "fake_probability": round(fake_prob * 100, 2),
        "face_detected": detected,
        "frames_analyzed": 1,
        "frame_results": [round(fake_prob, 4)],
        "model": model_name,
    }


def predict_video(video_path):
    """Predict if a video is a deepfake by analyzing multiple frames."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error": "Could not open video file"}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if total_frames <= 0:
        cap.release()
        return {"error": "Video has no frames"}

    # Sample up to 30 frames evenly
    max_samples = min(30, total_frames)
    step = max(1, total_frames // max_samples)
    frame_results = []
    faces_detected = 0

    for frame_idx in range(0, total_frames, step):
        if len(frame_results) >= max_samples:
            break

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        face, detected = extract_face(frame)
        if detected:
            faces_detected += 1

        inp = preprocess_frame(face)

        with torch.no_grad():
            out = model(inp)
            probs = torch.softmax(out, dim=1)[0]
            fake_prob = probs[1].item()
            frame_results.append(round(fake_prob, 4))

    cap.release()

    if len(frame_results) == 0:
        return {"error": "Could not analyze any frames"}

    # Use median for robustness against outliers
    avg_fake_prob = float(np.median(frame_results))
    is_fake = avg_fake_prob > 0.5
    confidence = (avg_fake_prob if is_fake else 1 - avg_fake_prob) * 100

    return {
        "result": "FAKE" if is_fake else "REAL",
        "confidence": round(confidence, 2),
        "fake_probability": round(avg_fake_prob * 100, 2),
        "frames_analyzed": len(frame_results),
        "faces_detected": faces_detected,
        "frame_results": frame_results,
        "total_frames": total_frames,
        "fps": round(fps, 2) if fps > 0 else None,
        "model": model_name,
    }


def download_file_from_url(url, dest_folder):
    """Download a file from a URL (direct link or YouTube) to dest_folder, returning (local_filepath, file_type)."""
    parsed_url = urllib.parse.urlparse(url)
    is_youtube = any(domain in parsed_url.netloc.lower() for domain in ["youtube.com", "youtu.be", "youtube-nocookie.com"])
    
    filename = f"dl_{uuid.uuid4().hex}"
    
    if is_youtube:
        # YouTube URL
        local_filename = f"{filename}.mp4"
        filepath = os.path.join(dest_folder, local_filename)
        
        ydl_opts = {
            'format': 'mp4/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best',
            'outtmpl': filepath,
            'quiet': True,
            'no_warnings': True,
            'max_filesize': 50 * 1024 * 1024, # limit to 50MB to avoid large downloads
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
            
        if not os.path.exists(filepath):
            # Sometimes yt-dlp saves with a slightly different extension (e.g. .mkv, .webm) depending on stream
            # Scan destination folder for the downloaded file
            for f in os.listdir(dest_folder):
                if f.startswith(filename):
                    filepath = os.path.join(dest_folder, f)
                    break
                    
        if not os.path.exists(filepath):
            raise ValueError("YouTube video download failed or file not found")
            
        return filepath, "video"
    else:
        # Direct URL (video or image)
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        response = requests.get(url, stream=True, timeout=15, headers=headers)
        response.raise_for_status()
        
        content_type = response.headers.get("content-type", "").lower()
        
        ext = ""
        if "video" in content_type:
            file_type = "video"
            ext = ".mp4"
        elif "image" in content_type:
            file_type = "image"
            ext = ".jpg"
        else:
            # Guess from path extension
            path = parsed_url.path.lower()
            if any(path.endswith(e) for e in [".mp4", ".avi", ".mov", ".mkv", ".webm"]):
                file_type = "video"
                ext = os.path.splitext(path)[1]
            elif any(path.endswith(e) for e in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]):
                file_type = "image"
                ext = os.path.splitext(path)[1]
            else:
                raise ValueError("Could not determine file type from URL (must be a direct link to an image/video or a YouTube video).")
                
        local_filename = f"{filename}{ext}"
        filepath = os.path.join(dest_folder, local_filename)
        
        with open(filepath, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                
        return filepath, file_type


# ==============================
# ROUTES
# ==============================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/robots.txt")
def robots():
    return send_from_directory(app.static_folder, "robots.txt")


@app.route("/sitemap.xml")
def sitemap():
    return send_from_directory(app.static_folder, "sitemap.xml")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        filepath = None
        file_type = None

        # Check if URL is provided
        url = None
        if request.is_json:
            url = request.json.get("url")
        else:
            url = request.form.get("url")

        if url and url.strip():
            url = url.strip()
            try:
                filepath, file_type = download_file_from_url(url, UPLOAD_FOLDER)
            except Exception as e:
                traceback.print_exc()
                return jsonify({"error": f"Failed to retrieve URL content: {str(e)}"}), 400
        else:
            # Check for file upload
            file = None
            for key in ["video", "image", "file"]:
                if key in request.files:
                    file = request.files[key]
                    break

            if file is None or file.filename == "":
                return jsonify({"error": "No file uploaded or URL provided."}), 400

            ext = os.path.splitext(file.filename)[1].lower()
            filename = f"{uuid.uuid4().hex}{ext}"
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)

            # Determine file_type from extension
            video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}
            image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
            if ext in video_exts:
                file_type = "video"
            elif ext in image_exts:
                file_type = "image"
            else:
                os.remove(filepath)
                return jsonify({"error": f"Unsupported file format: {ext}"}), 400

        # Save a keyframe for potential Gemini Source Search
        keyframe_filename = f"face_{uuid.uuid4().hex}.jpg"
        keyframe_path = os.path.join(UPLOAD_FOLDER, keyframe_filename)
        try:
            if file_type == "video":
                cap = cv2.VideoCapture(filepath)
                ret, frame = cap.read()
                if ret:
                    h, w = frame.shape[:2]
                    max_dim = 600
                    if max(h, w) > max_dim:
                        scale = max_dim / max(h, w)
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                    cv2.imwrite(keyframe_path, frame)
                cap.release()
            else:
                frame = cv2.imread(filepath)
                if frame is not None:
                    h, w = frame.shape[:2]
                    max_dim = 600
                    if max(h, w) > max_dim:
                        scale = max_dim / max(h, w)
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                    cv2.imwrite(keyframe_path, frame)
        except Exception as e:
            print(f"⚠️ Warning saving keyframe: {e}")

        # Clean up old temporary face keyframes (older than 10 mins)
        import time
        try:
            for f in os.listdir(UPLOAD_FOLDER):
                if f.startswith("face_"):
                    fp = os.path.join(UPLOAD_FOLDER, f)
                    if os.path.getmtime(fp) < time.time() - 600:
                        os.remove(fp)
        except Exception:
            pass

        try:
            if file_type == "video":
                result = predict_video(filepath)
            else:
                result = predict_image(filepath)

            if os.path.exists(keyframe_path):
                result["keyframe_path"] = keyframe_filename

            return jsonify(result)

        finally:
            # Clean up uploaded/downloaded file
            if filepath and os.path.exists(filepath):
                os.remove(filepath)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Server error: {str(e)}"}), 500


@app.route("/find-source", methods=["POST"])
def find_source():
    try:
        keyframe_filename = request.json.get("keyframe_path")
        if not keyframe_filename:
            return jsonify({"error": "Keyframe path required"}), 400

        # Secure path navigation
        keyframe_filename = os.path.basename(keyframe_filename)
        keyframe_path = os.path.join(UPLOAD_FOLDER, keyframe_filename)

        if not os.path.exists(keyframe_path):
            return jsonify({"error": "Keyframe file expired or not found. Please re-run scan."}), 404

        from PIL import Image
        img = Image.open(keyframe_path)

        tool = genai.protos.Tool(google_search=genai.protos.Tool.GoogleSearch())
        model = genai.GenerativeModel("gemini-2.5-flash", tools=[tool])

        prompt = """
        Analyze this image of a person from a video. 
        Use Google Search to find the authentic original source video (usually on YouTube, news sites, or official channels). 
        Identify the person, the context of what they are speaking about, and provide the title, channel name, and the direct URL link to the original video.
        Format your response cleanly using bold highlights and direct markdown links. If you cannot find the exact match, provide the closest public speech/video of this person.
        """

        response = model.generate_content([prompt, img])

        # Clean up keyframe file after search
        try:
            os.remove(keyframe_path)
        except Exception:
            pass

        return jsonify({"source_info": response.text.strip()})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model": model_name,
        "device": device,
    })


@app.route("/chat", methods=["POST"])
def chat():
    try:
        user_message = request.json.get("message")
        if not user_message:
            return jsonify({"error": "No message provided"}), 400
            
        model = genai.GenerativeModel("gemini-2.5-flash")
        
        system_instruction = """You are 'Jarvis', a virtual cybersecurity and AI forensic assistant integrated into the DeepFake Detector app. 
        You are smart, analytical, and helpful. You explain deepfake concepts, analyze findings, and guide users on verification.
        Keep your responses concise (1-3 sentences max), professional, with a touch of cinematic J.A.R.V.I.S. personality."""
        
        prompt = f"{system_instruction}\n\nUser: {user_message}\nJarvis:"
        response = model.generate_content(prompt)
        
        return jsonify({"response": response.text.strip()})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/ai-report", methods=["POST"])
def ai_report():
    try:
        data = request.json
        result = data.get("result")
        confidence = data.get("confidence")
        model_name = data.get("model")
        frames_analyzed = data.get("frames_analyzed", 1)
        faces_detected = data.get("faces_detected", 1)

        if not result or not confidence:
            return jsonify({"error": "Result and confidence are required"}), 400

        model = genai.GenerativeModel("gemini-2.5-flash")
        prompt = f"""
        You are a virtual forensic expert writing a deepfake verification report.
        Scan Findings:
        - Overall Classification: {result}
        - AI Confidence Score: {confidence}%
        - Model Backbone: {model_name}
        - Total Frames Scanned: {frames_analyzed}
        - Faces Verified: {faces_detected}

        Provide a clinical, engaging, and professional forensic breakdown (2 short paragraphs).
        If FAKE, outline the probability of visual artifacts, boundary blending inconsistencies, or unnatural expressions.
        If REAL, summarize why the frames appear authentic and how the scoring validates authenticity.
        End with a quick clinical summary/action item for verification. Keep it formatting-clean, using a few bold highlights.
        """
        response = model.generate_content(prompt)
        return jsonify({"report": response.text.strip()})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ==============================
# MAIN
# ==============================
if __name__ == "__main__":
    print(f"\n🚀 DeepFake Detection API running on http://localhost:8000")
    print(f"   Model: {model_name} | Device: {device}")
    app.run(host="0.0.0.0", port=8000, debug=True)