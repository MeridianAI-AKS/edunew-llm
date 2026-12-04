"""
proctor.py — Face registration, verification, detection, and exam submission logic.

All functions here are imported and used by app.py route handlers.
No FastAPI app object lives here; this is a pure service/logic module.
"""

import os
import hashlib

import cv2
import mediapipe as mp
import numpy as np
from datetime import datetime
from typing import Optional

try:
    from deepface import DeepFace  # needs TensorFlow
except ImportError:
    DeepFace = None  # face embedding/emotion calls fail inside their own try blocks
from dotenv import load_dotenv
from fastapi import UploadFile
from pymongo import MongoClient
from scipy.spatial import distance
from fastapi import APIRouter
load_dotenv()

# In-memory storage for emotion results (cleared periodically)
results_storage = {}

# ---------------------------------------------------------------------------
# MongoDB Connections
# ---------------------------------------------------------------------------

MONGODB_URI_MS = os.getenv("MONGODB_URI_MS")
MONGODB_URI_RECURT = os.getenv("MONGODB_URI_RECURT")

client_ms = MongoClient(MONGODB_URI_MS)
client_recurt = MongoClient(MONGODB_URI_RECURT)

router = APIRouter()

def get_db_and_collection(quiz_source: str):
    """Return (db, collection) tuple for the given quiz source."""
    # Database name comes from the connection string's path, falling back to the original names
    if quiz_source == "recruitment":
        db = client_recurt.get_default_database("merdiain_recurt")
    else:
        db = client_ms.get_default_database("edulearn-mslearn")
    return db, db["Face_Proctoring_Production"]


# ---------------------------------------------------------------------------
# Lazy Model Initialization
# ---------------------------------------------------------------------------

class ProctorModels:
    """Lazy singletons for MediaPipe and DeepFace models to avoid startup overhead."""

    _face_detection = None
    _face_mesh = None

    @classmethod
    def get_detection(cls):
        if cls._face_detection is None:
            cls._face_detection = mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.5
            )
        return cls._face_detection

    @classmethod
    def get_face_mesh(cls):
        if cls._face_mesh is None:
            cls._face_mesh = mp.solutions.face_mesh.FaceMesh(
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
                refine_landmarks=True,
            )
        return cls._face_mesh


# ---------------------------------------------------------------------------
# Helper Utilities
# ---------------------------------------------------------------------------

def get_hashed_id(student_id: str) -> str:
    """Return a SHA-256 hash of the student ID for privacy."""
    return hashlib.sha256(student_id.encode()).hexdigest()


def extract_embedding(img_rgb) -> Optional[list]:
    """Extract a FaceNet embedding from an RGB image array. Returns None on failure."""
    try:
        results = DeepFace.represent(
            img_rgb, model_name="Facenet", detector_backend="mediapipe", enforce_detection=False
        )
        if results and len(results) > 0:
            return results[0]["embedding"]
    except Exception as e:
        print(f"Embedding extraction error: {e}")
    return None


def calculate_EAR(eye_landmarks) -> float:
    """Compute the Eye Aspect Ratio (EAR) for blink / drowsiness detection."""
    A = distance.euclidean(eye_landmarks[1], eye_landmarks[5])
    B = distance.euclidean(eye_landmarks[2], eye_landmarks[4])
    C = distance.euclidean(eye_landmarks[0], eye_landmarks[3])
    return (A + B) / (2.0 * C)


def extract_eye_landmarks(face_landmarks, w: int, h: int) -> list:
    """Extract the 6 right-eye landmark pixel coordinates from MediaPipe face landmarks."""
    indices = [362, 385, 387, 263, 373, 380]
    return [(face_landmarks[i].x * w, face_landmarks[i].y * h) for i in indices]


def head_pose_estimation(landmarks, w: int, h: int):
    """Estimate head pitch, yaw, and roll using solvePnP."""
    image_points = np.array([
        (landmarks[33].x * w,  landmarks[33].y * h),
        (landmarks[263].x * w, landmarks[263].y * h),
        (landmarks[1].x * w,   landmarks[1].y * h),
        (landmarks[61].x * w,  landmarks[61].y * h),
        (landmarks[291].x * w, landmarks[291].y * h),
        (landmarks[199].x * w, landmarks[199].y * h),
    ], dtype="double")

    model_points = np.array([
        (0.0, 0.0, 0.0),
        (-30.0, -125.0, -30.0),
        (0.0, -150.0, 0.0),
        (-110.0, -100.0, -30.0),
        (110.0, -100.0, -30.0),
        (30.0, -125.0, -30.0),
    ])

    camera_matrix = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype="double")
    _, rvec, _ = cv2.solvePnP(model_points, image_points, camera_matrix, np.zeros((4, 1)))
    rmat, _ = cv2.Rodrigues(rvec)
    angles, *_ = cv2.RQDecomp3x3(rmat)
    return angles


def check_user_registered(username: str, quiz_source: str = "mslearn") -> bool:
    """Return True if the user has a registered face in the database."""
    _, collection = get_db_and_collection(quiz_source)
    return collection.find_one({"hashed_id": get_hashed_id(username)}) is not None


# ---------------------------------------------------------------------------
# Face Registration
# ---------------------------------------------------------------------------

async def register_face(username: str, image: UploadFile, quiz_source: str = "mslearn") -> dict:
    """
    Register (or update) a user's face embedding in the database.

    If the user already has a registered embedding, the new one is averaged
    with the existing one to improve robustness.
    """
    try:
        _, collection = get_db_and_collection(quiz_source)
        hashed_id = get_hashed_id(username)

        image_data = await image.read()
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"message": "Invalid image data."}

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Ensure exactly one face is present
        detection_result = ProctorModels.get_detection().process(rgb_img)
        if not detection_result.detections:
            return {"message": "No face detected. Registration failed."}
        if len(detection_result.detections) > 1:
            return {"message": "Multiple faces detected. Please ensure only one person is in the frame."}

        embedding = extract_embedding(rgb_img)
        if embedding is None:
            return {"message": "Failed to extract face embedding."}

        existing = collection.find_one({"hashed_id": hashed_id})
        if existing:
            # Average old and new embeddings for better accuracy
            avg_emb = ((np.array(existing["face_encoding"]) + np.array(embedding)) / 2).tolist()
            collection.update_one({"hashed_id": hashed_id}, {"$set": {"face_encoding": avg_emb}})
            return {"message": "Face data updated and averaged for user."}

        collection.insert_one({
            "username": username,
            "hashed_id": hashed_id,
            "face_encoding": embedding,
            "verification_logs": [],
            "registered_at": datetime.now(),
        })
        return {"message": "Face registered successfully."}

    except Exception as e:
        print(f"Error in register_face: {e}")
        return {"message": f"Error during registration: {e}"}


# ---------------------------------------------------------------------------
# Face Verification
# ---------------------------------------------------------------------------

async def verify_face(
    image: UploadFile,
    camera_no: int,
    username: Optional[str] = None,
    quiz_source: str = "mslearn",
) -> dict:
    """
    Verify a user's face against the stored embedding.

    Supports:
    - 1-to-1 verification (when username is provided)
    - 1-to-N identification fallback (when username is None)
    """
    try:
        _, collection = get_db_and_collection(quiz_source)

        image_data = await image.read()
        img = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return {"verified": False, "similarity_score": 0.0, "status": "no_face"}

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Step 1: Detect face
        detection_result = ProctorModels.get_detection().process(rgb_img)
        if not detection_result.detections:
            return {"verified": False, "similarity_score": 0.0, "status": "no_face"}
        if len(detection_result.detections) > 1:
            return {"verified": False, "similarity_score": 0.0, "status": "multiple_faces"}

        # Step 2: Extract current embedding
        current_encoding = extract_embedding(rgb_img)
        if current_encoding is None:
            return {"verified": False, "similarity_score": 0.0, "status": "identity_mismatch"}

        # Step 3: Fetch stored embedding
        stored_user = None
        if username:
            stored_user = collection.find_one({"hashed_id": get_hashed_id(username)})
        else:
            # 1-to-N identification: find the closest match above threshold
            best_sim = -1.0
            for user in collection.find({"face_encoding": {"$exists": True}}):
                sim = 1 - distance.cosine(np.array(user["face_encoding"]), np.array(current_encoding))
                if sim > best_sim:
                    best_sim = sim
                    stored_user = user
            if best_sim < 0.5:
                stored_user = None

        if not stored_user:
            return {"verified": False, "similarity_score": 0.0, "status": "identity_mismatch"}

        # Step 4: Compute final similarity and decide
        similarity_score = float(
            1 - distance.cosine(np.array(stored_user["face_encoding"]), np.array(current_encoding))
        )
        is_verified = similarity_score > 0.5
        status = "ok" if is_verified else "identity_mismatch"

        if is_verified:
            collection.update_one(
                {"hashed_id": stored_user["hashed_id"]},
                {"$push": {"verification_logs": {"camera_no": camera_no, "timestamp": datetime.now()}}},
            )

        return {
            "verified": is_verified,
            "similarity_score": similarity_score,
            "status": status,
            "message": "Verification successful." if is_verified else "Verification failed: Identity mismatch.",
            "userid": stored_user.get("username", "unknown") if is_verified else None,
        }

    except Exception as e:
        print(f"Error in verify_face: {e}")
        return {"verified": False, "similarity_score": 0.0, "status": "identity_mismatch"}


# ---------------------------------------------------------------------------
# Face Detection (Proctoring)
# ---------------------------------------------------------------------------

async def analyze_face_features(image_data: bytes) -> Optional[dict]:
    """Analyze face features (drowsiness, gaze direction) using MediaPipe Face Mesh."""
    try:
        img = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = ProctorModels.get_face_mesh().process(rgb_img)

        analysis = {"is_drowsy": False, "looking_away": False, "direction": "Center"}
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                h, w, _ = img.shape
                left_eye = extract_eye_landmarks(face_landmarks.landmark, w, h)
                if calculate_EAR(left_eye) < 0.25:
                    analysis["is_drowsy"] = True
                pitch, yaw, _ = head_pose_estimation(face_landmarks.landmark, w, h)
                if abs(yaw) > 20:
                    analysis["looking_away"] = True
                    analysis["direction"] = "Left" if yaw < -20 else "Right"
                elif abs(pitch) > 20:
                    analysis["looking_away"] = True
                    analysis["direction"] = "Up" if pitch < -20 else "Down"
                return analysis
        return analysis
    except Exception as e:
        print(f"Face analysis error: {e}")
        return None


async def detect_faces(image: UploadFile) -> dict:
    """
    Detect faces in a frame, draw bounding boxes, and run feature analysis.
    Returns face count and analysis results.
    """
    try:
        image_data = await image.read()
        img = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return {"face_count": 0, "error": "Invalid image"}

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        detection_result = ProctorModels.get_detection().process(rgb_img)
        face_count = len(detection_result.detections) if detection_result.detections else 0

        if face_count > 0:
            for d in detection_result.detections:
                bbox = d.location_data.relative_bounding_box
                h, w, _ = img.shape
                x1, y1 = int(bbox.xmin * w), int(bbox.ymin * h)
                x2, y2 = int((bbox.xmin + bbox.width) * w), int((bbox.ymin + bbox.height) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

        analysis = await analyze_face_features(image_data)
        cv2.imwrite("detected_faces_image.jpg", img)
        return {"face_count": face_count, "saved_image": "detected_faces_image.jpg", "analysis": analysis}

    except Exception as e:
        print(f"Error in detect_faces: {e}")
        return {"face_count": 0, "error": str(e)}


# ---------------------------------------------------------------------------
# Exam Submission
# ---------------------------------------------------------------------------

async def submit_exam(submission, quiz_source: str = "mslearn") -> dict:
    """Persist the exam submission and proctoring deviation summary to the database."""
    db, _ = get_db_and_collection(quiz_source)
    db["User_Deviations"].insert_one({
        "username": submission.username,
        "quiz_id": submission.quiz_id,
        "fullscreen_exit_count": submission.fullscreen_exit_count,
        "deviation_count": submission.deviation_count,
        "noise_Count": submission.noise_count,
        "submission_status": submission.submission_status,
        "timestamp": datetime.now(),
    })
    return {"message": "Exam submitted successfully!"}


# ---------------------------------------------------------------------------
# Periodic Results Push (Emotion Detection)
# ---------------------------------------------------------------------------

async def process_emotion_detection(
    file: UploadFile,
    session_id: str,
    background_tasks,
) -> dict:
    """
    Detect the dominant emotion in a frame using DeepFace.

    Results are stored in-memory in 'results_storage' and periodically flushed to MongoDB
    via a background task that is registered on the first call for a new session.
    """
    contents = await file.read()
    import io as _io
    from PIL import Image as _Image
    image_array = np.array(_Image.open(_io.BytesIO(contents)))

    try:
        result = DeepFace.analyze(image_array, actions=["emotion"])
        if isinstance(result, list):
            result = result[0]
        emotion_data = result["emotion"]
        top_emotion = max(emotion_data, key=emotion_data.get)
        response = {"top_emotion": top_emotion, "probability": emotion_data[top_emotion]}

        if session_id not in results_storage:
            results_storage[session_id] = []
            background_tasks.add_task(push_results_to_mongodb_periodically, session_id, results_storage)
        results_storage[session_id].append(response)
        return response
    except Exception as e:
        return {"message": f"Error: {e}"}


# ---------------------------------------------------------------------------
# Violation Logging & Monitoring
# ---------------------------------------------------------------------------

async def log_violation(req, db_client) -> dict:
    """Log a proctoring violation directly to the database."""
    try:
        db_client.proctoring_logs_v2.insert_one({
            "courseId": req.courseId.upper(),
            "violationType": req.violationType,
            "details": req.details,
            "timestamp": datetime.utcnow(),
        })
        return {"status": "success", "message": "Violation logged"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


async def start_monitoring_session(req) -> dict:
    """Initialize a proctoring session and return its metadata."""
    import time
    session_id = req.session_id or f"proc_{req.candidate_id}_{int(time.time())}"
    return {
        "status": "success",
        "message": f"Monitoring session started for candidate {req.candidate_id}",
        "session_id": session_id,
    }

async def push_results_to_mongodb_periodically(session_id: str, results_storage: dict):
    """
    Background task that periodically flushes emotion detection results from
    in-memory storage to MongoDB for the given session.
    """
    import asyncio
    from pymongo import MongoClient

    uri = os.getenv("MONGODB_URI_MS")
    mongo_client = MongoClient(uri)
    collection = mongo_client.get_default_database("edulearn-mslearn")["Emotion_Results"]

    while True:
        await asyncio.sleep(30)
        results = results_storage.get(session_id, [])
        if results:
            collection.insert_many([{"session_id": session_id, **r} for r in results])
            results_storage[session_id] = []