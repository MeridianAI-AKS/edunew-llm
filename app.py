import os
import re
import json
import shutil
import uuid
import time
import asyncio
import tempfile
import traceback
import urllib.parse
from dotenv import load_dotenv
load_dotenv()  # before importing modules that read env vars at import time
import pymongo
from pymongo import MongoClient
from StripBackendPrefixMiddleware import StripBackendPrefixMiddleware 
# Legacy Keras 2 for DeepFace with TensorFlow 2.16+
os.environ["TF_USE_LEGACY_KERAS"] = "1"
 
# Ensure tensorflow has __version__ for DeepFace (TF 2.16 Windows stub sometimes lacks it)
try:  # optional: only face analysis needs TensorFlow
    import tensorflow as _tf
    if not hasattr(_tf, "__version__"):
        _tf.__version__ = getattr(getattr(_tf, "version", None), "VERSION", "2.16.1")
except ImportError:
    print("TensorFlow not installed: face embedding and emotion detection are disabled.")
 
from collections import defaultdict
from datetime import datetime
from io import BytesIO
from typing import List, Optional
 
import cv2
import mediapipe as mp
import numpy as np
import requests
try:
    from deepface import DeepFace
except ImportError:
    DeepFace = None
from dotenv import load_dotenv
from fpdf import FPDF
from PIL import Image
from pydantic import BaseModel
from docx import Document
 
from azure.core.exceptions import AzureError, ResourceNotFoundError
from azure.storage.blob import BlobServiceClient, ContainerClient
 
from fastapi import BackgroundTasks, Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
 
from model import generate_question_store, chat_client_4o
from jd_generator import generate_jd_questions
from proctor import (
    get_db_and_collection,
    register_face,
    verify_face,
    detect_faces,
    submit_exam,
    check_user_registered,
    detect_faces,
    process_emotion_detection,
    log_violation,
    start_monitoring_session,
    push_results_to_mongodb_periodically,
)
from rag_data_processing import (
    PdfReader,
    analyze_document,
    chunks_string,
    combine_and_truncate_content,
    download_pdf,
    extract_content_based_on_query,
    generate_embeddings,
    get_pdf_page_count,
    process_pdf,
    read_and_split_pdf_for_embedding,
    pd,
 
)
from ms_learn_service import (
    get_ms_learn_service,
    get_all_courses,
    get_course,
    fetch_course_content,
    MicrosoftLearnService,
)
from course_suggestion import suggest_courses as suggest_courses_basic
from course_suggestion_v2 import suggest_courses_v2, extract_profile_from_responses
from DB.scheme import (
    CreateQuizRequest, FeedbackRequest, FeedbackResponse, EmbeddingRequest,
    InitialChatbotRequest, MessageHistory, QueryChatbotRequest,
    PersonalizedContentRequest, PersonalizedContentResponse,
    ExamSubmission, MSLearnCourseResponse, MSLearnContentRequest,
    MSLearnQuizRequest, MSLearnQuestionBankRequest,
    CourseSuggestionRequest, GenerateFromBankRequest,
    GenerateFromJDRequest, ProctoringLogRequest, MonitoringStartRequest
)
 
load_dotenv()
 
# ---------------------------------------------------------------------------
# App Configuration
# ---------------------------------------------------------------------------
 
app = FastAPI(title="Meridian AI API", version="2.0.0")
app.add_middleware(StripBackendPrefixMiddleware, prefix="/backend")
 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173","http://localhost:5000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
 
# ---------------------------------------------------------------------------
# Azure Blob Storage
# ---------------------------------------------------------------------------
 
CONNECTION_STRING = os.getenv("BLOB_CONNECTION_STRING")
CONTAINER_NAME = os.getenv("CONTAINER_NAME_EMB")
CONTAINER_NAME_UPLOADS = os.getenv("CONTAINER_NAME_UPLOADS")
 
blob_service_client = BlobServiceClient.from_connection_string(CONNECTION_STRING)
 
# ---------------------------------------------------------------------------
# MongoDB Connections
# ---------------------------------------------------------------------------
# MS Learn database configurations
MONGODB_URI_MS = os.getenv("MONGODB_URI_MS")
MONGODB_URI_RECURT = os.getenv("MONGODB_URI_RECURT")
 
client_ms = MongoClient(MONGODB_URI_MS)
client_recurt = MongoClient(MONGODB_URI_RECURT)
# Database names come from the connection string's path (same as the backend), falling back to the original names
db = client_ms.get_default_database("edulearn-mslearn") # Default DB for quiz generation/MS Learn

db_recurt = client_recurt.get_default_database("merdiain_recurt")
# ---------------------------------------------------------------------------
# Misc globals
# ---------------------------------------------------------------------------
 
font_file_path = "Arial.ttf"
 
 
# ===========================================================================
# Blob Storage Helpers
# ===========================================================================
 
def upload_blob_from_file(file_name: str, file_content: BytesIO, container_name: str):
    try:
        blob_client = blob_service_client.get_blob_client(container=container_name, blob=file_name)
        blob_client.upload_blob(file_content, overwrite=True)
        print(f"Successfully uploaded: {file_name}")
    except ResourceNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Container '{container_name}' not found: {e}")
    except AzureError as e:
        raise HTTPException(status_code=400, detail=f"Blob storage error uploading '{file_name}': {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error uploading '{file_name}': {e}")
 
 
def delete_blob(container_name: str, prefix: str):
    try:
        container_client = blob_service_client.get_container_client(container_name)
        blobs_to_delete = [b.name for b in container_client.list_blobs() if b.name.startswith(prefix)]
        if not blobs_to_delete:
            raise HTTPException(status_code=404, detail=f"No blobs found with prefix: {prefix}")
        for blob_name in blobs_to_delete:
            try:
                container_client.get_blob_client(blob_name).delete_blob()
                print(f"Deleted blob: {blob_name}")
            except ResourceNotFoundError as e:
                raise HTTPException(status_code=404, detail=f"Blob '{blob_name}' not found: {e}")
            except AzureError as e:
                raise HTTPException(status_code=400, detail=f"Blob storage error deleting '{blob_name}': {e}")
    except ResourceNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Container '{container_name}' not found: {e}")
    except AzureError as e:
        raise HTTPException(status_code=400, detail=f"Blob storage error in container '{container_name}': {e}")
    except Exception as e:
        print(f"Unexpected error deleting blobs with prefix '{prefix}': {e}")
 
 
# ===========================================================================
# Root
# ===========================================================================
 
@app.get("/")
async def root():
    return {"message": "Welcome to the Meridian AI API"}
 
 
@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "meridian-ai"}
 
 
# ===========================================================================
# Quiz Generation  —  POST /create-quiz
# ===========================================================================
 
 
 
# @app.post("/create-quiz")
# @app.post("/api/quiz/generate-quiz")
# @app.post("/api/generate-quiz")
@app.post("/generate-quiz")
async def create_quiz(request: CreateQuizRequest):
    try:
        print("Starting create-quiz...")
 
        if request.container_url:
            print(f"Processing container: {request.container_url}")
            try:
                container_client = ContainerClient.from_container_url(request.container_url)
                base_url = request.container_url.split("?")[0]
                sas_token = request.container_url.split("?")[1] if "?" in request.container_url else ""
                container_pdf_urls = []
                for blob in container_client.list_blobs():
                    if blob.name.lower().endswith(".pdf"):
                        blob_url = f"{base_url}/{blob.name}"
                        if sas_token:
                            blob_url += f"?{sas_token}"
                        container_pdf_urls.append(blob_url)
                print(f"Found {len(container_pdf_urls)} PDFs in container")
                request.pdf_urls.extend(container_pdf_urls)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Error accessing container: {e}")
 
        if not (request.pdf_urls or request.ocr_urls or request.docx_urls):
            raise HTTPException(
                status_code=400,
                detail="No content found. Please provide valid container_url or file URLs.",
            )
 
        with tempfile.TemporaryDirectory() as temp_folder:
            # Download standard PDFs
            for i, url in enumerate(request.pdf_urls):
                try:
                    download_pdf(url, temp_folder, f"downloaded_file_{i + 1}.pdf")
                except Exception as e:
                    print(f"Error downloading PDF from {url}: {e}")
 
            # Process OCR PDFs
            for i, ocr_url in enumerate(request.ocr_urls):
                try:
                    ocr_filename = f"ocr_file_{i + 1}.pdf"
                    download_pdf(ocr_url, temp_folder, ocr_filename)
                    ocr_path = os.path.join(temp_folder, ocr_filename)
                    total_pages = get_pdf_page_count(ocr_path)
                    os.remove(ocr_path)
 
                    analyze_result = await analyze_document(ocr_url, total_pages)
                    extracted_text = analyze_result.get("content", "")
                    limited_text = " ".join(extracted_text.split())
 
                    new_pdf_filename = f"ocr_file_{i + 1}_ocr.pdf"
                    pdf = FPDF()
                    pdf.set_auto_page_break(auto=True, margin=15)
                    pdf.add_page()
                    pdf.add_font("Arial", fname=font_file_path, uni=True)
                    pdf.set_font("Arial", size=12)
                    pdf.multi_cell(0, 5, limited_text)
                    new_pdf_path = os.path.join(temp_folder, new_pdf_filename)
                    pdf.output(new_pdf_path)
 
                    blob_name = ocr_url.split(f"/{CONTAINER_NAME_UPLOADS}/")[1].replace(".pdf", "_ocr.pdf")
                    with open(new_pdf_path, "rb") as f:
                        upload_blob_from_file(blob_name, BytesIO(f.read()), CONTAINER_NAME_UPLOADS)
                except Exception as e:
                    print(f"Error processing OCR file {ocr_url}: {e}")
 
            # Process DOCX files
            for i, docx_url in enumerate(request.docx_urls):
                try:
                    docx_filename = f"docx_file_{i + 1}.docx"
                    download_pdf(docx_url, temp_folder, docx_filename)
                    docx_path = os.path.join(temp_folder, docx_filename)
                    doc = Document(docx_path)
                    extracted_text = "\n".join([p.text for p in doc.paragraphs])
                    os.remove(docx_path)
 
                    limited_text = " ".join(extracted_text.split())
                    new_pdf_filename = f"docx_file_{i + 1}_converted.pdf"
                    pdf = FPDF()
                    pdf.set_auto_page_break(auto=True, margin=15)
                    pdf.add_page()
                    pdf.add_font("Arial", fname=font_file_path, uni=True)
                    pdf.set_font("Arial", size=12)
                    pdf.multi_cell(0, 5, limited_text)
                    new_pdf_path = os.path.join(temp_folder, new_pdf_filename)
                    pdf.output(new_pdf_path)
 
                    blob_name = docx_url.split(f"/{CONTAINER_NAME_UPLOADS}/")[1].replace(".docx", "_ocr.pdf")
                    with open(new_pdf_path, "rb") as f:
                        upload_blob_from_file(blob_name, BytesIO(f.read()), CONTAINER_NAME_UPLOADS)
                except Exception as e:
                    print(f"Error processing DOCX file {docx_url}: {e}")
                    raise HTTPException(status_code=500, detail=f"Error processing DOCX: {e}")
 
            # Read & chunk PDFs
            pdf_files = os.listdir(temp_folder)
            word_limit_per_pdf = 5000 // max(len(pdf_files), 1)
            total_chunks = []
 
            for pdf_file in pdf_files:
                pdf_path = os.path.join(temp_folder, pdf_file)
                try:
                    reader = PdfReader(pdf_path)
                    total_pages = len(reader.pages)
                    print(f"Processing {pdf_file} with {total_pages} pages...")
                except Exception as e:
                    raise HTTPException(status_code=422, detail=f"Error reading {pdf_file}: {e}")
                try:
                    pdf_content = process_pdf(pdf_path, 1, word_limit_per_pdf)
                    total_chunks.append(pdf_content)
                except Exception as e:
                    raise HTTPException(status_code=422, detail=f"Error processing {pdf_file}: {e}")
 
            # Combine content
            final_content = combine_and_truncate_content(total_chunks)
            print(f"Content word count: {len(final_content.split())}")
            content_list = (
                chunks_string(final_content, 3500) if len(final_content.split()) > 3500 else [final_content]
            )
 
            # Generate questions
            question_list = []
            if request.total_questions > 0:
                question_list.extend(
                    generate_question_store(content_list, request.total_questions, "mixed", request.question_type, request.language)
                )
            else:
                for difficulty, count in [("easy", request.easy_questions), ("medium", request.medium_questions), ("hard", request.hard_questions)]:
                    if count > 0:
                        question_list.extend(
                            generate_question_store(content_list, count, difficulty, request.question_type, request.language)
                        )
 
            if not question_list:
                raise HTTPException(status_code=404, detail="No questions generated for the given input.")
 
            return {"questions": question_list, "status": "success", "message": "Quiz created successfully."}
 
    except Exception as e:
        print(f"Error in create-quiz: {e}")
        return {"status": "failure", "message": str(e)}
 
 
# ===========================================================================
# Feedback  —  POST /feedback
# ===========================================================================
 
 
 
@app.post("/feedback", response_model=FeedbackResponse)
async def get_feedback(request: FeedbackRequest):
    try:
        feedback = score = strong_topics = weak_topics = sentiment = ""
        ratings = {}
 
        if not request.question or not request.correct_answer:
            raise HTTPException(status_code=422, detail="Missing required fields: question or correct_answer.")
 
        if request.question_type == 1:
            feedback, score, ratings, strong_topics, weak_topics, sentiment = desc_marking(
                request.question, request.user_answer, request.correct_answer, request.difficulty, request.language
            )
        elif request.question_type == 2:
            feedback, score = numerical_marking(
                request.question, request.user_answer, request.correct_answer, request.difficulty, request.language
            )
        else:
            raise HTTPException(status_code=400, detail="Invalid question_type. Use 1 (descriptive) or 2 (numerical).")
 
        return FeedbackResponse(
            feedback=feedback, score=score, ratings=ratings,
            strong_topics=strong_topics, weak_topics=weak_topics, sentiment=sentiment,
        )
    except HTTPException as e:
        return JSONResponse(status_code=e.status_code, content={"detail": e.detail})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected server error: {e}")
 
 
# ===========================================================================
# Embeddings  —  POST /create-embeddings
# ===========================================================================
 
 
 
@app.post("/create-embeddings")
async def create_embeddings(request: EmbeddingRequest):
    # Delete old embeddings if provided
    if request.existing_embedding_links:
        prefixes = set()
        for link in request.existing_embedding_links:
            try:
                blob_name = link.split(CONTAINER_NAME + "/")[1]
                prefixes.add(blob_name.rsplit("/", 1)[0])
            except IndexError as e:
                raise HTTPException(status_code=400, detail=f"Malformed embedding link: {link}: {e}")
        for prefix in prefixes:
            delete_blob(CONTAINER_NAME, prefix)
 
    with tempfile.TemporaryDirectory() as temp_folder:
        for i, url in enumerate(request.pdf_links):
            download_pdf(url, temp_folder, f"downloaded_file_{i + 1}.pdf")
 
        pdf_files = [f for f in os.listdir(temp_folder) if f.lower().endswith(".pdf")]
        total_chunks = []
        embedding_list = []
 
        for pdf_file in pdf_files:
            pdf_path = os.path.join(temp_folder, pdf_file)
            try:
                chunks = read_and_split_pdf_for_embedding(pdf_path, pdf_file)
                total_chunks += chunks
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Error processing {pdf_file}: {e}")
 
        for chunk in total_chunks:
            try:
                embedding_list.append(generate_embeddings(chunk[2]))
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Error generating embeddings: {e}")
 
        df = pd.DataFrame(total_chunks, columns=["page_no", "file_name", "text"])
        df["embedding"] = embedding_list
        csv_path = os.path.join(temp_folder, f"{request.folder_name}_embedding.csv")
        df.to_csv(csv_path, index=False)
 
        with open(csv_path, "rb") as f:
            upload_blob_from_file(f"{request.folder_name}_embedding.csv", BytesIO(f.read()), CONTAINER_NAME)
 
    new_link = f"https://{blob_service_client.account_name}.blob.core.windows.net/{CONTAINER_NAME}/{request.folder_name}_embedding.csv"
    return {"Embedding_links": new_link}
 
 
# ===========================================================================
# Chatbot  —  POST /initial-chatbot  |  POST /query-chatbot
# ===========================================================================
 
 
 
@app.post("/generate-personalized-content", response_model=PersonalizedContentResponse)
async def generate_personalized_content_route(request: PersonalizedContentRequest):
    try:
        if not request.weak_topics:
            raise HTTPException(status_code=422, detail="weak_topics is required.")
        content = generate_personalized_content(request.weak_topics, request.language)
        return PersonalizedContentResponse(personalized_content=content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating personalized content: {e}")
 
 
# ===========================================================================
# Proctoring  —  Face Registration / Verification / Detection / Submission
# ===========================================================================
 
 
 
@app.post("/delete-face")
async def detect_faces_id(username: str = Form(...), quiz_source: str = Form("mslearn")):
    """Delete stored face data for a user."""
    return await detect_faces(username, quiz_source)
 
 
@app.post("/api/register-face")
async def register_face_route(
    username: str = Form(...),
    image: UploadFile = File(...),
    quiz_source: str = Form("mslearn"),
):
    """Register a user's face for proctoring."""
    return await register_face(username, image, quiz_source)
 
 
@app.post("/verify-face")
async def verify_face_route(
    image: UploadFile = File(...),
    camera_no: int = Form(...),
    username: Optional[str] = Form(None),
    quiz_source: str = Form("mslearn"),
):
    """Verify a user's face — used both at quiz start and during exam."""
    try:
        return await verify_face(image, camera_no, username, quiz_source)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {e}")
 
 
@app.post("/proctoring/detect-faces")
async def detect_faces_route(image: UploadFile = File(...)):
    """Detect number of faces and analyze features in a frame."""
    if not image:
        raise HTTPException(status_code=400, detail="No image provided.")
    return await detect_faces(image)
 
 
@app.post("/submit-exam")
async def submit_exam_route(submission: ExamSubmission):
    """Submit exam with proctoring deviation summary."""
    return await submit_exam(submission, submission.quiz_source)
 
 
@app.get("/check-face-registration/{user_id}")
async def check_face_registration(user_id: str, quiz_source: str = "mslearn"):
    """Check whether a user has a registered face."""
    return {"isRegistered": check_user_registered(user_id, quiz_source)}
 
@app.post("/create-notes-from-text")
async def create_notes_from_text(
    text: str = Body(..., embed=True),
    isTipSheet: bool = Body(False, embed=True),
):
    """Generate notes from pre-extracted text (works for PDF, DOCX, TXT, or Word content)."""
    try:
        notes = _generate_notes_from_text(text, isTipSheet)
        return JSONResponse(content={"notes": notes}, status_code=200)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}")
 
 
 
# ===========================================================================
# Liveness / Blink Detection  —  POST /blink-detection
# ===========================================================================
 
@app.post("/blink-detection")
async def blink_detection(image: UploadFile = File(...)):
    """Detect blinks in a frame for liveness verification."""
    return await process_emotion_detection(image)
 
 
# ===========================================================================
# Drowsiness Detection  —  POST /detect-drowsiness
# ===========================================================================
 
@app.post("/detect-drowsiness")
async def detect_drowsiness(file: UploadFile = File(...)):
    """Analyze a frame for signs of drowsiness."""
    return await process_emotion_detection(file)
 
 
# ===========================================================================
# Emotion Detection  —  POST /detect-emotion
# ===========================================================================
 
@app.post("/detect-emotion")
async def detect_emotion(
    file: UploadFile = File(...),
    id: str = Form(...),
    background_tasks: BackgroundTasks = None,
):
    """Detect dominant emotion in a frame and persist results periodically."""
    return await process_emotion_detection(file, id, background_tasks)
 
 
# ===========================================================================
# Microsoft Learn  —  Courses & Quiz Generation
# ===========================================================================
 
 
 
def _resolve_correct_option_index(q: dict) -> int:
    """Map a raw 'answer' value (e.g. '1', '2') to a 0-based correctOptionIndex."""
    correct_answer = q.get("answer", q.get("Answer", ""))
    options = q.get("options", q.get("Options", []))
    try:
        match = re.match(r"(\d+)", str(correct_answer))
        if match:
            idx = int(match.group(1)) - 1
            return idx if 0 <= idx < len(options) else 0
        return options.index(correct_answer)
    except (ValueError, TypeError):
        return 0
 
 
@app.get("/ms-learn/courses")
async def get_microsoft_courses():
    """Get all available Microsoft Learn courses configured in the platform."""
    try:
        courses = get_all_courses()
        return {"courses": courses, "total": len(courses), "status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch courses: {e}")
 
 
@app.get("/ms-learn/courses/{course_id}")
async def get_microsoft_course(course_id: str):
    """Get a specific Microsoft Learn course by ID (e.g. AZ-900, AI-102)."""
    try:
        course = get_course(course_id.upper())
        if not course:
            raise HTTPException(status_code=404, detail=f"Course {course_id} not found")
        return {"course": course, "status": "success"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch course: {e}")
 
 
@app.post("/ms-learn/fetch-course-content")
async def fetch_ms_learn_content(request: MSLearnContentRequest):
    """Fetch and preview content from a Microsoft Learn course."""
    try:
        content = await fetch_course_content(request.course_id.upper(), request.max_modules)
        if not content or not content.get("total_content"):
            raise HTTPException(status_code=404, detail=f"No content found for course {request.course_id}")
        return {
            "status": "success",
            "course_id": content.get("course_id"),
            "course_name": content.get("course_name"),
            "category": content.get("category"),
            "modules_count": len(content.get("modules", [])),
            "total_duration_minutes": content.get("total_duration_minutes", 0),
            "content_preview": content.get("total_content", "")[:500] + "...",
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch course content: {e}")
 
 
@app.post("/ms-learn/generate-quiz")
async def generate_ms_learn_quiz(request: MSLearnQuizRequest):
    """Generate MCQ quiz questions from a Microsoft Learn course using the catalog scraper."""
    try:
        print(f"MS Learn quiz generation for: {request.course_id}")
        course = get_course(request.course_id.upper())
        if not course:
            raise HTTPException(status_code=404, detail=f"Course {request.course_id} not found")
 
        service = get_ms_learn_service()
        try:
            course_content = await service.fetch_course_content_for_quiz(
                request.course_id.upper(), max_modules=request.max_modules
            )
            content_text = service.prepare_content_for_quiz_generation(course_content, max_words=5000)
            if not content_text or len(content_text.strip()) < 100:
                raise HTTPException(status_code=422, detail="Insufficient content from Microsoft Learn.")
 
            content_list = chunks_string(content_text, 3500) if len(content_text.split()) > 3500 else [content_text]
            question_list = []
            for difficulty, count in [
                ("easy", request.easy_questions),
                ("medium", request.medium_questions),
                ("hard", request.hard_questions),
            ]:
                if count > 0:
                    qs = generate_question_store(content_list, count, difficulty, request.question_type, request.language)
                    question_list.extend(qs)
                    print(f"Generated {len(qs)} {difficulty} questions")
 
            if not question_list:
                raise HTTPException(status_code=404, detail="No questions could be generated from the content")
 
            return {
                "questions": question_list,
                "course": {
                    "courseId": course_content.course_id,
                    "courseName": course_content.course_name,
                    "category": course_content.category,
                    "modulesUsed": len(course_content.modules),
                    "totalDurationMinutes": course_content.total_duration_minutes,
                },
                "status": "success",
                "message": f"Generated {len(question_list)} questions for {course_content.course_name}",
            }
        finally:
            await service.close()
 
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error generating MS Learn quiz: {e}")
        return {"status": "failure", "message": str(e)}
 
 
@app.post("/ms-learn/generate-question-bank")
async def generate_ms_learn_question_bank(request: MSLearnQuestionBankRequest):
    """Generate a large question bank (200-250 MCQs) for a Microsoft Learn course in batches."""
    try:
        print(f"Question bank generation for: {request.course_id}")
        content_data = await fetch_course_content(request.course_id.upper(), request.max_modules)
        if not content_data or not content_data.get("total_content"):
            raise HTTPException(status_code=404, detail=f"No content for course {request.course_id}")
 
        total_content = content_data.get("total_content", "")
        course_name = content_data.get("course_name", request.course_id)
 
        service = get_ms_learn_service()
 
        class ContentWrapper:
            def __init__(self, content):
                self.total_content = content
 
        prepared_content = service.prepare_content_for_quiz_generation(ContentWrapper(total_content), max_words=14000)
        content_list = chunks_string(prepared_content, 3500) if len(prepared_content.split()) > 3500 else [prepared_content]
 
        all_questions = []
        batch_size = 25
 
        difficulty_targets = (
            {"mixed": request.total_questions}
            if request.total_questions > 0
            else {"easy": request.easy_questions, "medium": request.medium_questions, "hard": request.hard_questions}
        )
 
        for difficulty, target_count in difficulty_targets.items():
            generated_count = batch_num = 0
            while generated_count < target_count:
                current_batch = min(batch_size, target_count - generated_count)
                batch_num += 1
                print(f"  Batch {batch_num} [{difficulty}]: {current_batch} questions...")
                try:
                    questions = generate_question_store(
                        content_list, current_batch, difficulty, request.question_type, request.language
                    )
                    for q in questions:
                        q["question"] = q.get("Questions", q.get("Question", q.get("question", "")))
                        q["options"] = q.get("Options", q.get("options", []))
                        q["answer"] = q.get("Answer", q.get("answer", ""))
                        q["explanation"] = q.get("Explanation", q.get("explanation", ""))
                        q["difficulty"] = q.get("Difficulty", difficulty)
                        q.setdefault("questionId", str(uuid.uuid4()))
                        q["correctOptionIndex"] = _resolve_correct_option_index(q)
                    all_questions.extend(questions)
                    generated_count += len(questions)
                except Exception as e:
                    print(f"  Batch error: {e}")
                    if batch_num >= 5:
                        break
 
        if not all_questions:
            raise HTTPException(status_code=500, detail="Failed to generate any questions.")
 
        formatted = [
            {
                "questionId": q.get("questionId", str(uuid.uuid4())),
                "question": q.get("question", ""),
                "options": q.get("options", []),
                "correctOptionIndex": q.get("correctOptionIndex", 0),
                "difficulty": q.get("difficulty", "medium"),
                "explanation": q.get("explanation", ""),
            }
            for q in all_questions
            if q.get("question") and len(q.get("options", [])) == 4
        ]
 
        return {
            "status": "success",
            "course_id": request.course_id.upper(),
            "course_name": course_name,
            "total_questions": len(formatted),
            "difficulty_breakdown": {
                d: len([q for q in formatted if q["difficulty"] == d]) for d in ["easy", "medium", "hard"]
            },
            "questions": formatted,
        }
 
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to generate question bank: {e}")
 
 
@app.get("/ms-learn/catalog/refresh")
async def refresh_ms_learn_catalog():
    """Refresh the Microsoft Learn catalog cache."""
    try:
        service = get_ms_learn_service()
        catalog = service.fetch_catalog()
        return {
            "status": "success",
            "modules_count": len(catalog.get("modules", [])),
            "learning_paths_count": len(catalog.get("learningPaths", [])),
            "certifications_count": len(catalog.get("certifications", [])),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to refresh catalog: {e}")
 
 
# ===========================================================================
# Course Suggestion  —  POST /suggest-courses
# ===========================================================================
 
 
 
@app.post("/suggest-courses")
async def suggest_courses_endpoint(request: CourseSuggestionRequest):
    """Advanced AI-powered course recommendation using the MS Learn catalog."""
    try:
        user_profile = {
            "domain": request.domain,
            "skills": request.skills,
            "interests": request.interests,
            "performance_score": request.performance_score,
            "weak_areas": request.weak_areas,
            "completed_courses": request.completed_courses,
        }
 
        if request.responses and not request.domain:
            user_profile.update(extract_profile_from_responses(request.responses))
 
        courses_pool = request.available_courses or []
 
        courses_pool = request.available_courses or []
 
        if not courses_pool:
            raise HTTPException(status_code=400, detail="No courses found. Check your domain and interests.")
 
        result = suggest_courses_v2(user_profile=user_profile, available_courses=courses_pool)
        return {
            "status": "success",
            "suggestions": result["recommended_courses"],
            "recommended_courses": result["recommended_courses"],
            "total": len(result["recommended_courses"]),
            "extracted_profile": user_profile if request.responses else None,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate course suggestions: {e}")
 
 
# ===========================================================================
# Question Bank & Proctoring Microservice Routes
# ===========================================================================
 
 
 
def generate_questions_background(content: str, exam_code: str, target_count: int, difficulty: str = "medium"):
    """Background task (sync, so it runs in a worker thread and status polling stays responsive)."""
    try:
        questions = generate_jd_questions(chat_client_4o, content, target_count, difficulty)
        formatted = [{"questionId": str(uuid.uuid4()), **q} for q in questions]
        db_recurt.msquestionbanks_v2.update_one(
            {"courseId": exam_code},
            {"$set": {"questions": formatted, "totalQuestions": len(formatted), "status": "ready",
                      "generationError": None, "generatedAt": datetime.utcnow()}},
        )
        print(f"Generated {len(formatted)} verified questions for {exam_code}")
    except Exception as e:
        print(f"Background generation error for {exam_code}: {e}")
        db_recurt.msquestionbanks_v2.update_one(
            {"courseId": exam_code}, {"$set": {"status": "failed", "generationError": str(e)[:500]}}
        )


@app.post("/generate-from-bank")
@app.post("/api/generate-from-bank")
async def generate_from_bank(req: GenerateFromBankRequest):
    """Provision an assessment instantly from the pre-built question bank, shuffled."""
    upper_code = req.exam_code.strip().upper()
    if not upper_code:
        raise HTTPException(status_code=400, detail="exam_code is required.")
    try:
        bank_doc = db_recurt.msquestionbanks_v2.find_one({
    "courseId": upper_code,
    "status": "ready"
})
        if not bank_doc or not bank_doc.get("questions"):
            bank_doc = db_recurt["MS-FORM-2"].find_one({"courseId": "MS-FORM-2"})
        if not bank_doc or not bank_doc.get("questions"):
            raise HTTPException(status_code=404, detail="No suitable question bank found.")
 
        all_questions = bank_doc["questions"]
        import random
        random.shuffle(all_questions)
 
        assessment_link = f"/exam/{urllib.parse.quote(upper_code)}"
        db_recurt.msquestionbanks_v2.update_one(
            {"courseId": upper_code},
            {"$set": {
                "courseId": upper_code, "questions": all_questions, "totalQuestions": len(all_questions),
                "status": "ready", "createdAt": datetime.utcnow(), "updatedAt": datetime.utcnow(),
                "assessmentLink": assessment_link, "generationType": "fixed_bank",
            }},
            upsert=True,
        )
        db_recurt.exams.update_one(
            {"exam_code": upper_code},
            {"$set": {
                "exam_code": upper_code, "domain": req.domain,
                "title": f"Database Bank Assessment: {upper_code}",
                "duration_minutes": 60, "isActive": True, "updatedAt": datetime.utcnow(),
            }},
            upsert=True,
        )
        return {
            "message": f"Prepared {len(all_questions)} shuffled questions.",
            "exam_code": upper_code, "status": "ready",
            "assessmentLink": assessment_link, "totalQuestions": len(all_questions),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
 
 
@app.post("/generate-from-jd")
@app.post("/api/generate-from-jd")
@app.post("/generate-quiz-from-jd")
async def generate_from_jd(req: GenerateFromJDRequest, background_tasks: BackgroundTasks):
    """Accept a Job Description and kick off background question generation."""
    upper_code = req.exam_code.strip().upper()
    if not upper_code or not req.jd_text:
        raise HTTPException(status_code=400, detail="exam_code and jd_text are required.")
    # Mark as generating before replying, so polling never sees a stale "ready" pool
    db_recurt.msquestionbanks_v2.update_one(
        {"courseId": upper_code},
        {"$set": {"status": "generating", "questions": [], "totalQuestions": 0}},
        upsert=True,
    )
    background_tasks.add_task(
        generate_questions_background,
        content=req.jd_text,
        exam_code=upper_code,
        target_count=min(max(req.target_count or 50, 5), 150),
    )
    return {"message": "Generation started. Poll /quiz/bank/{exam_code} for status.", "exam_code": upper_code, "status": "generating"}
 
 
@app.get("/quiz/bank/{exam_code}")
@app.get("/api/quiz/bank/{exam_code}")
async def get_question_bank(exam_code: str):
    """Retrieve all questions for a specific exam code from msquestionbanks_v2."""
    try:
        upper_code = exam_code.upper()
        bank = db_recurt.msquestionbanks_v2.find_one({"courseId": upper_code})
        if not bank:
            bank = db.msquestionbanks_v2.find_one({"courseId": upper_code})
        if not bank:
            raise HTTPException(status_code=404, detail="Question bank not found")
        bank["_id"] = str(bank["_id"])
        return bank
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
 
 
@app.post("/proctoring/log")
async def log_proctoring_violation(req: ProctoringLogRequest):
    """Log a proctoring violation directly to the database."""
    return await log_violation(req, db)
 
 
@app.post("/start-monitoring")
async def start_monitoring(req: MonitoringStartRequest):
    """Initialize a proctoring session and return its metadata."""
    return await start_monitoring_session(req)
 
 
# ===========================================================================
# Entry Point
# ===========================================================================
 
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
 