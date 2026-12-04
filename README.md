# Edutech-LLM: AI-Powered Education Platform

A comprehensive FastAPI-based educational platform that provides **quiz generation**, **answer evaluation**, **AI chatbot**, **proctoring**, and **content processing** capabilities using Azure OpenAI services.

---

## 📁 Project Structure

| File | Description |
|------|-------------|
| `app.py` | Main FastAPI application with API endpoints |
| `model.py` | Core AI logic for question generation & evaluation |
| `rag_data_processing.py` | PDF processing, embeddings, and RAG operations |
| `proctor.py` | Face verification, proctoring, and exam monitoring |

---

## 🧠 MCQ Question Generation

### Code Location
**File:** `model.py`

### Key Functions

#### 1. `generate_question_store()` (Lines 450-542)
The **main orchestrator** function that handles all question generation.

```python
def generate_question_store(content_list, num_questions=15, difficulty="medium", question_type="mcq", language='english'):
```

**Parameters:**
- `content_list`: List of text content extracted from PDFs/documents
- `num_questions`: Number of questions to generate
- `difficulty`: `'easy'`, `'medium'`, or `'hard'`
- `question_type`: `'mcq'`, `'descriptive'`, or `'numerical'`
- `language`: Output language (supports english, arabic, hindi, polish, chinese)

**Returns:** List of formatted questions with structure:
```json
{
  "Questions": "Question text",
  "Options": ["Option 1", "Option 2", "Option 3", "Option 4"],
  "Answer": "Correct answer",
  "Difficulty": "medium",
  "Explanation": "Why this is correct"
}
```

---

#### 2. `get_mcq_question()` (Lines 58-194)
Generates MCQ questions using **GPT-4o** model.

```python
def get_mcq_question(content, num_questions=10, level='medium', language='english'):
```

**Process:**
1. Validates input parameters
2. Constructs a detailed prompt with difficulty-specific instructions
3. Calls Azure OpenAI GPT-4o model
4. Parses response to extract questions, options, correct answers, and explanations

**Prompt Instructions Include:**
- Generate exact number of questions
- 4 options per question (1 correct, 3 incorrect)
- Difficulty-appropriate complexity
- Exclude non-informative sections (preface, index, etc.)
- Distribute questions across content evenly

---

#### 3. `get_descriptive_question()` (Lines 197-318)
Generates open-ended descriptive questions for essay-type answers.

#### 4. `get_numerical_question()` (Lines 321-447)
Generates numerical/calculation-based questions.

---

### API Endpoint

**File:** `app.py` - `/create-quiz` endpoint (Lines 75-299)

```python
@app.post("/create-quiz")
async def trigger_task(request: CreateQuizRequest):
```

**Request Body:**
```json
{
  "pdf_urls": ["https://..."],
  "ocr_urls": ["https://..."],
  "docx_urls": ["https://..."],
  "question_type": "mcq",
  "easy_questions": 5,
  "medium_questions": 5,
  "hard_questions": 5,
  "language": "english"
}
```

**Flow:**
1. Download documents from URLs
2. Process OCR/DOCX files if needed
3. Extract and chunk text content
4. Generate questions for each difficulty level
5. Return formatted question list

---

## ✅ Answer Evaluation & Feedback

### Code Location
**File:** `model.py`

### Key Functions

#### 1. `desc_marking()` (Lines 548-680)
Evaluates **descriptive/essay answers** using AI.

```python
def desc_marking(question, student_response, correct_answer, difficulty, language='english'):
```

**Returns:**
- `feedback`: Detailed feedback for improvement
- `score`: 0-100 score
- `ratings`: Dictionary with ratings for:
  - Readability (1-10)
  - Grammar Correctness (1-10)
  - Answer Correctness (1-10)
  - Depth of Explanation (1-10)
  - Relevance and Conciseness (1-10)
- `strong_topics`: Areas where student excelled
- `weak_topics`: Areas needing improvement
- `sentiment`: Positive/Neutral/Negative

---

#### 2. `numerical_marking()` (Lines 683-760)
Evaluates **numerical/calculation answers**.

```python
def numerical_marking(question, student_answer, correct_answer, difficulty, language='english'):
```

**Returns:**
- `feedback`: Explanation of correctness
- `score`: 0-100 score

---

### API Endpoint

**File:** `app.py` - `/feedback` endpoint (Lines 321-371)

```python
@app.post("/feedback")
async def get_feedback(request: FeedbackRequest):
```

**Request Body:**
```json
{
  "question": "What is 2+2?",
  "correct_answer": "4",
  "user_answer": "4",
  "question_type": 1,   // 1 = descriptive, 2 = numerical
  "difficulty": "easy",
  "language": "english"
}
```

**Response:**
```json
{
  "ratings": {"readability": 8, "grammar_correctness": 9, ...},
  "feedback": "Excellent answer! ...",
  "score": "95",
  "strong_topics": "Mathematical reasoning",
  "weak_topics": "",
  "sentiment": "Positive"
}
```

---

## 🔄 Question Generation Flow

```
┌─────────────────────┐
│   /create-quiz      │
│   (app.py)          │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Download Files     │
│  (PDF/DOCX/OCR)     │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Extract Text       │
│  process_pdf()      │
│  (rag_data_         │
│   processing.py)    │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Chunk Content      │
│  chunks_string()    │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────────────────────┐
│  generate_question_store()          │
│  (model.py)                         │
│                                     │
│  ├─► get_mcq_question()             │
│  ├─► get_descriptive_question()     │
│  └─► get_numerical_question()       │
└─────────────────┬───────────────────┘
                  │
                  ▼
┌─────────────────────┐
│  GPT-4o API Call    │
│  Azure OpenAI       │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Parse & Format     │
│  Response           │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Return Questions   │
│  JSON Response      │
└─────────────────────┘
```

---

## 🔄 Answer Evaluation Flow

```
┌─────────────────────┐
│   /feedback         │
│   (app.py)          │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────────────────────┐
│  Check question_type                │
│                                     │
│  ├─► 1 (Descriptive)                │
│  │   └─► desc_marking()             │
│  │                                  │
│  └─► 2 (Numerical)                  │
│      └─► numerical_marking()        │
└─────────────────┬───────────────────┘
                  │
                  ▼
┌─────────────────────┐
│  GPT-4o API Call    │
│  Evaluate Answer    │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Return Feedback    │
│  + Score + Ratings  │
└─────────────────────┘
```

---

## 🔧 Configuration

### Environment Variables (`.env`)

```env
# Azure OpenAI
AZURE_OPENAI_ENDPOINT=<your-endpoint>
AZURE_OPENAI_API_KEY=<your-key>

# Azure Blob Storage
BLOB_CONNECTION_STRING=<connection-string>
CONTAINER_NAME_EMB=<embeddings-container>
CONTAINER_NAME_UPLOADS=<uploads-container>

# Azure Face API (Proctoring)
AZURE_FACE_API_ENDPOINT=<face-api-endpoint>
AZURE_FACE_API_SUBSCRIPTION_KEY=<subscription-key>
AZURE_FACE_API_FACELIST_ID=<facelist-id>

# Azure Speech (Audio transcription)
AZURE_SPEECH_KEY=<speech-key>
AZURE_SPEECH_REGION=<region>

# MongoDB
MONGODB_URI=<mongodb-uri>
```

---

## 📦 Dependencies

See `requirements.txt` for full list. Key dependencies:
- `fastapi` - Web framework
- `openai` - Azure OpenAI SDK
- `PyPDF2` - PDF processing
- `python-docx` - DOCX processing
- `azure-storage-blob` - Blob storage
- `mediapipe` - Face detection
- `deepface` - Emotion detection
- `pymongo` - MongoDB client

---

## 🚀 Running the Application

```bash
# Install dependencies
pip install -r requirements.txt

# Run the server
uvicorn app:app --host 0.0.0.0 --port 8000

# Or run directly
python app.py
```

---

## 📚 Other Features

### Chatbot
- `/initial-chatbot` - Initialize chatbot with embeddings
- `/query-chatbot` - Query the AI chatbot

### Proctoring
- `/register_face` - Register user face
- `/verify_face` - Verify face during exam
- `/proctoring/detect-faces` - Detect faces in image
- `/blink-detection/` - Liveliness detection
- `/detect_drowsiness/` - Drowsiness monitoring
- `/detect_emotion_deepface` - Emotion analysis

### Notes Generation
- `/create_notes` - Generate notes from PDF/DOCX
- `/generate_notes_from_youtube_video` - Notes from YouTube video
- `/generate_notes_from_external_audio` - Notes from audio files

### Personalized Learning
- `/generate-personalized-content` - Generate content based on weak topics

---

## 📝 API Summary

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/create-quiz` | POST | Generate quiz questions |
| `/feedback` | POST | Evaluate student answers |
| `/create-embeddings` | POST | Create document embeddings |
| `/initial-chatbot` | POST | Initialize chatbot |
| `/query-chatbot` | POST | Query AI chatbot |
| `/register_face` | POST | Register user face |
| `/verify_face` | POST | Verify user face |
| `/submit_exam` | POST | Submit exam with proctoring data |
| `/create_notes` | POST | Generate notes from document |
| `/generate-personalized-content` | POST | Generate personalized content |
