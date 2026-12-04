from pydantic import BaseModel
from typing import List, Optional

class MSLearnQuestionBankRequest(BaseModel):
    course_id: str
    easy_questions: int = 75
    medium_questions: int = 100
    hard_questions: int = 75
    total_questions: int = 0
    question_type: str = "mcq"
    language: str = "english"
    max_modules: int = 15


class CourseSuggestionRequest(BaseModel):
    domain: Optional[str] = None
    skills: List[str] = []
    interests: List[str] = []
    performance_score: float = 0.0
    weak_areas: List[str] = []
    completed_courses: List[str] = []
    responses: Optional[List[dict]] = None
    available_courses: Optional[List[dict]] = None
    use_catalog_search: bool = True


class GenerateFromBankRequest(BaseModel):
    exam_code: str
    domain: Optional[str] = "TECHNICAL"


class GenerateFromJDRequest(BaseModel):
    exam_code: str
    jd_text: str
    domain: Optional[str] = "TECHNICAL"
    target_count: Optional[int] = 50


class ProctoringLogRequest(BaseModel):
    courseId: str
    violationType: str
    details: Optional[str] = ""
    candidateId: Optional[str] = None


class MonitoringStartRequest(BaseModel):
    exam_code: str
    candidate_id: str
    session_id: Optional[str] = None


class MSLearnCourseResponse(BaseModel):
    courseId: str
    courseName: str
    category: str
    planUrl: str
    learnerGroupId: str
    certificationUid: Optional[str] = None


class MSLearnContentRequest(BaseModel):
    course_id: str
    max_modules: int = 10


class MSLearnQuizRequest(BaseModel):
    course_id: str
    question_type: str = "mcq"
    easy_questions: int = 3
    medium_questions: int = 4
    hard_questions: int = 3
    language: str = "english"
    max_modules: int = 5

class ExamSubmission(BaseModel):
    username: str
    quiz_id: str
    fullscreen_exit_count: int
    deviation_count: int
    submission_status: str
    noise_count: int
    quiz_source: str = "mslearn"


class InitialChatbotRequest(BaseModel):
    foldername: str
    blob_url: str


class MessageHistory(BaseModel):
    bot_answer: str
    user_query: str


class QueryChatbotRequest(BaseModel):
    foldername: str
    query: str
    history: List[MessageHistory]

class PersonalizedContentRequest(BaseModel):
    weak_topics: str
    language: str = "english"


class PersonalizedContentResponse(BaseModel):
    personalized_content: str

class EmbeddingRequest(BaseModel):
    pdf_links: List[str]
    folder_name: str
    existing_embedding_links: Optional[List[str]] = []


class FeedbackRequest(BaseModel):
    question: str
    correct_answer: str
    user_answer: str
    question_type: int  # 1 = descriptive, 2 = numerical
    difficulty: str
    language: str = "english"


class FeedbackResponse(BaseModel):
    ratings: dict[str, int]
    feedback: str
    score: str
    strong_topics: str
    weak_topics: str
    sentiment: str    


class CreateQuizRequest(BaseModel):
    container_url: Optional[str] = None
    pdf_urls: List[str] = []
    ocr_urls: List[str] = []
    docx_urls: List[str] = []
    question_type: str
    easy_questions: int = 0
    medium_questions: int = 0
    hard_questions: int = 0
    total_questions: int = 0
    language: str = "english"    
