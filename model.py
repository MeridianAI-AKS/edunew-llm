from PyPDF2 import PdfReader
import os
import nltk
from fastapi import FastAPI, UploadFile, File, HTTPException
from nltk.tokenize import sent_tokenize, word_tokenize
from docx import Document
from pytube import YouTube
# from moviepy.video.io.VideoFileClip import VideoFileClip

from openai import AzureOpenAI
import time
import random
import subprocess
import string
import re
import tempfile
import yt_dlp 
import shutil
import azure.cognitiveservices.speech as speechsdk
import moviepy as mp


import openai
from rag_data_processing import *
import json


# Initialize NLTK
nltk.download('punkt', force=False)
nltk.download('punkt_tab', force=False)


# Initialize AzureOpenAI clients from environment variables
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT_40 = os.getenv("AZURE_OPENAI_ENDPOINT_40")
AZURE_OPENAI_ENDPOINT_4omini = os.getenv("AZURE_OPENAI_ENDPOINT_4omini")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")

chat_client_4o = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT_40,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=os.getenv("AZURE_OPENAI_API_VERSION_4O", "2024-12-01-preview")
)

chat_client_4o_mini = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT_4omini,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=os.getenv("AZURE_OPENAI_API_VERSION_4O_MINI", "2024-08-01-preview")
)

# Azure Speech SDK Configuration
user_config = {
    "subscription_key": os.getenv("AZURE_SPEECH_KEY"),
    "region": os.getenv("AZURE_SPEECH_REGION"),
    "language": "en-US",
}
 



##############################    ********* CREATE - QUIZ *********   ##############################


def get_mcq_question(content, num_questions=10, level='medium', language='english'):
    # Validate inputs
    if not isinstance(content, str) or not content.strip():
        print("Content must be a non-empty string.")
        raise HTTPException(status_code=400, detail="Content must be a non-empty string.")
    if not isinstance(num_questions, int) or num_questions <= 0:
        print("Number of questions must be a positive integer.")
        raise HTTPException(status_code=400, detail="Number of questions must be a positive integer.")
    if level.lower() not in ['easy', 'medium', 'hard', 'mixed']:
        print("Invalid difficulty level. Must be 'easy', 'medium', 'hard', or 'mixed'.")
        raise HTTPException(status_code=400, detail="Invalid difficulty level. Must be 'easy', 'medium', 'hard', or 'mixed'.")
    
    maxtokens = 4000

    difficulty_instruction = ""
    if level.lower() == 'mixed':
        difficulty_instruction = "* Mixed: Generate a diverse set of questions including easy, medium, and hard difficulty levels. but prority is maximum number of medium level questions"
    else:
        difficulty_instruction = f"""* Easy: Questions should cover basic facts and simple concepts.
      * Medium: Questions should require some understanding and the application of concepts.
      * Hard: Questions should challenge the respondent’s deeper understanding and ability to synthesize information."""

    prompt = f"""
    Generate exactly {num_questions} different MCQ questions based on the content provided. Each question should have 3 incorrect options and 1 correct option.
    
    Content: {content}

    Language: {language.capitalize()}
    
    Difficulty Level: {level.capitalize()}
    
    Instructions:
    - Generate only {num_questions} questions. Do not generate more or fewer questions in any case whatsoever.
    - The questions and answers must be in {language.capitalize()}. Ensure the questions should be clear and require the respondent to recall or recognize facts, terms, or concepts related to the content provided.
    - Ensure questions are appropriate for the specified difficulty level: 
      {difficulty_instruction}
    - Each question should have exactly 4 options (1 correct and 3 incorrect).
    - Questions should be neutral and objective, avoiding leading or judgmental phrasing.
    - Provide a correct answer and a concise explanation for each question.
    - Generate questions with respect to language provided. 
    - Exclude content from sections such as acknowledgments, prefaces, introductions, indexes, and other non-informative sections typically not related to the main subject matter.
    - Generate the questions evenly across different sections of the content to ensure a diverse and comprehensive set of questions. Don't stick to single portion for generating all questions.
    - Tags must be in ENGLISH LANGUAGE ONLY for Questions, Options, Correct Answer and Explanation.

    Generate each MCQ according to the following format:
    Question 1: [Your question here]
    1) [Choice 1]
    2) [Choice 2]
    3) [Choice 3]
    4) [Choice 4]
    Correct Answer: [Correct choice, e.g., 1) [Choice 1]]
    Explanation: [Concise explanation that explains the answer]
    """

    try:
        # Message payload for AI model
        message = [
            {"role": "system", "content": "You are an AI assistant that helps generate questions and answers from the content."},
            {"role": "user", "content": prompt}
        ]

        response = chat_client_4o.chat.completions.create(
        model=os.getenv("AZURE_OPENAI_4O_DEPLOYMENT", "gpt-4o-aiteam"),  # Replace with your deployment model name
        messages=message,
        temperature=0.7,
        max_tokens=maxtokens,
        top_p=0.95,
        frequency_penalty=0,
        presence_penalty=0,
        stop=None
        )

    except Exception as e:
        print(f"Error in AI model call")
        raise HTTPException(status_code=500, detail=f"Failed to generate MCQs due to internal error : {str(e)}")

    # Check response validity
    if not response or not hasattr(response, 'choices') or not response.choices:
        print("No response from model")
        raise HTTPException(status_code=500, detail="No valid response from the AI model.")

    response_text = response.choices[0].message.content
    print("DEBUG - Raw LLM Response:", response_text)
    # print(response_text)

    try:
        mcq_list = []
        # Support multiple question split patterns
        split_patterns = ["Question ", "السؤال ", "Pytanie ", "问题 ", "प्रश्न ", "Q: ", "Q "]
        
        # Find the first pattern that exists in the response
        pattern_used = "Question "
        for p in split_patterns:
            if p in response_text:
                pattern_used = p
                break
        
        questions = response_text.strip().split(pattern_used)

        if not questions or len(questions) <= 1:
            print("No valid questions found in response. Raw text:", response_text[:200])
            # Try a generic fallback if standard split failed
            questions = re.split(r'Question\s*[\d]+[:\s]*', response_text)
            if not questions or len(questions) <= 1:
                return []

        for q in questions[1:]:
            try:
                # Normalize lines
                lines = [line.strip() for line in q.strip().split("\n") if line.strip()]
                if not lines:
                    continue

                # Extract Question Text
                # The question might be on multiple lines before options start
                question_text = ""
                option_start_idx = -1
                for idx, line in enumerate(lines):
                    if re.match(r'^[1-4]\)', line):
                        option_start_idx = idx
                        break
                
                if option_start_idx != -1:
                    question_text = " ".join(lines[:option_start_idx]).strip()
                    # Remove leading question number if still present
                    question_text = re.sub(r'^[\d]+[:\s]*', '', question_text)
                else:
                    # Fallback if no options found via regex
                    if ":" in lines[0]:
                        question_text = lines[0].split(":", 1)[1].strip()
                    else:
                        question_text = lines[0]

                # Extract Options
                options = []
                correct_answer = "1"
                explanation = ""
                
                # Look for options, correct answer, and explanation
                for idx, line in enumerate(lines):
                    # Option regex
                    opt_match = re.match(r'^([1-4])\)\s*(.*)', line)
                    if opt_match:
                        options.append(opt_match.group(2).strip())
                    
                    # Correct Answer regex
                    ca_match = re.search(r'(?:Correct Answer|الإجابة الصحيحة|सही उत्तर|Prawidłowa odpowiedź|正确答案)[:\s]*([1-4])', line, re.I)
                    if ca_match:
                        correct_answer = ca_match.group(1)
                    
                    # Explanation regex
                    exp_match = re.search(r'(?:Explanation|التوضيح|التفسير|व्याख्या|Wyjaśnienie|解释)[:\s]*(.*)', line, re.I)
                    if exp_match:
                        explanation = " ".join(lines[idx:]).split(":", 1)[-1].strip()
                        # We might have captured the start, but explanation can be multiline.
                        # Stop searching lines once we find explanation keyword.
                        break

                if len(options) < 4:
                     print(f"Skipping question due to insufficient valid options ({len(options)}): {question_text[:50]}...")
                     continue

                mcq_list.append(["1", question_text, options, correct_answer, explanation])
            
            except Exception as item_error:
                print(f"Error parsing specific question: {str(item_error)}")
                continue

    except Exception as e:
        print(f"Unexpected error while processing the AI response : {str(e)}")
        return mcq_list # Return what we have

    return mcq_list


def get_descriptive_question(content, num_questions=5, level='medium', language='english'):

    # Validate inputs
    if not isinstance(content, str) or not content.strip():
        print("Content must be a non-empty string.")
        raise HTTPException(status_code=400, detail="Content must be a non-empty string.")
    if not isinstance(num_questions, int) or num_questions <= 0:
        print("Number of questions must be a positive integer.")
        raise HTTPException(status_code=400, detail="Number of questions must be a positive integer.")
    if level.lower() not in ['easy', 'medium', 'hard']:
        print("Invalid difficulty level. Must be 'easy', 'medium', or 'hard'.")
        raise HTTPException(status_code=400, detail="Invalid difficulty level. Must be 'easy', 'medium', or 'hard'.")

    maxtokens = 4000

    prompt = f"""
    Generate exactly {num_questions} descriptive questions based on the content provided. Each question should have a long, detailed answer, along with an explanation of how the answer was derived.
    
    Content: {content}

    Language: {language.capitalize()}
    
    Difficulty Level: {level.capitalize()}
    
    Instructions:
    - Generate only {num_questions} questions. Do not generate more or fewer questions in any case whatsoever.
    - The questions and answers must be in {language.capitalize()}. Ensure the questions are clear and require the respondent to recall or recognize facts, terms, or concepts related to the content provided above.
    - Provide strictly correct and detailed descriptive answers.
    - Include an explanation of how the answer was derived for each question.
    - The questions should be appropriate for the target audience, written in a neutral and objective manner.
    - Ensure questions are appropriate for the specified difficulty level:
      * Easy: Simple concepts with straightforward answers and explanations.
      * Medium: Questions requiring some analysis and multi-step answers with explanations.
      * Hard: Complex questions that require deep understanding and comprehensive answers with detailed explanations.
    - Avoid asking leading questions or those that require inferences or judgments.
    - Generate a correct answer and an explanation for each question.
    - Follow the format carefully (i.e., Question, Correct Answer, Explanation) as given below for each question.
    - Exclude content from sections such as acknowledgments, prefaces, introductions, indexes, and other non-informative sections typically not related to the main subject matter.
    - Generate all content (questions, answers, explanations) in {language.capitalize()}.
    - Tags must be in ENGLISH LANGUAGE ONLY for Questions, Correct Answer and Explanation.
    
    Generate the response according to the following format:
    Question 1: [Your question here]
    Correct Answer: [Answer]
    Explanation: [Explanation of how the answer was derived]
    """

    try:
        # Message payload for AI model
        message = [
            {"role": "system", "content": f"You are an AI assistant that generates accurate and well-structured questions and answers from the content."},
            {"role": "user", "content": prompt}
        ]

        response = chat_client_4o.chat.completions.create(
            model=os.getenv("AZURE_OPENAI_4O_DEPLOYMENT", "gpt-4o-aiteam"),  # Replace with your deployment model name
            messages=message,
            temperature=0.7,
            max_tokens=maxtokens,
            top_p=0.95,
            frequency_penalty=0,
            presence_penalty=0,
            stop=None
        )

    except Exception as e:
        print(f"Error in AI model call: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to generate descriptive questions due to internal error : {str(e)}")
    
    # Check response validity
    if not response or not hasattr(response, 'choices') or not response.choices:
        print("No valid response")
        raise HTTPException(status_code=500, detail=f"No valid response from the AI model : {str(e)}")

    response_text = response.choices[0].message.content
    # print("Response_Text:", response_text)

    try:
        desc_list = []
        questions = (response_text.strip().split("Question ") or 
                 response_text.strip().split("السؤال ") or
                 response_text.strip().split("Pytanie ") or
                 response_text.strip().split("问题 ") or
                 response_text.strip().split("प्रश्न "))

        if not questions or len(questions) == 1:
            print("ValueError")
            raise ValueError("No valid questions found in the response.")

        for q in questions[1:]:
            try:
                lines = [line.strip() for line in q.strip().split("\n") if line.strip()]
                if not lines:
                    continue
                
                # Question
                question_text = lines[0].split(":", 1)[1].strip() if ":" in lines[0] else lines[0]
                
                # Correct Answer
                correct_answer = ""
                ca_line = [line for line in lines if any(line.startswith(p) for p in ["Correct Answer", "الإجابة الصحيحة", "सही उत्तर", "Prawidłowa odpowiedź", "正确答案"])]
                if ca_line:
                    correct_answer = ca_line[0].split(":", 1)[1].strip() if ":" in ca_line[0] else ca_line[0]
                
                # Explanation
                explanation = ""
                exp_line = [line for line in lines if any(line.startswith(p) for p in ["Explanation", "التوضيح", "التفسير", "व्याख्या", "Wyjaśnienie", "解释"])]
                if exp_line:
                    # Capture everything from the explanation line onwards
                    idx = lines.index(exp_line[0])
                    explanation = " ".join(lines[idx:]).split(":", 1)[-1].strip()
                
                desc_list.append(["2", question_text, correct_answer, explanation])
            except Exception as item_error:
                print(f"Error parsing descriptive question: {item_error}")
                continue

            # print("DESC:", desc_list)
    except ValueError as ve:
        print(f"Parsing error: {str(ve)}")
        raise HTTPException(status_code=422, detail=f"Error parsing AI response: Invalid format : {str(ve)}")

    except Exception as e:
        print(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Unexpected error while processing the AI response : {str(e)}")

    return desc_list


def get_numerical_question(content, num_questions=10, level='medium', language='english'):

    # Validate inputs
    if not isinstance(content, str) or not content.strip():
        print("Content must be a non-empty string.")
        raise HTTPException(status_code=400, detail="Content must be a non-empty string.")
    if not isinstance(num_questions, int) or num_questions <= 0:
        print("Number of questions must be a positive integer.")
        raise HTTPException(status_code=400, detail="Number of questions must be a positive integer.")
    if level.lower() not in ['easy', 'medium', 'hard']:
        print("Invalid difficulty level. Must be 'easy', 'medium', or 'hard'.")
        raise HTTPException(status_code=400, detail="Invalid difficulty level. Must be 'easy', 'medium', or 'hard'.")
    
    maxtokens = 4000
    
    prompt = f"""
    Generate exactly {num_questions} different numerical type questions based on the content below. 
    Provide a correct numerical answer for each question.
    
    Content: {content}

    Language: {language.capitalize()}
    
    Difficulty Level: {level.capitalize()}
    
    Instructions:
    - Generate only {num_questions} questions. Do not generate more or fewer questions in any case whatsoever.
    - The questions must be in {language.capitalize()}. Ensure the questions should be clear and require the respondent to perform calculations or analyze numerical data related to the content.
    - Ensure questions are appropriate for the specified difficulty level:
      * Easy: Simple calculations with clear steps.
      * Medium: Multi-step problems requiring moderate calculations.
      * Hard: Complex calculations that require advanced understanding.
    - For each question, provide:
      * A clear question statement
      * The correct numerical answer
      * A full explanation of how to solve the problem, detailing each step and showing the calculations needed.
    - Exclude content from sections such as acknowledgments, prefaces, introductions, indexes, and other non-informative sections typically not related to the main subject matter.
    - Generate all content (questions, answers, explanations) in {language.capitalize()}.
    - Follow the format carefully (i.e., Question, Correct Answer, Explanation) as given below for each question.
    - Tags must be in ENGLISH LANGUAGE ONLY for Questions, Correct Answer and Explanation.
    

    Format:
    Question 1: [Your question here]
    Correct Answer: [Numerical answer here]
    Explanation: [Explanation of how the answer was derived, showing all steps involved]
    """

    try:
        # print("hehehehhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh")
        # Message payload for AI model
        message = [
            {"role": "system", "content": f"You are an AI assistant that generates accurate and well-structured questions and answers."},
            {"role": "user", "content": prompt}
        ]
    
        response = chat_client_4o.chat.completions.create(
            model=os.getenv("AZURE_OPENAI_4O_DEPLOYMENT", "gpt-4o-aiteam"),  # Replace with your deployment model name
            messages=message,
            temperature=0.7 ,
            max_tokens=maxtokens,
            top_p=0.95,
            frequency_penalty=0,
            presence_penalty=0,
            stop=None
        )

    except Exception as e:
        print(f"Error in AI model call: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to generate numerical questions due to internal error : {str(e)}")


    # Check response validity
    if not response or not hasattr(response, 'choices') or not response.choices:
        # raise ValueError("No valid questions found in the response.")
        print("No valid response from the AI model.")
        raise HTTPException(status_code=500, detail="No valid response from the AI model.")
    
    response_text = response.choices[0].message.content

    try:
        numerical_list = []
        questions = (response_text.strip().split("Question ") or 
                 response_text.strip().split("السؤال ") or
                 response_text.strip().split("Pytanie ") or
                 response_text.strip().split("问题 ") or
                 response_text.strip().split("प्रश्न "))

        for q in questions[1:]:
            try:
                lines = [line.strip() for line in q.strip().split("\n") if line.strip()]
                if not lines:
                    continue
                
                question_text = lines[0].split(":", 1)[1].strip() if ":" in lines[0] else lines[0]
                
                correct_answer = ""
                ca_line = [line for line in lines if any(line.startswith(p) for p in ["Correct Answer", "الإجابة الصحيحة", "सही उत्तर", "Prawidłowa odpowiedź", "正确答案"])]
                if ca_line:
                    correct_answer = ca_line[0].split(":", 1)[1].strip() if ":" in ca_line[0] else ca_line[0]
                
                explanation = ""
                exp_line = [line for line in lines if any(line.startswith(p) for p in ["Explanation", "التوضيح", "التفسير", "व्याख्या", "Wyjaśnienie", "解释"])]
                if exp_line:
                    idx = lines.index(exp_line[0])
                    explanation = " ".join(lines[idx:]).split(":", 1)[-1].strip()

                numerical_list.append(["3", question_text, correct_answer, explanation])
            except Exception as item_error:
                print(f"Error parsing numerical question: {item_error}")
                continue

    except ValueError as ve:
        print(f"Parsing error: {str(ve)}")
        raise HTTPException(status_code=422, detail=f"Error parsing AI response: Invalid format : {str(ve)}")

    except Exception as e:
        print(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Unexpected error while processing the AI response : {str(e)}")

    return numerical_list


def generate_question_store(content_list, num_questions=15, difficulty="medium", question_type="mcq", language='english'):

    # Validate inputs
    if not isinstance(content_list, list) or not all(isinstance(content, str) for content in content_list):
        print("Content list must be a list of non-empty strings.")
    if not content_list:
        print("Content list cannot be empty.")
    if not isinstance(num_questions, int) or num_questions <= 0:
        print("Number of questions must be a positive integer.")
    if difficulty.lower() not in ['easy', 'medium', 'hard']:
        print("Invalid difficulty level. Must be 'easy', 'medium', or 'hard'.")
    if question_type not in ['mcq', 'descriptive', 'numerical']:
        print("Unsupported question type. Must be 'mcq', 'descriptive', or 'numerical'.")
    
    print("Generating questions...")
    
    print(f"Starting generation of {num_questions} {question_type} questions in batches...")
    
    # Combine content if necessary
    combined_content = " ".join(content_list)
    
    # Batch configuration
    batch_size = 20 # Generate 20 questions per LLM call
    all_questions_raw = []
    
    # Dynamically call the appropriate function based on question_type
    try:
        if question_type == "mcq":
            question_generator = get_mcq_question
        elif question_type == "descriptive":
            question_generator = get_descriptive_question
            batch_size = 10 # Descriptive takes more space
        elif question_type == "numerical":
            question_generator = get_numerical_question
            batch_size = 15
        else:
            raise ValueError(f"Unsupported question_type: {question_type}")

        # Batching loop
        for start_idx in range(0, num_questions, batch_size):
            current_batch_count = min(batch_size, num_questions - start_idx)
            print(f"--- Generating batch {start_idx // batch_size + 1} (count: {current_batch_count}) ---")
            
            try:
                batch_results = question_generator(combined_content, num_questions=current_batch_count, level=difficulty, language=language)
                if batch_results:
                    all_questions_raw.extend(batch_results)
                    print(f"Successfully added {len(batch_results)} questions from batch.")
                else:
                    print(f"Batch {start_idx // batch_size + 1} returned no questions.")
            except Exception as batch_error:
                print(f"Warning: Batch {start_idx // batch_size + 1} failed: {str(batch_error)}")
                # Continue to next batch to maximize output
                continue

        if not all_questions_raw:
            print("All batches failed or returned no questions.")
            return []

    except Exception as e:
        print(f"Critical error in question generation loop: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to generate questions: {str(e)}")

    print(f"Total raw questions generated: {len(all_questions_raw)}")
    question_list = all_questions_raw

    formatted_questions = []
    try:
        for question in question_list:
            print("Starting ...")
            if question_type == "mcq" and question[0] == "1":
                print("MCQ")
                formatted_questions.append({
                    "Questions": question[1],
                    "Options": [question[2][0], question[2][1], question[2][2], question[2][3]],
                    "Answer": question[3],
                    "Difficulty": difficulty,
                    "Explanation": question[4]
                })
                print("Done")
            elif question_type == "descriptive" and question[0] == "2":
                print("Descriptive")
                formatted_questions.append({
                    "Questions": question[1],
                    "Answer": question[2],
                    "Difficulty": difficulty,
                    "Explanation": question[3]
                })
                print("Done")
            elif question_type == "numerical" and question[0] == "3":
                print("Numerical")
                formatted_questions.append({
                    "Questions": question[1],
                    "Answer": question[2],  # Assuming numerical questions have a correct answer stored similarly
                    "Difficulty": difficulty,
                    "Explanation": question[3]
                })
                print("Done")
            else:
                print(f"Skipping question due to type/format mismatch: {question_type=} {question[0]=}")
                # We don't raise error here, just skip one bad item
                continue
            
    except ValueError as ve:
        print(f"Formatting error")
        raise HTTPException(status_code=422, detail=f"Error formatting questions: Invalid format : {str(ve)}")

    except Exception as e:
        print(f"Unexpected error while formatting questions: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Unexpected error while processing questions : {str(e)}")

    print("Questions generated:", formatted_questions)
    print("Questions insertion process completed.")
    return formatted_questions  # Return the list of formatted questions


##############################    ********* GENERATE - FEEDBACK *********   ##############################


def desc_marking(question, student_response, correct_answer, difficulty, language='english'):
    # Validate inputs
    if not isinstance(question, str) or not question.strip():
        # print(status_code=400, detail="Question must be a non-empty string.")
        raise HTTPException(status_code=400, detail="Question must be a non-empty string.")
    # if not isinstance(student_response, str) or not student_response.strip():
        # print(status_code=400, detail="Student response must be a non-empty string.")
        # raise HTTPException(status_code=400, detail="Student response must be a non-empty string.")
    if not isinstance(correct_answer, str) or not correct_answer.strip():
        # print(status_code=400, detail="Correct answer must be a non-empty string.")
        raise HTTPException(status_code=400, detail="Correct answer must be a non-empty string.")
    if difficulty.lower() not in ['easy', 'medium', 'hard']:
        # print(status_code=400, detail="Invalid difficulty level. Must be 'easy', 'medium', or 'hard'.")
        raise HTTPException(status_code=400, detail="Invalid difficulty level. Must be 'easy', 'medium', or 'hard'.")
    if language.lower() not in ['english', 'arabic', 'hindi', 'polish', 'chinese']:
        # print(status_code=400, detail="Unsupported language. Supported languages are 'english', 'arabic', 'hindi', 'polish', and 'chinese'.")
        raise HTTPException(status_code=400, detail="Unsupported language. Supported languages are 'english', 'arabic', 'hindi', 'polish', and 'chinese'.")

    prompt = f"""
    Your task is to act as a feedback system where you need to evaluate and give feedback for the student's response to the question provided below.

    Question: {question}

    Student's Response: {student_response}

    Correct Answer: {correct_answer}

    Language: {language.capitalize()}

    Difficulty Level: {difficulty.capitalize()}

    Instructions:
    - Evaluate the student's response and provide a score between 0 to 100 based on correctness and relevance, considering the difficulty level.
    - For easier questions, you may be more lenient in grading, but still ensure that key concepts are covered.
    - For medium difficulty questions, ensure the response includes more detailed understanding and context.
    - For hard questions, expect comprehensive and in-depth responses, and be strict about the accuracy and relevance of the content.
    - Correct answer is provided just for reference do not mark on the basis of sentence to sentence matching. 
    - You will always give feedback for the student answer with the question. 
    - Feedback should be given in a manner where students can help themselves to improve. 
    - It should give 0 for the spam responses. 
    - There should not be any instructions in the response. 
    - Just for the reference if the score is greater than or equal to 50, it is considered as pass.
    - Generate feedback in {language.capitalize()}.
    - Evaluate the user's answer on the following criteria wrt {correct_answer}:
        - **Readability**: Rate from 1 to 10 (1 = Poor, 10 = Excellent).
        - **Grammar Correctness**: Rate from 1 to 10 (1 = Poor, 10 = Excellent).
        - **Answer Correctness**: Rate from 1 to 10 (1 = Completely incorrect, 10 = Completely accurate based on the content).
        - **Depth of Explanation**: Rate from 1 to 10 (1 = Lacks depth, 10 = Very thorough).
        - **Relevance and Conciseness**: Rate from 1 to 10 (1 = Irrelevant, 10 = Highly relevant and concise)
    - Identify and list the strong topics or areas where the student excelled, directly reflecting the key strengths highlighted in your feedback.
    - Similarly, identify and list the weak topics or areas where the student needs improvement. These should be specific concepts or titles directly tied to areas identified in the feedback analysis where the student's response lacks depth, clarity, accuracy, or relevance. If specific details are highlighted in the feedback, extract those to inform personalized content.
    - Analyze the overall sentiment expressed by the student in their response (Positive, Neutral, Negative).

    Generate feedback according to the below format:

    Feedback: [Your feedback here]
    Score: [Your score here]
    Ratings: [A Dictionary containing 'readability', 'grammar_correctness', 'answer_correctness', 'depth_of_explanation', and 'relevance_and_conciseness' ratings.]
    Strong Topics: [List the strong topics or areas where the student excelled, such as key concepts or effective explanations.]
    Weak Topics: [List the specific concepts or titles where the student needs improvement based on the feedback, focusing on areas identified in the analysis, such as missing details or inaccuracies.]
    Sentiment: [Overall sentiment of the student's response (Positive, Neutral, Negative).]
    """

    message = [
        {"role": "system", "content": "You are an AI assistant designed to provide feedback and grading for descriptive questions."},
        {"role": "user", "content": prompt}
    ]
    
    try:
        response = chat_client_4o_mini.chat.completions.create(
            model=os.getenv("AZURE_OPENAI_4O_MINI_DEPLOYMENT", "gpt-4o-mini-aiteam"),  # Ensure you're using the correct model name
            messages=message,
            temperature=0.7,
            max_tokens=300,
            top_p=0.95,
            frequency_penalty=0,
            presence_penalty=0
        )

        # Extract feedback and score from the response content
        response_content = response.choices[0].message.content.strip()

        # print("response_content:", response_content)
        
        # Extract feedback and score from the response content
        feedback_match = re.search(r'Feedback\s*:\s*(.*?)\s*Score\s*:', response_content, re.DOTALL)
        score_match = re.search(r'Score\s*:\s*(\d+)', response_content)

        strong_topics_match = re.search(r'Strong Topics\s*:\s*(.*)', response_content)
        weak_topics_match = re.search(r'Weak Topics\s*:\s*(.*)', response_content)
        sentiment_match = re.search(r'Sentiment\s*:\s*(.*)', response_content)
        
        feedback = feedback_match.group(1).strip() if feedback_match else "No feedback found."
        score = int(score_match.group(1).strip()) if score_match else 0  # Convert score to integer

        # Extract ratings dictionary
        ratings_match = re.search(r'Ratings\s*:\s*({.*?})', response_content, re.DOTALL)
        if ratings_match:
            ratings_str = ratings_match.group(1)
            # Use eval to convert string representation of the dict into an actual dictionary
            ratings = eval(ratings_str)
            # Ensure all ratings are integers
            ratings = {key.strip("'"): int(value) for key, value in ratings.items()}
        else:
            ratings = {
                'readability': 1,
                'grammar_correctness': 1,
                'answer_correctness': 1,
                'depth_of_explanation': 1,
                'relevance_and_conciseness': 1
            }

        # Identify strong and weak areas
        strong_topics = strong_topics_match.group(1).strip() if strong_topics_match else "No strong topics identified."
        weak_topics = weak_topics_match.group(1).strip() if weak_topics_match else "No weak topics identified."
       
        # Extract sentiment and emotions
        sentiment = sentiment_match.group(1).strip() if sentiment_match else "Sentiment not identified."

        # Debugging: Print the types of the variables
        print("Feedback:", feedback, "Type:", type(feedback))
        print("Score:", score, "Type:", type(score))
        print("Ratings:", ratings, "Type:", type(ratings))

        return feedback, str(score), ratings, strong_topics, weak_topics, sentiment  # Ensure this return statement is always reached

    except IndexError as e:
        print(f"No valid response from the AI model : {str(e)}")
        raise HTTPException(status_code=500, detail=f"No valid response from the AI model : {str(e)}")
    
    except Exception as e:
        print(f"Error occurred: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate feedback due to internal error : {str(e)}")


def numerical_marking(question, student_answer, correct_answer, difficulty, language='english'):

    # Validate inputs
    if not isinstance(question, str) or not question.strip():
        # print(status_code=400, detail="Question must be a non-empty string.")
        raise HTTPException(status_code=400, detail="Question must be a non-empty string.")
    if not isinstance(student_answer, (str, int, float)):
        # print(status_code=400, detail="Student answer must be a number or a non-empty string.")
        raise HTTPException(status_code=400, detail="Student answer must be a number or a non-empty string.")
    if not isinstance(correct_answer, (str, int, float)):
        # print(status_code=400, detail="Correct answer must be a number or a non-empty string.")
        raise HTTPException(status_code=400, detail="Correct answer must be a number or a non-empty string.")
    if difficulty.lower() not in ['easy', 'medium', 'hard']:
        # print(status_code=400, detail="Invalid difficulty level. Must be 'easy', 'medium', or 'hard'.")
        raise HTTPException(status_code=400, detail="Invalid difficulty level. Must be 'easy', 'medium', or 'hard'.")
    
    prompt = f"""
    Your task is to evaluate and provide feedback for a student’s numerical answer to the following question.

    Question: {question}

    Student's Answer: {student_answer}

    Correct Answer: {correct_answer}

    Language: {language.capitalize()}

    Difficulty Level: {difficulty.capitalize()}

    Instructions:
    - Assess the student’s numerical answer in relation to the correct answer.
    - Provide a score between 0 and 100 based on the accuracy of the student’s response.
    - Offer feedback that explains why the answer is correct or incorrect, and how the student can improve.
    - Focus on the correctness and methodology, not exact phrasing.
    - Provide 0 for responses deemed as spam or irrelevant.
    - Generate feedback in {language.capitalize()}.

    Generate feedback according to the below format:

    Feedback : [Feedback]
    Score: [Score]
    """

    message = [
        {"role": "system", "content": "You are an AI assistant designed to provide feedback and grading for numerical questions."},
        {"role": "user", "content": prompt}
    ]
    
    try:
        response = chat_client_4o_mini.chat.completions.create(
            model=os.getenv("AZURE_OPENAI_4O_MINI_DEPLOYMENT", "gpt-4o-mini-aiteam"),  # Replace with your deployment model name
            messages=message,
            temperature=0.7,
            max_tokens=300,
            top_p=0.95,
            frequency_penalty=0,
            presence_penalty=0
        )
            
        # Extract feedback and score from the response content
        response_content = response.choices[0].message.content.strip()
        print("Response:", response_content)

        feedback_match = re.search(r'Feedback\s*:\s*(.*?)\s*Score\s*:', response_content, re.DOTALL)
        score_match = re.search(r'Score\s*:\s*(\d+)', response_content)

        feedback = feedback_match.group(1).strip() if feedback_match else "No feedback found."
        score = score_match.group(1).strip() if score_match else "0"
        
        return feedback, score  
    
    except IndexError as e:
        print(f"No valid response from the AI model : {str(e)}")
        raise HTTPException(status_code=500, detail=f"No valid response from the AI model : {str(e)}")

    except Exception as e:
        print(f"Error occurred: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate feedback due to internal error : {str(e)}")


####################################    ********* CHATBOT *********   ####################################


def language_correct_query(query):
    message = [
        {"role": "system", "content": "You are an AI assistant that helps to identify and extract the language, fixes the typing error and change the any language into English language content by understanding the user query."},
        {"role": "user", "content": f"""Your task is to identify and extract the language of the query string, fix any typing errors, and change the language of input content into English if it is in another language. Give the response always in JSON format only.\n\nInput Content: {query}\n\nImportant instructions: \n1. Your task is to identify the language of content.\n2. Generate the modified content by fixing the typing error and translating to English if necessary.\n\nKey Entities for the JSON response:\n1. Language\n2. Modified Content\n\nExtracted JSON Response:"""}
    ]

    try:
        response = chat_client_4o_mini.chat.completions.create(
            model="gpt-4o-mini-aiteam",
            messages=message,
            temperature=0.7,
            max_tokens=800,
            top_p=0.95,
            frequency_penalty=0,
            presence_penalty=0,
            stop=None
        )

        choices = response.choices
        if not choices:
            # print("No choices found in the response.")
            raise ValueError("No choices found in the response.")

        content = choices[0].message.content
        if not content:
            # print("Content field is missing or empty in the response.")
            raise ValueError("Content field is missing or empty in the response.")
        # Remove markdown and backticks
        json_str = content.strip('```json\n').strip('```')
        # Parse JSON string
        json_data = json.loads(json_str)
        # Extract 'Modified Content'
        modified_content = json_data.get("Modified Content")
        if modified_content is None:
            # print("Modified Content not found in the response.")
            raise ValueError("Modified Content not found in the response.")
        return {"Language": json_data.get("Language"), "Modified Content": modified_content}

    except json.JSONDecodeError as e:
        print(f"Error parsing JSON: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to parse JSON response from language correction API : {str(e)}")
    except ValueError as e:
        print(f"ValueError: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    except KeyError as e:
        print(f"KeyError: {e}")
        raise HTTPException(status_code=500, detail=f"Error extracting data from the response : {str(e)}")
    except Exception as e:
        print(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred during query correction : {str(e)}")


def get_response_from_query(query, content, language):
    print("query given:", query)
    print("language given:", language)

    # Validate inputs
    if not isinstance(query, str) or not query.strip():
        print(f'status_code=400, detail="User query must be a non-empty string."')
        raise HTTPException(status_code=400, detail="User query must be a non-empty string.")
    if not isinstance(content, str) or not content.strip():
        print(f'status_code=400, detail="Content must be a non-empty string."')
        raise HTTPException(status_code=400, detail="Content must be a non-empty string.")
    
    prompt_template = f"""
    Your task is to follow the chain of thought method to first extract an accurate answer for the given user query, and provided input content. Then change the language of the response into {language}. Provide the response in JSON format only with 'bot_answer' and 'scope' as keys.

    Input Content: {content}

    User Query: {query}


    Important Points:
    1. The answer should be relevant to the input text.
    2. Answer complexity should match the input content.
    3. If input content is missing, direct the user to provide content.
    4. Answers should be safe and appropriate. If not, give instructions to the user.
    5. If the user query is out of scope, set the 'scope' key to False. The scope must be true in case of greetings and normal conversation.
    6. Remember to provide crisp and short answer which allow 3 sentences as maximum number of sentences.

    Generate query_reponse according to the below format:
    Query : [query_response]
    """

    message = [
        {"role": "system", "content": f"You are an AI assistant that helps to answer the questions from the given content in {language} language."},
        {"role": "user", "content": prompt_template}
    ]

    try:
        response = chat_client_4o_mini.chat.completions.create(
            model="gpt-4o-mini-aiteam",
            messages=message,
            temperature=0.7,
            max_tokens=800,
            top_p=0.95,
            frequency_penalty=0,
            presence_penalty=0,
            stop=None
        )
        print("response generated:", response)

        # Attempt to parse the JSON response content
        bot_message_content = response.choices[0].message.content
        print("Raw response content:", bot_message_content)

        

        try:
            # Try to load the response content as JSON
            print("1")
            json_str = bot_message_content.strip('```json').strip('```').strip()
            print("2", json_str)

            # Replace Python-style booleans with JSON-style booleans
            json_str = json_str.replace("True", "true").replace("False", "false")

            # Load the JSON string
            json_response = json.loads(json_str)
            print("Json response:", json_response)

            # Validate the structure of the JSON response
            if 'bot_answer' in json_response and 'scope' in json_response:
                if json_response['scope']:  # When scope is True
                    print("model bot:", json_response['bot_answer'])
                    return json_response['bot_answer']
                else:  # When scope is False
                    print("Query asked is outside the content.")
                    return "The query asked is outside the scope of the content."
            else:
                raise ValueError("Invalid response format from the AI model.")
        except json.JSONDecodeError as e:
            # Fallback if JSON parsing fails
            print(f"Invalid response format from the AI model. JSON decoding error: {e}")


    # except open.error.InvalidRequestError as e:
    #     print(f"OpenAI request failed: {e}")
    #     return {"error": "Content policy violation or invalid request. Please modify the prompt or input."}

    except json.JSONDecodeError as e:
        print(f'status_code=500, detail="Failed to parse JSON response from the AI model: {str(e)}"')
        # Raise an error or return a fallback response
        raise ValueError("Failed to parse JSON response from the AI model.")

    except Exception as e:
        print(f"Error occurred: {e}")
        # Raise a general exception or return a fallback response
        raise ValueError(f"Failed to generate a response due to internal error: {str(e)}")


# follow up chatbot
def check_follow_up(current_query, previous_queries, previous_answers): 

    # Ensure we have at least one previous queries
    if not previous_queries:
        return {"Output_query": current_query}

    # Prepare the previous queries and answers based on how many are available
    previous_queries_to_consider = previous_queries[-3:]  # Get the last three or fewer
    previous_answers_to_consider = previous_answers[-3:]    # Get the last three or fewer

    message = [
        {"role": "system", "content": "You are an AI assistant that helps to identify the follow up query if yes then changes the current query accordingly. Give the response in JSON."},
        {"role": "user", "content": f"""
        Your task is to helps to identify the query string whether it is follow up query or not by analysing the current query, 
        the previous queries, and their responses. If the current query is the follow up query then change the question of 
        current query according to previous queries. Give the response always in the json format only.
            Current query: {current_query}
        """}
    ]
    # Add previous queries and answers to the message
    for i, (query, answer) in enumerate(zip(previous_queries_to_consider, previous_answers_to_consider), start=1):
        message[1]["content"] += f"""
            Previous query {i}: {query}
            Previous answer {i}: {answer}"""
    
    # Keys for the JSON response
    message[1]["content"] += """
        Keys for the JSON response:
        - Output_query

        Important instructions:
        1. Identify whether the current query is a follow-up or not.
        2. If the current query is a follow-up, modify it based on the history.
        3. If not, return the current query unchanged.
        4. Return the original query, if the query is greeting or general conversation, do not modify it.
        Extracted JSON Response:"""
 
    response = chat_client_4o_mini.chat.completions.create(
      model="gpt-4o-mini-aiteam", # model = "deployment_name"
      messages = message,
      temperature=0.7,
      max_tokens=100,
      top_p=0.95,
      frequency_penalty=0,
      presence_penalty=0,
      stop=None,
      response_format = {"type": "json_object"}
    )
    # Loading the response as a JSON object
    response = response.choices[0].message.content
    print(response)
    return response


####################################    ********* PERSONALIZED FEEDBACK *********   ####################################


def generate_personalized_content(weak_topics: str, language: str = 'english'):
    # Validate the input for weak topics
    if not weak_topics.strip():
        raise ValueError("Weak topics must not be empty.")
    
    # Split weak topics into a list
    topics_list = [topic.strip() for topic in weak_topics.split(',')]
    num_topics = len(topics_list)
 
    if num_topics == 0:
        raise ValueError("No valid topics provided.")
   
    # Set the maximum tokens per topic to 150
    tokens_per_topic = 150

    print("Tokens:", tokens_per_topic * num_topics)
    
    prompt = f"""
    Your task is to generate personalized content for a student to help improve their understanding in the following weak topics which contains comma separated topics:

    **Weak Topics**: {weak_topics}

    **Language**: {language.capitalize()}

    ### Instructions:
    - Generate the content in **{language.capitalize()}** that explains each weak topic in a simple, understandable manner.
    - Ensure the explanation includes key concepts, examples, and suggestions on how the student can improve in these areas.
    - Make the content engaging and relevant to the student's skill level.
    - The content for each weak topic should not exceed {tokens_per_topic} tokens.

    For each weak topic, please provide:

    1. **Topic**: {{weak_topic}}
       - **Explanation**: Provide a concise and clear explanation of the topic approx one line.
       - **Key Concepts**: List important concepts related to the topic approx one line.
       - **Examples**: Provide examples that make it easy to understand approx one line.
       - **Suggestions**: Offer tips for the student to improve in this topic approx one line.

    ### Formatting Notes:
    - If there are multiple weak topics separated by commas or semicolons, generate the content for each of them separately.
    - Structure the output like this for each weak topic with max {tokens_per_topic} tokens for each week topic:

    Example format:
    1. **Topic 1**:
       - **Explanation**: Explain in detail.
       - **Key Concepts**: Mention important concepts for it.
       - **Examples**: Provide examples to clarify the topic.
       - **Suggestions**: Tips for the student to improve in this area.

    2. **Topic 2**:
       - **Explanation**: Explain it in detail.
       - **Key Concepts**: Mention important concepts.
       - **Examples**: Provide examples to clarify.
       - **Suggestions**: Tips for improvement.

    Repeat this structure for each weak topic."""
    
    message = [
        {"role": "system", "content": "You are an AI assistant designed to generate personalized learning content based on weak topics."},
        {"role": "user", "content": prompt}
    ]
 
    try:
        response = chat_client_4o_mini.chat.completions.create(
            model="gpt-4o-mini-aiteam",  # Ensure you're using the correct model
            messages=message,
            temperature=0.7,
            max_tokens=tokens_per_topic * num_topics + 200,  # Set the limit based on number of topics + 200 (buffer)
            top_p=0.95,
            frequency_penalty=0,
            presence_penalty=0
        )
        
        # Extract content from the response
        response_content = response.choices[0].message.content.strip()
        print("Response:", response_content)
 
        return response_content
 
    except Exception as e:
        raise Exception(f"Error generating personalized content: {str(e)}")



def extract_text_from_file(file_path: str) -> str:
    """Extracts text from a local PDF or DOCX file."""
    try:
        # Check the file extension
        if file_path.endswith(".pdf"):
            return extract_text_from_pdf(file_path)
        elif file_path.endswith(".docx"):
            return extract_text_from_docx(file_path)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format. Only PDF and DOCX are supported.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading file: {str(e)}")

def extract_text_from_pdf(file_path: str) -> str:
    """Extracts text from a PDF file."""
    try:
        pdf_reader = PdfReader(file_path)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading PDF: {str(e)}")

def extract_text_from_txt(file_path: str) -> str:
    """Extracts text from a TXT file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()
        return text.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading TXT file: {str(e)}")
    
def extract_text_from_docx(file_path: str) -> str:
    """Extracts text from a DOCX file."""
    try:
        doc = Document(file_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading DOCX: {str(e)}")

def generate_notes_with_gpt(text: str) -> str:
    """Generates notes using GPT model."""
    prompt = f"Generate detailed notes from the following content. Avoid using any special characters like ** or other formatting symbols in the output.\n{text}"
    try:
        # Replace this with the actual GPT model call
        response = chat_client_4o_mini.chat.completions.create(
            model="gpt-4o-mini-aiteam",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000,
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating notes: {str(e)}")


def download_video_temp(youtube_url):
    try:
        # Create a temporary directory to store the video
        temp_dir = tempfile.mkdtemp()
        print(f"Temporary directory created at: {temp_dir}")

        # Initialize YouTube object
        yt = YouTube(youtube_url)

        # Select the best progressive stream (video + audio)
        stream = yt.streams.filter(progressive=True, file_extension='mp4').order_by('resolution').desc().first()
        
        if not stream:
            raise Exception("No valid stream found for download.")

        # Get the video filename and download it to the temporary directory
        video_filename = stream.default_filename
        video_path = os.path.join(temp_dir, video_filename)
        
        print(f"Downloading video: {video_filename}...")
        stream.download(output_path=temp_dir)

        return video_path, temp_dir

    except Exception as e:
        print(f"An error occurred while downloading the video: {e}")
        raise HTTPException(status_code=500, detail=f"Error downloading video: {str(e)}")
        
# Function to extract audio from video
def extract_audio_from_video(video_file_path):
    try:
        video = mp.VideoFileClip(video_file_path)
        audio_path = video_file_path.rsplit(".", 1)[0] + ".wav"
        video.audio.write_audiofile(audio_path)
        video.close()  # Close the file to release resources
        return audio_path
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error extracting audio: {str(e)}")

def transcribe_audio(audio_file_path):
    try:
        speech_config = speechsdk.SpeechConfig(subscription=user_config["subscription_key"], region=user_config["region"])
        speech_config.speech_recognition_language = user_config["language"]
        audio_config = speechsdk.audio.AudioConfig(filename=audio_file_path)
        recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)
 
        recognized_text = []
        done = False
 
        def recognized_handler(evt):
            if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
                recognized_text.append(evt.result.text)
 
        def stopped_handler(evt):
            nonlocal done
            done = True
 
        recognizer.recognized.connect(recognized_handler)
        recognizer.session_stopped.connect(stopped_handler)
 
        recognizer.start_continuous_recognition()
        while not done:
            pass
        recognizer.stop_continuous_recognition()
 
        return " ".join(recognized_text)
 
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during audio transcription: {str(e)}")

# Function to generate notes using GPT
def generate_notes_from_text(text):
    prompt = f"Generate detailed notes from the following content. Avoid using any special characters like ** or other formatting symbols in the output.\n{text}"
    try:
        response = chat_client_4o_mini.chat.completions.create(
            model="gpt-4o-mini-aiteam",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000,
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Azure OpenAI API error: {str(e)}")

def download_audio_temp(external_audio_url):
    """
    Downloads an audio file from the given URL and stores it in a temporary directory.
    """
    try:
        # Create a temporary directory
        temp_dir = tempfile.mkdtemp()

        # Determine the file name from the URL
        audio_filename = os.path.join(temp_dir, "downloaded_audio.mp3")

        # Download the audio file
        response = requests.get(external_audio_url, stream=True)
        if response.status_code != 200:
            raise Exception(f"Failed to download audio file. Status code: {response.status_code}")

        # Save the downloaded audio to the temporary directory
        with open(audio_filename, 'wb') as audio_file:
            for chunk in response.iter_content(chunk_size=8192):
                audio_file.write(chunk)

        return audio_filename, temp_dir

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error downloading audio: {str(e)}")
    

def generate_tip_sheet_with_gpt(text: str) -> str:
    """
    Generates a TipSheet (short summary or actionable tips) from the input text using GPT.
    
    This function uses GPT to summarize key takeaways and generate actionable items.
    """
    prompt = f"Generate a TipSheet from the following content. Provide only key takeaways or actionable tips.\n\nContent:\n{text}\n\nTipSheet:"
    try:
        # Replace this with the actual GPT model call
        response = chat_client_4o_mini.chat.completions.create(
            model="gpt-4o-mini-aiteam",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000,
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating TipSheet: {str(e)}")