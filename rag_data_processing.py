import time
import zipfile
import os
import re
import sys
import shutil
import itertools
import requests
import pandas as pd
import numpy as np
from PyPDF2 import PdfReader
from openai import AzureOpenAI
from nltk.tokenize import sent_tokenize
import json
import ast
from sklearn.metrics.pairwise import cosine_similarity
from fastapi import FastAPI, UploadFile, File, HTTPException
import PyPDF2

from azure.core.credentials import AzureKeyCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
import azure.cognitiveservices.speech as speechsdk
from pydub import AudioSegment
AudioSegment.converter = r"C:\ffmpeg\bin\ffmpeg.exe"




client = AzureOpenAI(
  api_key = os.getenv("AZURE_OPENAI_API_KEY"),
  api_version = os.getenv("AZURE_OPENAI_API_VERSION_EMBEDDING", "2023-05-15"),
  azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT_EMBEDDING")
)


##############################    ********* CREATE - QUIZ *********   ##############################


# Split Content into chunks
def chunks_string(text, tokens):
    # Validate input types
    if not isinstance(text, str):
        print("Text must be a string.")
        raise TypeError("Text must be a string.")
    if not isinstance(tokens, int) or tokens <= 0:
        print("Token count must be a positive integer.")
        raise ValueError("Token count must be a positive integer.")

    # Initialize variables
    segments = []
    len_sum = 0
    k = 0

    # Split the text into sentences
    try:
        raw_list = sent_tokenize(text)
    except Exception as e:
        print(f"Error tokenizing text: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to tokenize text: {str(e)}")


    # Iterate the Sentences one-by-one
    for i in range(len(raw_list)):

      # Split that sentence into tokens
      x1 = len(raw_list[i].split())

      # Cummulative length of tokens till this sentence
      len_sum = len_sum + x1

      k = k + 1

      # If no. of tokens > threshold
      if len_sum > tokens:

        ### Logic for finding how many sentences need to be repeat in current segment ###

        # Will be used for first segment only
        if i-(k+1) < 0:
            j = 0

        # Will be used for next  all segments
        else:
          j = i-(k+1)
          if len(" ".join(raw_list[j: i+1]).split()) > tokens:
            j = i-k

        # Append list of sentences to each segment
        segments.append(" ".join(raw_list[j: i]))

        # Set variables = 0
        len_sum = 0
        k = 0

      # If it is last iteration
      if i == len(raw_list)-1:
        if i-(k+1) < 0:
          j = 0

        else:
          j = i-(k+1)
          if len(" ".join(raw_list[j: i+1]).split()) > tokens:
            j = i-k

          # Append list of sentences to each segment
          segments.append(" ".join(raw_list[j: i+1]))

    return segments


def read_and_split_pdf(file_path, start_page=1, chunk_size=200, word_limit=14000):
    # Read PDF and split content into chunks starting from a specific page
    try:
        # Validate input types
        if not isinstance(file_path, str):
            print("File path must be a string.")
            raise TypeError("File path must be a string.")
        if not isinstance(start_page, int) or start_page < 1:
            print("Start page must be a positive integer.")
            raise ValueError("Start page must be a positive integer.")
        if not isinstance(chunk_size, int) or chunk_size < 1:
            print("Chunk size must be a positive integer.")
            raise ValueError("Chunk size must be a positive integer.")
        if not isinstance(word_limit, int) or word_limit < 1:
            print("Word limit must be a positive integer.")
            raise ValueError("Word limit must be a positive integer.")

        # Read PDF and split content into chunks starting from a specific page
        reader = PdfReader(file_path)
        content_chunks = []
        total_words = 0

        for page_num, page in enumerate(reader.pages[start_page - 1:], start=start_page):
            page_content = page.extract_text() or ''
            words = page_content.split()

            # Check if adding this page's content will exceed the word limit
            if total_words + len(words) > word_limit:
                # Truncate the content of this page if necessary
                remaining_words = word_limit - total_words
                truncated_content = " ".join(words[:remaining_words])
                content_chunks.append((page_num, file_path, truncated_content.strip()))
                print(f"Reached word limit. Truncated at Page {page_num} from {file_path}.")
                break
            else:
                # Add entire page content
                content_chunks.extend([(page_num, file_path, chunk.strip()) for chunk in chunks_string(page_content, chunk_size) if len(chunk.split()) > 2])
                total_words += len(words)
                print(f"Reading Page {page_num} from {file_path}...")  # Debugging page number

        return content_chunks
    
    except FileNotFoundError as e:
        print("FileNotFoundError")
        raise HTTPException(status_code=404, detail=f"PDF file not found: {file_path} : {str(e)}")
    
    except TypeError as te:
        print(f"Type error: {str(te)}")
        raise HTTPException(status_code=400, detail=str(te))

    except ValueError as ve:
        print(f"Value error: {str(ve)}")
        raise HTTPException(status_code=400, detail=str(ve))

    except Exception as e:
        print(f"Unexpected error occurred: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to read and split PDF due to an internal error: {str(e)}")


def truncate_with_buffer(content, word_limit, buffer=200):
    try:
        # Validate input types
        if not isinstance(content, str):
            print("Content must be a string.")
            raise TypeError("Content must be a string.")
        if not isinstance(word_limit, int) or not isinstance(buffer, int):
            print("Word limit and buffer must be integers.")
            raise TypeError("Word limit and buffer must be integers.")

    
        # Truncate content to a specified word limit, with a buffer to avoid cutting off sentences
        words = content.split()
        if len(words) <= word_limit:
            return content
        else:
            # Take initial word limit plus buffer
            truncated_content = " ".join(words[:word_limit + buffer])
            # Find the end of the last complete sentence
            end_position = max(truncated_content.rfind('.'), truncated_content.rfind('!'), truncated_content.rfind('?'))
            if end_position != -1:
                truncated_content = truncated_content[:end_position + 1]
            else:
                truncated_content = " ".join(words[:word_limit])
            return truncated_content
        
    except TypeError as te:
        print(f"Type error: {str(te)}")
        raise HTTPException(status_code=400, detail=str(te))

    except Exception as e:
        print(f"Unexpected error occurred: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to truncate content due to an internal error: {str(e)}.")
    

def process_pdf(pdf_path, start_page, word_limit):
    try:
        # Check if the PDF path is valid
        if not os.path.isfile(pdf_path):
            print("File not exist")
            raise FileNotFoundError(f"The specified PDF file does not exist: {pdf_path}")
        
        print("Processssinnngggggg  PPPDDDFFFFFF")
        print("SStaart panna", start_page)
        # Process content of a large PDF starting from a specific page
        chunks = read_and_split_pdf(pdf_path, start_page=start_page, word_limit=word_limit)

        if not chunks:
            print("ValueError")
            raise ValueError("No content found in the specified PDF starting from page {start_page}.")

        return " ".join(chunk_tuple[2] for chunk_tuple in chunks).strip()

    except FileNotFoundError as fnf_error:
        print(f"File not found error: {str(fnf_error)}")
        raise HTTPException(status_code=404, detail=str(fnf_error))

    except ValueError as ve:
        print(f"Value error: {str(ve)}")
        raise HTTPException(status_code=400, detail=str(ve))

    except Exception as e:
        print(f"Unexpected error occurred: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to process the PDF due to an internal error: {str(e)}")


def combine_and_truncate_content(content_list, word_limit=14000, buffer=200):
    
    try:
        # Check if content_list is empty
        if not content_list:
            print("ValueError")
            raise ValueError("The content list is empty. Cannot combine content.")
        
        # Combine content from all PDFs and apply truncation with a buffer
        combined_content = " ".join(content_list)
        print("Combined Content Length (before truncation):", len(combined_content.split()))
        final_content = truncate_with_buffer(combined_content, word_limit, buffer)
        print("Final Content Length (after truncation):", len(final_content.split()))
        return final_content
    
    except ValueError as ve:
        print(f"Value error: {str(ve)}")
        raise HTTPException(status_code=400, detail=str(ve))

    except Exception as e:
        print(f"Unexpected error occurred: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to combine and truncate content due to an internal error: {str(e)}")


def download_pdf(url: str, folder_path: str, filename: str) -> str:
    print(f"Downloading PDF from {url}...")

    try:
        response = requests.get(url)
        response.raise_for_status()  # Raise an error for bad responses (4xx and 5xx)

        if response.status_code == 200:
            pdf_file_path = os.path.join(folder_path, filename)
            with open(pdf_file_path, "wb") as f:
                f.write(response.content)
            return pdf_file_path
        else:
            raise HTTPException(status_code=400, detail=f"Failed to download the PDF from the URL: {url}")
    
    except requests.exceptions.HTTPError as http_err:
        print(f"HTTP error occurred: {str(http_err)}")
        raise HTTPException(status_code=response.status_code, detail=f"HTTP error while downloading the PDF: {http_err}")

    except requests.exceptions.RequestException as req_err:
        print(f"Request error occurred: {str(req_err)}")
        raise HTTPException(status_code=400, detail=f"Error occurred while downloading the PDF: {req_err}")

    except IOError as io_err:
        print(f"IO error occurred while saving the PDF: {str(io_err)}")
        raise HTTPException(status_code=500, detail=f"Failed to save the downloaded PDF file: {str(io_err)}")

    except Exception as e:
        print(f"Unexpected error occurred: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to download the PDF due to an internal error: {str(e)}")


##############################    ********* OCR *********   ##############################


async def analyze_document(url: str, total_pages: int):
    try:
        print("Starting")
        word_count = 0
        word_limit = 5000  # Word limit per request
        document_intelligence_client = DocumentIntelligenceClient(endpoint=os.getenv('OCR_ENDPOINT'), credential=AzureKeyCredential(os.getenv('OCR_KEY')))
        full_content = ""  # Store the full content extracted from all pages
    
        # Check to limit OCR for 300 pages
        if total_pages > 300:
            total_pages = 300

        # if total_pages > 5:
        #     total_pages = 5
        
        print("Iterating over pages")
        for page_number in range(total_pages):
            print(f"Analyzing page: {page_number + 1}")

            # Sending the PDF page for analysis
            poller = document_intelligence_client.begin_analyze_document(
                "prebuilt-read",
                AnalyzeDocumentRequest(url_source=url), pages=page_number + 1  # pages is 1-indexed
            )

            print("Getting results")
            # Getting results for the current page
            result = poller.result()
            content = result.content  # This should contain the extracted text
            
            print("Appending count")
            # **Append the content to the full content string**
            full_content += content + " "  # Add space to separate different page contents

            # Count the number of words
            word_count += len(content.split())

            print(f"Word count for page {page_number + 1}: {len(content.split())}")

            # Break the loop if word count exceeds the limit
            if word_count > word_limit:
                print("Word count exceeded 5000. Stopping analysis.")
                break
        
        print("Trimming count till last full stop....")
        # **Check if total word count exceeds limit, and trim if necessary**
        if word_count > word_limit:
            words = full_content.split()
            trimmed_content = " ".join(words[:word_limit])  # Get the first 5000 words
            # **Trim to the last full stop**
            last_full_stop = trimmed_content.rfind('.')
            if last_full_stop != -1:
                trimmed_content = trimmed_content[:last_full_stop + 1]  # Include the full stop
            full_content = trimmed_content

        # **Return the trimmed content along with total words**
        return {"total_words": len(full_content.split()), "content": full_content}
    except Exception as e:
        print(f"An error occurred: {e}")
        return {"error": str(e)}


##############################    ********* CREATE - EMBEDDINGS *********   ##############################


def get_pdf_page_count(pdf_path: str) -> int:
    """Returns the number of pages in the given PDF file."""
    try:
        with open(pdf_path, 'rb') as pdf_file:
            reader = PyPDF2.PdfReader(pdf_file)
            return len(reader.pages)  # Return the number of pages
    except Exception as e:
        print(f"Error while reading the PDF: {e}")
        return 0
    

# print (generate_embeddings(text_chunks[1]))
def generate_embeddings(texts, model=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small-edu")):
    print("Generating embeddings...")
    try:
        response = client.embeddings.create(input=[texts], model=model)
        if not response.data or len(response.data) == 0:
            print("No embedding")
            raise HTTPException(status_code=500, detail="No embedding data returned from the model.")
        
        return response.data[0].embedding

    except ValueError as ve:
        print(f"Value error during embedding generation: {str(ve)}")
        raise HTTPException(status_code=400, detail=f"Invalid input value provided for embedding generation: {str(ve)}")

    except Exception as e:
        print(f"Error generating embeddings: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to generate embeddings due to an internal error: {str(e)}")


# Function to read PDF file content and split into chunks
def read_and_split_pdf_for_embedding(file_path, file_name, chunk_size=200):
    print("read_and_split_pdf_for_embedding")
    
    # Check if the PDF file exists
    try:
        reader = PdfReader(file_path)
    except FileNotFoundError:
        print("FileNotFoundError")
        raise HTTPException(status_code=404, detail=f"PDF file not found: {file_path}")
    except Exception as e:
        print(f"Error opening PDF file: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to open PDF file: {str(e)}")
    
    content_chunks = []
    
    try:
        for page_num, page in enumerate(reader.pages, start=1):
            page_content = page.extract_text() or ''
            # Split content into chunks based on word count
            chunks = chunks_string(page_content, chunk_size)
            content_chunks.extend([(page_num,file_name, chunk.strip()) for chunk in chunks if len(chunk.split()) > 2])

    except Exception as e:
        print(f"Error processing PDF pages: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to process pages in the PDF: {str(e)}")

    if not content_chunks:
        print("No valid content")
        raise HTTPException(status_code=404, detail="No valid content found in the PDF.")
    
    return content_chunks


####################################    ********* CHATBOT *********   ####################################


def extract_array_of_embedding_from_file(file_name):
    print("extract_array_of_embedding_from_file")

    try:
        # Attempt to read the CSV file
        try:
            df = pd.read_csv(file_name)
        except FileNotFoundError:
            print("FileNotFoundError")
            raise HTTPException(status_code=404, detail=f"File not found: {file_name}")
        except pd.errors.EmptyDataError:
            print("No data found in the CSV file.")
            raise HTTPException(status_code=400, detail="No data found in the CSV file.")
        except pd.errors.ParserError:
            print("Error parsing the CSV file.")
            raise HTTPException(status_code=400, detail="Error parsing the CSV file.")
        except Exception as e:
            print(f"Unexpected error reading CSV: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Failed to read the CSV file: {str(e)}")

    # # If dataframe is empty, raise an error
    # if df.empty:
    #     raise ValueError(f"The file {file_name} does not contain any embeddings.")

        # Ensure the embedding column exists
        if 'embedding' not in df.columns:
            print("Embedding column not found in the CSV file.")
            raise HTTPException(status_code=400, detail="Embedding column not found in the CSV file.")


        embedding_list_final = []
        # Attempt to convert embeddings to a list
        try:
            embedding_list = df.embedding.apply(ast.literal_eval)
            for temp_element in embedding_list:
                embedding_list_final.append(temp_element)
        except ValueError as e:
            print(f"Error converting embeddings: {str(e)}")
            raise HTTPException(status_code=400, detail=f"Failed to convert embedding strings to lists: {str(e)}")
        except Exception as e:
            print(f"Unexpected error processing embeddings: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Failed to process embeddings: {str(e)}")

        embedding_array = np.array(embedding_list_final)

        return embedding_array, df
    
    except Exception as e:
        print(f"Internal Server Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")


def query_array(query, model=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small-edu")):
    # Ensure the query is a string
    print("Query_array, Query:", query)
    if not isinstance(query, str) or not query.strip():
        print("ValueError")
        raise ValueError("Query must be a non-empty string.")

    print("query_array")
    try: 
        # Generate embeddings
        try:
            data = client.embeddings.create(input=[query], model=model).data[0].embedding
        except AttributeError as e:
            print("ValueError")
            raise ValueError(f"Invalid response structure from the embedding client: {str(e)}")
        except Exception as e:
            print(f"Error during embedding generation: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Failed to generate embeddings: {str(e)}")
        
        # Convert to numpy array and reshape
        try:
            query_array = np.array(data)
            query_array = query_array.reshape(1, -1)
        except ValueError as e:
            print(f"Error reshaping the query array: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Failed to reshape the query array: {str(e)}")
        except Exception as e:
            print(f"Unexpected error while creating query array: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")
        return query_array
    
    except ValueError as e:
        print(f"ValueError: {str(e)}")
        raise HTTPException(status_code=422, detail=f"Unprocessable Entity: {str(e)}")

    except Exception as e:
        print(f"Internal Server Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")


def get_text_cosine_similarity(query_array, db_array, top_k, dataframe):
    print("get_text_cosine_similarity")

    try:
        # Ensure valid inputs
        if not isinstance(query_array, np.ndarray) or not isinstance(db_array, np.ndarray):
            print("ValueError")
            raise ValueError("Invalid input arrays. Query and database arrays must be of type numpy.ndarray.")
        
        if len(query_array) == 0 or len(db_array) == 0:
            print("Query array or database array cannot be empty")
            raise ValueError("Query array or database array cannot be empty.")
        
        if not isinstance(top_k, int) or top_k <= 0:
            print("ValueError")
            raise ValueError("top_k must be a positive integer.")
        
        if top_k > len(db_array):
            print("ValueError")
            top_k = len(db_array)
            # raise ValueError("top_k cannot be greater than the number of available embeddings.")

    # # Check for NaNs or invalid values
    # if np.isnan(db_array).any() or np.isnan(query_array).any():
    #     raise ValueError("One or more embeddings contain NaN values.")

    # # Log shapes of arrays for debugging
    # print(f"Query array shape: {query_array.shape}")
    # print(f"DB array shape: {db_array.shape}")
    
        # Compute cosine similarity
        try:
            cosine_sim = cosine_similarity(query_array, db_array)
            cosine_sim = cosine_sim.flatten()
        except Exception as e:
            print(f"Error calculating cosine similarity: {str(e)}")
            raise Exception(f"Failed to compute cosine similarity: {str(e)}")
    
        # Get indices of top K most similar entries
        try:
            top_indices = np.argsort(cosine_sim)[-top_k:][::-1]
        except Exception as e:
            print(f"Error getting top K indices: {str(e)}")
            raise Exception(f"Failed to retrieve top K indices: {str(e)}")
    
        # Retrieve top entries from the dataframe
        try:
            top_df = dataframe.iloc[top_indices]
            text_list = top_df["text"].to_list()
        except KeyError as e:
            print("Error: 'text' column not found in the dataframe.")
            raise KeyError(f"The 'text' column is missing in the provided dataframe: {str(e)}")
        except Exception as e:
            print(f"Error retrieving top entries from dataframe: {str(e)}")
            raise Exception(f"Failed to retrieve top entries from the dataframe: {str(e)}")
        
        if not text_list:
            raise ValueError("No text entries found for the top K most similar embeddings.")

        return text_list

    except ValueError as e:
        print(f"ValueError: {str(e)}")
        raise HTTPException(status_code=422, detail=f"Unprocessable Entity: {str(e)}")
    
    except KeyError as e:
        print(f"KeyError: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Dataframe Error: {str(e)}")
    
    except Exception as e:
        print(f"Internal Server Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")


def extract_content_based_on_query(query, top_k, folder_name):
    print("extract_content_based_on_query, Query:", query)

    # Construct the folder path
    folder_path = "/mnt/Embeddings"

    # File path
    file_path = os.path.join(folder_path, f"{folder_name}_embedding.csv")
    
    try:
        # Check if the file exists
        if not os.path.exists(file_path):
            print(f"Error: No file found at {file_path}")
            raise FileNotFoundError(f"No file found at {file_path}.")

        # Extract array of embedding from the file
        try:
            db_array, dataframe = extract_array_of_embedding_from_file(file_path)
        except ValueError as e:
            print(f"Error extracting array from file: {str(e)}")
            raise ValueError(f"Error extracting array from file: {str(e)}")
        except Exception as e:
            print(f"Unexpected error during array extraction: {str(e)}")
            raise Exception(f"Unexpected error during array extraction: {str(e)}")

        # Query the array and get results
        try:
            array_query = query_array(query)
            resulted_text = get_text_cosine_similarity(array_query, db_array, top_k, dataframe)
            if not resulted_text:
                print("ValueError")
                raise ValueError("No content found for the provided query.")
        except ValueError as e:
            print(f"Error during query processing: {str(e)}")
            raise ValueError(f"Query processing error: {str(e)}")
        except Exception as e:
            print(f"Unexpected error during query processing: {str(e)}")
            raise Exception(f"Unexpected error during query processing: {str(e)}")
        
        return resulted_text
    
    except FileNotFoundError as e:
        print(f"FileNotFoundError: {str(e)}")
        raise HTTPException(status_code=404, detail=f"File not found: {str(e)}")
    
    except ValueError as e:
        print(f"ValueError: {str(e)}")
        raise HTTPException(status_code=422, detail=f"Unprocessable Entity: {str(e)}")
    
    except Exception as e:
        print(f"Internal Server Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")


####################################    ********* NOTES FROM AUDIO *********   ####################################


 
# 🔹 Azure Credentials (Use Environment Variables for Security)
AZURE_SPEECH_KEY = os.getenv('AZURE_SPEECH_KEY')
AZURE_SPEECH_REGION = os.getenv('AZURE_SPEECH_REGION')

def transcribe_audio(audio_file):

    # Directory to save transcripts
    TRANSCRIPT_DIR = "transcripts"
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)

    """ Transcribes an entire audio file using Azure Speech SDK """
    print("audio transc. starting")
    speech_config = speechsdk.SpeechConfig(subscription=AZURE_SPEECH_KEY, region=AZURE_SPEECH_REGION)
    audio_config = speechsdk.audio.AudioConfig(filename=audio_file)
   
    recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)
   
    full_transcript = []    
    done = False  # Flag to track when transcription is complete
 
    def handle_recognition_event(evt):
        """ Store recognized speech """
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            # offset = evt.result.offset / 10000000  # Convert to seconds
            # text = evt.result.text
            # timestamps.append((offset, text))
            full_transcript.append(evt.result.text)
 
    def stop_callback(evt):
        """ Stop recognition when session is completed """
        nonlocal done
        done = True  # Mark transcription as complete
        recognizer.stop_continuous_recognition()
 
    # Connect events
    recognizer.recognized.connect(handle_recognition_event)
    recognizer.session_stopped.connect(stop_callback)
    recognizer.canceled.connect(stop_callback)
 
    # Start Continuous Recognition
    recognizer.start_continuous_recognition()
    print("🎙️ Transcription started...")
 
    # Wait until transcription is complete
    while not done:
        time.sleep(1)
 
    print("✅ Transcription complete!")
        # Combine the full transcript
    transcript_text = " ".join(full_transcript)
   
    return transcript_text
 
 
def convert_audio_to_wav(input_file):
    """
    Converts an audio file to WAV format (16kHz, mono).
   
    :param input_file: Path of the input audio file.
    :param output_dir: Directory where the converted file will be saved.
    :return: Path of the converted WAV file.
    """
    output_dir="download_files"
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    check_file = os.path.abspath(input_file)
    print("Checking if file exists:", check_file)
    
    print("Input file:", input_file)


    # ✅ Debugging: Check if file exists
    if not os.path.exists(input_file):
        print(f"❌ File does NOT exist at: {input_file}")
        raise HTTPException(status_code=400, detail=f"File not found: {input_file}")
    else:
        print(f"✅ File exists at: {input_file}")
    

    # Get file name without extension
    file_name = os.path.splitext(os.path.basename(input_file))[0]
    output_file = os.path.join(output_dir, f"{file_name}.wav")
 
    print("File name:", file_name)
    print("Output file:", output_file)

    try:
        # Load the audio file
        print("File mil rhi h ?", input_file)
        audio = AudioSegment.from_file(input_file)
       
        # Convert to 16kHz mono WAV
        audio = audio.set_frame_rate(16000).set_channels(1)
       
        # Export to WAV
        audio.export(output_file, format="wav")
        print(f"✅ Converted: {input_file} → {output_file}")
        return output_file
 
    except Exception as e:
        print(f"❌ Error converting {input_file}: {e}")
        return None
    

def download_audio_from_blob(audio_url: str) -> str:
    """
    Downloads an audio file from Azure Blob Storage into the 'audio' folder.
    :param audio_url: The URL of the audio file in Azure Blob Storage.
    :return: Path to the downloaded file.
    """
    try:
        print("Starting audio download ...")
        response = requests.get(audio_url)
        if response.status_code != 200:
            print(f"❌ Failed to download audio: {response.status_code}")
            return None

        print("Download complete ...")
        # Ensure 'audio' directory exists
        audio_dir = "audio"
        os.makedirs(audio_dir, exist_ok=True)

        # Determine file extension from URL or default to .mp3
        file_extension = os.path.splitext(audio_url.split("?")[0])[-1] or ".mp3"
        file_name = f"downloaded_audio{file_extension}"
        file_path = os.path.join(audio_dir, file_name)

        # Save the file
        with open(file_path, "wb") as file:
            file.write(response.content)

        print(f"✅ Audio downloaded: {file_path}")
        return file_path

    except Exception as e:
        print(f"❌ Error downloading audio: {e}")
        return None









