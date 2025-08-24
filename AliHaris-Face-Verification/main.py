import os
import io
import torch
import cv2
import base64
import numpy as np
from PIL import Image
import requests # Added for downloading from signed URLs

# Web Framework
from fastapi import FastAPI, UploadFile, File, HTTPException, Body

# ML Models
from facenet_pytorch import InceptionResnetV1, MTCNN
from sklearn.metrics.pairwise import cosine_similarity

# Cloud Storage (still needed for context, but not directly used in the modified endpoint for download)
from dotenv import load_dotenv
import uvicorn

load_dotenv()
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")

app = FastAPI()

# Initialize MTCNN for face detection and alignment
mtcnn = MTCNN(
    image_size=160,
    margin=0,
    min_face_size=20,
    thresholds=[0.6, 0.7, 0.7],
    factor=0.709,
    post_process=True
)

# Initialize InceptionResnetV1 for face embedding extraction
resnet = InceptionResnetV1(pretrained='vggface2').eval()

# --- Utility Functions ---
def get_face_embedding(image_bytes: bytes):
    """
    Detects faces in the image, aligns them, and returns the embedding of the *first* face
    if exactly one face is detected.
    Returns (embedding, status_string) where status_string can be:
    "no_face", "multiple_faces", or "single_face".
    """
    try:
        # Open the image using PIL
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Detect faces using MTCNN. It returns bounding boxes and probabilities.
        boxes, probs = mtcnn.detect(image)
        
        # Check if any faces were detected
        if boxes is None or len(boxes) == 0:
            print("DEBUG: MTCNN detected NO faces.")
            return None, "no_face"
        
        # Check if multiple faces were detected
        if len(boxes) > 1:
            print(f"DEBUG: MTCNN detected {len(boxes)} faces. Expected only one.")
            return None, "multiple_faces"
        
        # If exactly one face is detected, proceed to get its embedding
        print(f"DEBUG: MTCNN detected {len(boxes)} face. Probability: {probs[0]}")
        
        # Align the single detected face
        face = mtcnn(image, save_path=None)
        
        if face is None:
            print("DEBUG: MTCNN returned None for aligned face (post-processing failed).")
            return None, "no_face" # Treat as no face if alignment fails
            
        # Generate embedding using InceptionResnetV1
        with torch.no_grad():
            embedding = resnet(face.unsqueeze(0)).squeeze(0).numpy()
            
        print("DEBUG: Face embedding successfully generated for a single face.")
        return embedding, "single_face"
    
    except Exception as e:
        print(f"ERROR: Exception during image processing in get_face_embedding: {e}")
        return None, "processing_error"

# A new utility function to just check for multiple faces, without embedding
def check_multiple_faces(image_bytes: bytes):
    """
    Detects faces in the image and returns a status indicating the number of faces.
    Returns status_string which can be: "no_face", "single_face", "multiple_faces", or "processing_error".
    """
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        boxes, _ = mtcnn.detect(image)

        if boxes is None or len(boxes) == 0:
            return "no_face"
        elif len(boxes) > 1:
            return "multiple_faces"
        else:
            return "single_face"
    except Exception as e:
        print(f"ERROR: Exception during image processing in check_multiple_faces: {e}")
        return "processing_error"


def get_similarity_score(embedding1: np.ndarray, embedding2: np.ndarray):
    """
    Calculates cosine similarity between two face embeddings.
    """
    score = float(cosine_similarity(
        embedding1.reshape(1, -1),
        embedding2.reshape(1, -1)
    )[0, 0])
    return score

# --- FastAPI Endpoints ---
@app.post("/verify-faces-local/")
async def verify_faces_local(image_file1: UploadFile = File(...), image_file2: UploadFile = File(...)):
    """
    Compares two images uploaded directly from local files.
    Ensures only one face is present in each image.
    """
    image1_data = await image_file1.read()
    image2_data = await image_file2.read()

    # Get embeddings and face detection status for both images
    embedding1, status1 = get_face_embedding(image1_data)
    embedding2, status2 = get_face_embedding(image2_data)

    # Handle various face detection statuses for the first image
    if status1 == "no_face":
        return {"match": False, "reason": "No face detected in the first image."}
    elif status1 == "multiple_faces":
        return {"match": False, "reason": "Multiple faces detected in the first image. Only one face is allowed."}
    elif status1 == "processing_error":
        return {"match": False, "reason": "Error processing the first image for face detection."}

    # Handle various face detection statuses for the second image
    if status2 == "no_face":
        return {"match": False, "reason": "No face detected in the second image."}
    elif status2 == "multiple_faces":
        return {"match": False, "reason": "Multiple faces detected in the second image. Only one face is allowed."}
    elif status2 == "processing_error":
        return {"match": False, "reason": "Error processing the second image for face detection."}

    # If both images contain exactly one face, proceed with similarity calculation
    similarity_score = get_similarity_score(embedding1, embedding2)
    
    STRICT_THRESHOLD = 0.60

    if similarity_score > STRICT_THRESHOLD:
        return {"match": True, "similarity": similarity_score, "reason": "Faces match with high confidence."}
    else:
        return {"match": False, "similarity": similarity_score, "reason": "Similarity score is below the strict threshold."}

@app.post("/verify-faces-base64/")
async def verify_faces_base64(
    image_base64_1: str = Body(..., embed=True),
    image_base64_2: str = Body(..., embed=True)
):
    """
    Compares two Base64-encoded images.
    Ensures only one face is present in each image.
    """
    try:
        decoded_image_data_1 = base64.b64decode(image_base64_1)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid Base64 string provided for the first image.")

    try:
        decoded_image_data_2 = base64.b64decode(image_base64_2)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid Base64 string provided for the second image.")

    # Get embeddings and face detection status for both images
    embedding1, status1 = get_face_embedding(decoded_image_data_1)
    embedding2, status2 = get_face_embedding(decoded_image_data_2)
    
    # Handle various face detection statuses for the first image
    if status1 == "no_face":
        return {"match": False, "reason": "No face detected in the first image."}
    elif status1 == "multiple_faces":
        return {"match": False, "reason": "Multiple faces detected in the first image. Only one face is allowed."}
    elif status1 == "processing_error":
        return {"match": False, "reason": "Error processing the first image for face detection."}

    # Handle various face detection statuses for the second image
    if status2 == "no_face":
        return {"match": False, "reason": "No face detected in the second image."}
    elif status2 == "multiple_faces":
        return {"match": False, "reason": "Multiple faces detected in the second image. Only one face is allowed."}
    elif status2 == "processing_error":
        return {"match": False, "reason": "Error processing the second image for face detection."}

    # If both images contain exactly one face, proceed with similarity calculation
    similarity_score = get_similarity_score(embedding1, embedding2)
    
    STRICT_THRESHOLD = 0.60

    if similarity_score > STRICT_THRESHOLD:
        return {"match": True, "similarity": similarity_score, "reason": "Faces match with high confidence."}
    else:
        return {"match": False, "similarity": similarity_score, "reason": "Similarity score is below the strict threshold."}

@app.post("/verify-faces-mixed/")
async def verify_faces_mixed(
    image_base64: str = Body(..., embed=True),
    signed_url: str = Body(..., embed=True)
):
    """
    Compares one Base64-encoded image with one image from a signed URL.
    Ensures only one face is present in each image.
    """
    try:
        # Download image from the signed URL
        response = requests.get(signed_url)
        response.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)
        url_image_data = response.content
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=500, detail=f"Failed to download image from signed URL: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred during URL download: {e}")

    try:
        # Decode Base64 string to image bytes
        base64_image_data = base64.b64decode(image_base64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid Base64 string provided.")

    # Get embeddings and face detection status for both images
    embedding1, status1 = get_face_embedding(base64_image_data)
    embedding2, status2 = get_face_embedding(url_image_data)
    
    # Handle various face detection statuses for the first image
    if status1 == "no_face":
        return {"match": False, "reason": "No face detected in the first image."}
    elif status1 == "multiple_faces":
        return {"match": False, "reason": "Multiple faces detected in the first image. Only one face is allowed."}
    elif status1 == "processing_error":
        return {"match": False, "reason": "Error processing the first image for face detection."}

    # Handle various face detection statuses for the second image
    if status2 == "no_face":
        return {"match": False, "reason": "No face detected in the second image."}
    elif status2 == "multiple_faces":
        return {"match": False, "reason": "Multiple faces detected in the second image. Only one face is allowed."}
    elif status2 == "processing_error":
        return {"match": False, "reason": "Error processing the second image for face detection."}

    # If both images contain exactly one face, proceed with similarity calculation
    similarity_score = get_similarity_score(embedding1, embedding2)
    
    STRICT_THRESHOLD = 0.60

    if similarity_score > STRICT_THRESHOLD:
        return {"match": True, "similarity": similarity_score, "reason": "Faces match with high confidence."}
    else:
        return {"match": False, "similarity": similarity_score, "reason": "Similarity score is below the strict threshold."}

@app.post("/double-face-check/")
async def double_face_check(
    image_base64: str = Body(..., embed=True)
):
    """
    Checks if a single Base64-encoded image contains multiple faces.
    Returns {"multiple_faces_detected": True} if multiple faces are found,
    otherwise {"multiple_faces_detected": False}.
    """
    try:
        decoded_image_data = base64.b64decode(image_base64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid Base64 string provided.")

    face_status = check_multiple_faces(decoded_image_data)

    if face_status == "multiple_faces":
        return {"multiple_faces_detected": True, "reason": "Multiple faces detected in the image."}
    elif face_status == "no_face":
        return {"multiple_faces_detected": False, "reason": "No face detected in the image."}
    elif face_status == "single_face":
        return {"multiple_faces_detected": False, "reason": "Only one face detected in the image."}
    else: # processing_error
        raise HTTPException(status_code=500, detail="Error processing the image for face detection.")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)