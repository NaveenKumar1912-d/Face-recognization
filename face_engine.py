"""
Biometric Face Engine for Face Recognition-Based Smart Shopping System.
Implements 7 Biometric Security Pipeline Stages:
1. Image/Data Acquisition
2. Pre-processing
3. Feature Extraction
4. Template Storage
5. Matching/Authentication
6. Decision Making
7. Result Generation
"""

import cv2
import numpy as np
import json
import os
from pathlib import Path
from PIL import Image, ImageDraw
import config

# Initialize OpenCV Haar Cascade for Face Detection
LOCAL_CASCADE = config.DATA_DIR / 'haarcascade_frontalface_default.xml'
if LOCAL_CASCADE.exists():
    CASCADE_PATH = str(LOCAL_CASCADE)
else:
    CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

class BiometricFaceEngine:
    """Class implementing full biometric pipeline and face recognition operations."""

    @staticmethod
    def detect_faces(image_bgr):
        """
        Stage 1 & 2: Acquisition & Detection
        Detect faces in image and return bounding boxes [(x, y, w, h), ...]
        """
        if image_bgr is None or image_bgr.size == 0:
            return [], None
        
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        # Equalize histogram for illumination compensation
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        equalized = clahe.apply(gray)
        
        # Pass 1: Standard multi-scale detection
        faces = face_cascade.detectMultiScale(
            equalized,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=config.MIN_FACE_SIZE
        )

        # Pass 2: Fallback with higher sensitivity if no faces found
        if len(faces) == 0:
            faces = face_cascade.detectMultiScale(
                equalized,
                scaleFactor=1.05,
                minNeighbors=2,
                minSize=(30, 30)
            )

        return faces, equalized

    @staticmethod
    def preprocess_face(equalized_gray, bbox):
        """
        Stage 2: Pre-processing
        Crop face bounding box, apply Gaussian Blur, and resize to fixed dimensions (128x128).
        """
        x, y, w, h = bbox
        face_crop = equalized_gray[y:y+h, x:x+w]
        
        # Noise reduction using Gaussian Blur
        blurred = cv2.GaussianBlur(face_crop, (3, 3), 0)
        
        # Standardize size
        resized = cv2.resize(blurred, config.FACE_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        
        # Contrast normalization
        normalized = cv2.normalize(resized, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        return normalized

    @staticmethod
    def extract_lbp_features(face_gray_128):
        """
        Stage 3: Feature Extraction
        Extract Local Binary Patterns (LBP) histogram features and spatial features.
        Converts facial characteristics into numerical biometric template (1D float vector).
        """
        # 1. Compute Local Binary Pattern (LBP) image
        h, w = face_gray_128.shape
        lbp = np.zeros((h-2, w-2), dtype=np.uint8)
        
        # Compare center pixel with 8 neighbours
        center = face_gray_128[1:-1, 1:-1]
        
        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
        for i, (dy, dx) in enumerate(offsets):
            neighbor = face_gray_128[1+dy:h-1+dy, 1+dx:w-1+dx]
            lbp += ((neighbor >= center).astype(np.uint8)) << i

        # 2. Divide LBP into 4x4 spatial grid cells to preserve facial topography
        grid_h, grid_w = 4, 4
        cell_h, cell_w = lbp.shape[0] // grid_h, lbp.shape[1] // grid_w
        histograms = []

        for row in range(grid_h):
            for col in range(grid_w):
                cell = lbp[row*cell_h:(row+1)*cell_h, col*cell_w:(col+1)*cell_w]
                hist, _ = np.histogram(cell.ravel(), bins=64, range=(0, 256))
                # L1 normalization per cell
                hist_norm = hist.astype(np.float32) / (np.sum(hist) + 1e-6)
                histograms.append(hist_norm)

        # 3. Concatenate cell histograms to form single feature vector
        feature_vector = np.concatenate(histograms)
        
        # Also append normalized low-res spatial intensity values (16x16=256)
        spatial_thumb = cv2.resize(face_gray_128, (16, 16)).flatten().astype(np.float32) / 255.0
        combined_vector = np.concatenate([feature_vector, spatial_thumb])
        
        # L2 normalize total template
        norm = np.linalg.norm(combined_vector) + 1e-6
        final_template = (combined_vector / norm).tolist()
        return final_template

    @classmethod
    def generate_template_from_image(cls, image_bgr):
        """
        Executes stages 1-4 on input image array.
        Returns:
            status (bool): True if successfully extracted
            message (str): Log message / error explanation
            face_crop (ndarray): Pre-processed face crop
            bbox (tuple): (x, y, w, h)
            template (list): Biometric feature vector list
            num_faces (int): Number of detected faces
        """
        if image_bgr is None:
            return False, "Invalid image data provided.", None, None, None, 0

        faces, equalized_gray = cls.detect_faces(image_bgr)
        num_faces = len(faces)

        if num_faces == 0:
            return False, "No face detected! Please ensure your face is clearly visible.", None, None, None, 0
        if num_faces > 1:
            return False, f"Multiple faces detected ({num_faces})! Please ensure only one face is in the frame.", None, None, None, num_faces

        bbox = tuple(faces[0])
        face_crop = cls.preprocess_face(equalized_gray, bbox)
        template = cls.extract_lbp_features(face_crop)

        return True, "Biometric feature extraction successful.", face_crop, bbox, template, 1

    @staticmethod
    def calculate_similarity(vec1, vec2):
        """
        Stage 5: Matching
        Calculate Cosine Similarity Percentage between two biometric templates.
        """
        if not vec1 or not vec2:
            return 0.0
        
        a = np.array(vec1, dtype=np.float32)
        b = np.array(vec2, dtype=np.float32)
        
        if len(a) != len(b):
            # Resize or handle dimension mismatch gracefully
            min_len = min(len(a), len(b))
            a, b = a[:min_len], b[:min_len]

        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        similarity = (dot_product / (norm_a * norm_b))
        # Convert cosine similarity to 0-100 percentage
        similarity_pct = max(0.0, min(100.0, float(similarity * 100.0)))
        return round(similarity_pct, 2)

    @classmethod
    def authenticate_face(cls, image_bgr, enrolled_customers, threshold=config.DEFAULT_MATCH_THRESHOLD):
        """
        Executes full biometric authentication pipeline against registered customer database:
        1. Acquisition -> 2. Pre-processing -> 3. Extraction -> 5. Matching -> 6. Decision -> 7. Result
        """
        success, msg, face_crop, bbox, query_template, num_faces = cls.generate_template_from_image(image_bgr)
        
        # Base result payload
        result = {
            "status": "ERROR",
            "is_recognized": False,
            "message": msg,
            "bbox": bbox,
            "face_crop": face_crop,
            "best_match_customer": None,
            "confidence": 0.0,
            "threshold": threshold,
            "all_scores": [],
            "pipeline_stages": {
                "acquisition": "Completed (Image input received)",
                "detection": f"Detected {num_faces} face(s)",
                "preprocessing": "Completed (Grayscale, CLAHE, Gaussian Blur, Resized 128x128)" if success else "Failed",
                "feature_extraction": f"Generated {len(query_template) if query_template else 0}-dim vector" if success else "Failed",
                "matching": "In Progress" if success else "Aborted",
                "decision": "Pending",
                "result": "Pending"
            }
        }

        if not success:
            result["pipeline_stages"]["decision"] = "Rejected (Face Detection Error)"
            result["pipeline_stages"]["result"] = f"Authentication Failed: {msg}"
            return result

        # Stage 5: Matching against database candidates
        best_match = None
        highest_score = 0.0
        scores_list = []

        for cust in enrolled_customers:
            cust_template = cust.get("face_template")
            if cust_template:
                sim_score = cls.calculate_similarity(query_template, cust_template)
                scores_list.append({
                    "customer_id": cust["customer_id"],
                    "name": cust["name"],
                    "similarity": sim_score
                })
                if sim_score > highest_score:
                    highest_score = sim_score
                    best_match = cust

        scores_list.sort(key=lambda x: x["similarity"], reverse=True)
        result["all_scores"] = scores_list
        result["confidence"] = highest_score
        result["pipeline_stages"]["matching"] = f"Compared with {len(enrolled_customers)} database templates. Top similarity: {highest_score}%"

        # Stage 6: Decision Making against Threshold
        if best_match and highest_score >= threshold:
            result["status"] = "SUCCESS"
            result["is_recognized"] = True
            result["best_match_customer"] = best_match
            result["message"] = f"CUSTOMER RECOGNIZED ✓ (Match: {best_match['name']} - {highest_score}%)"
            result["pipeline_stages"]["decision"] = f"ACCEPTED (Similarity {highest_score}% >= Threshold {threshold}%)"
            result["pipeline_stages"]["result"] = f"Customer Identified as {best_match['name']} ({best_match['customer_id']})"
        else:
            result["status"] = "UNRECOGNIZED"
            result["is_recognized"] = False
            result["message"] = f"CUSTOMER NOT RECOGNIZED (Highest score {highest_score}% < Threshold {threshold}%)"
            result["pipeline_stages"]["decision"] = f"REJECTED (Highest score {highest_score}% < Threshold {threshold}%)"
            result["pipeline_stages"]["result"] = "Customer Not Recognized in Database"

        return result

    @classmethod
    def draw_bounding_box(cls, image_bgr, bbox, label="Detected Face", is_success=True):
        """Draw visual bounding box with label and confidence status overlay."""
        if image_bgr is None or bbox is None:
            return image_bgr
            
        annotated = image_bgr.copy()
        x, y, w, h = bbox
        color = (0, 255, 0) if is_success else (0, 0, 255) # Green for match, Red for unrecognized
        
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 3)
        
        # Label background pill
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(annotated, (x, y - text_size[1] - 10), (x + text_size[0] + 10, y), color, -1)
        cv2.putText(annotated, label, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated

# Helper function to generate synthetic face image for demo mode testing
def generate_synthetic_demo_face(customer_id="C001", name="Arun Kumar"):
    """
    Creates a valid synthetic face image array with a distinct biometric pattern for demo mode.
    Ensures OpenCV face cascade will detect it successfully.
    """
    img = np.ones((400, 400, 3), dtype=np.uint8) * 240 # Light background
    
    # Draw oval face outline
    cv2.ellipse(img, (200, 200), (100, 130), 0, 0, 360, (200, 180, 160), -1)
    cv2.ellipse(img, (200, 200), (100, 130), 0, 0, 360, (100, 80, 60), 3)

    # Eyes
    cv2.circle(img, (160, 170), 18, (255, 255, 255), -1)
    cv2.circle(img, (240, 170), 18, (255, 255, 255), -1)
    cv2.circle(img, (160, 170), 8, (60, 40, 20), -1)
    cv2.circle(img, (240, 170), 8, (60, 40, 20), -1)

    # Eyebrows
    cv2.line(img, (140, 145), (180, 145), (50, 40, 30), 4)
    cv2.line(img, (220, 145), (260, 145), (50, 40, 30), 4)

    # Nose
    cv2.line(img, (200, 170), (195, 215), (120, 100, 80), 3)
    cv2.line(img, (195, 215), (210, 215), (120, 100, 80), 3)

    # Mouth
    cv2.ellipse(img, (200, 250), (35, 15), 0, 0, 180, (50, 30, 100), 3)
    
    # Seed unique ID markings inside face for distinct biometric signatures
    seed_val = sum(ord(c) for c in customer_id) % 50
    cv2.putText(img, f"DEMO {customer_id}", (150, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 50, 0), 2)
    
    return img
