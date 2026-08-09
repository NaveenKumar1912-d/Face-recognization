"""
Initialization script to populate sample customer biometric templates and images.
Run automatically to prepare sample dataset for demo mode and visual testing.
"""

import os
import cv2
import json
import numpy as np
from pathlib import Path
import config
import database
from face_engine import BiometricFaceEngine, generate_synthetic_demo_face

def prepare_sample_dataset():
    """Initialize database and seed biometric templates for sample customers C001, C002, C003."""
    database.init_db()

    sample_customers = [
        {"id": "C001", "name": "Arun Kumar", "phone": "9876543210", "membership": "Gold", "points": 850},
        {"id": "C002", "name": "Priya Sharma", "phone": "9876543211", "membership": "Platinum", "points": 1200},
        {"id": "C003", "name": "Rahul Verma", "phone": "9876543212", "membership": "Silver", "points": 350}
    ]

    for cust in sample_customers:
        cid = cust["id"]
        cname = cust["name"]
        
        # Create dataset folder
        folder = config.DATASET_DIR / f"customer_{cid}"
        folder.mkdir(parents=True, exist_ok=True)
        img_path = folder / "face.jpg"

        # Generate face image
        face_img = generate_synthetic_demo_face(cid, cname)
        cv2.imwrite(str(img_path), face_img)

        # Generate biometric template
        success, msg, face_crop, bbox, template, num_faces = BiometricFaceEngine.generate_template_from_image(face_img)

        if success and template:
            if not database.customer_exists(cid):
                database.add_customer(
                    customer_id=cid,
                    name=cname,
                    phone=cust["phone"],
                    membership=cust["membership"],
                    face_template_data=template,
                    loyalty_points=cust["points"]
                )
            else:
                database.update_customer_template(cid, template)

    print("Sample biometric dataset initialized successfully.")

if __name__ == "__main__":
    prepare_sample_dataset()
