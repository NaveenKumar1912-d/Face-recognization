"""
Configuration settings for Face Recognition-Based Smart Shopping System
"""

import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "database"
DB_PATH = DB_DIR / "shopping.db"
DATA_DIR = BASE_DIR / "data"
SAMPLE_PRODUCTS_PATH = DATA_DIR / "sample_products.csv"
DATASET_DIR = BASE_DIR / "dataset"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

# Ensure directories exist
for folder in [DB_DIR, DATA_DIR, DATASET_DIR, SCREENSHOTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Project Metadata
PROJECT_TITLE = "Face Recognition-Based Smart Shopping System"
SYSTEM_SUBTITLE = "Smart Supermarket Biometric Recognition"

# Biometric & Face Recognition Parameters
DEFAULT_MATCH_THRESHOLD = 65.0  # Recognition threshold percentage (0-100%)
FACE_IMAGE_SIZE = (128, 128)    # Standard size for pre-processed face crop
MIN_FACE_SIZE = (60, 60)        # Minimum face bounding box size

# Membership Tiers and Rewards Configuration
# Rules:
# Silver: 5% discount, 1 point per ₹10
# Gold: 10% discount, 2 points per ₹10
# Platinum: 15% discount, 3 points per ₹10
MEMBERSHIP_TIERS = {
    "Silver": {
        "discount_pct": 5.0,
        "points_per_unit": 1,
        "unit_amount": 10.0,
        "color": "#718096",
        "badge": "🥈 Silver Member",
        "desc": "5% Automatic Discount | 1 Point per ₹10"
    },
    "Gold": {
        "discount_pct": 10.0,
        "points_per_unit": 2,
        "unit_amount": 10.0,
        "color": "#D69E2E",
        "badge": "🥇 Gold Member",
        "desc": "10% Automatic Discount | 2 Points per ₹10"
    },
    "Platinum": {
        "discount_pct": 15.0,
        "points_per_unit": 3,
        "unit_amount": 10.0,
        "color": "#805AD5",
        "badge": "👑 Platinum Member",
        "desc": "15% Automatic Discount | 3 Points per ₹10"
    }
}

# Initial Product Catalog
INITIAL_PRODUCTS = [
    {"product_id": "P001", "name": "Rice (5kg)", "price": 500.0, "stock": 50},
    {"product_id": "P002", "name": "Milk (1L)", "price": 60.0, "stock": 100},
    {"product_id": "P003", "name": "Bread (400g)", "price": 45.0, "stock": 80},
    {"product_id": "P004", "name": "Biscuit Pack", "price": 30.0, "stock": 120},
    {"product_id": "P005", "name": "Sugar (1kg)", "price": 50.0, "stock": 60},
    {"product_id": "P006", "name": "Cooking Oil (1L)", "price": 150.0, "stock": 40},
    {"product_id": "P007", "name": "Coffee (200g)", "price": 120.0, "stock": 50},
    {"product_id": "P008", "name": "Soap Bar", "price": 40.0, "stock": 150},
]

# Sample Customer Profiles for System Initialization & Demo Mode
SAMPLE_CUSTOMERS = [
    {
        "customer_id": "C001",
        "name": "Arun Kumar",
        "phone": "9876543210",
        "membership": "Gold",
        "loyalty_points": 850
    },
    {
        "customer_id": "C002",
        "name": "Priya Sharma",
        "phone": "9876543211",
        "membership": "Platinum",
        "loyalty_points": 1200
    },
    {
        "customer_id": "C003",
        "name": "Rahul Verma",
        "phone": "9876543212",
        "membership": "Silver",
        "loyalty_points": 350
    }
]
