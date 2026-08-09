"""
Utility functions for Face Recognition-Based Smart Shopping System.
Handles receipt generation, image conversions, custom Streamlit CSS, and data helpers.
"""

import io
import datetime
from PIL import Image
import numpy as np
import cv2
import config

def PIL_to_cv2(pil_image):
    """Convert PIL Image to OpenCV BGR numpy array."""
    if pil_image is None:
        return None
    open_cv_image = np.array(pil_image.convert('RGB'))
    # Convert RGB to BGR
    return open_cv_image[:, :, ::-1].copy()

def cv2_to_PIL(cv2_image):
    """Convert OpenCV BGR image to PIL Image."""
    if cv2_image is None:
        return None
    rgb_image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_image)

def generate_receipt_text(transaction_id, customer, cart_items, subtotal, discount_pct, discount_amount, final_amount, points_earned, new_total_points):
    """
    Generate professional formatted ASCII text receipt.
    As specified in Section 8 of assignment prompt.
    """
    date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prev_points = new_total_points - points_earned
    
    receipt = []
    receipt.append("=" * 48)
    receipt.append("          SMART SHOPPING SYSTEM RECEIPT          ")
    receipt.append("=" * 48)
    receipt.append(f" Transaction ID : {transaction_id}")
    receipt.append(f" Date & Time    : {date_str}")
    receipt.append(f" Customer Name  : {customer['name']}")
    receipt.append(f" Customer ID    : {customer['customer_id']}")
    receipt.append(f" Membership     : {customer['membership'].upper()}")
    receipt.append("-" * 48)
    receipt.append(f" {'ITEM':<20} {'QTY':<5} {'PRICE':<8} {'SUBTOTAL':<10}")
    receipt.append("-" * 48)
    
    for item in cart_items:
        name = item['name'][:18]
        qty = item['quantity']
        price = f"₹{item['price']:.0f}"
        item_sub = f"₹{(item['price'] * qty):.0f}"
        receipt.append(f" {name:<20} x{qty:<4} {price:<8} {item_sub:<10}")
        
    receipt.append("-" * 48)
    receipt.append(f" {'Subtotal:':<30} ₹{subtotal:10.2f}")
    receipt.append(f" {'Membership Discount (' + str(int(discount_pct)) + '%):':<30} -₹{discount_amount:9.2f}")
    receipt.append("=" * 48)
    receipt.append(f" {'FINAL AMOUNT PAID:':<30} ₹{final_amount:10.2f}")
    receipt.append("=" * 48)
    receipt.append(f" {'Previous Loyalty Points:':<30} {prev_points:10d}")
    receipt.append(f" {'Points Earned This Purchase:':<30} +{points_earned:9d}")
    receipt.append(f" {'TOTAL LOYALTY POINTS:':<30} {new_total_points:10d}")
    receipt.append("=" * 48)
    receipt.append("     Thank you for shopping with us!     ")
    receipt.append("     Smart Supermarket System            ")
    receipt.append("=" * 48)
    
    return "\n".join(receipt)

def load_custom_css():
    """Inject custom CSS for modern Streamlit styling."""
    return """
    <style>
        /* Main Theme styling */
        .main {
            padding-top: 1rem;
        }
        
        /* Metric card styling */
        .metric-card {
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 18px;
            color: #f8fafc;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
            margin-bottom: 12px;
        }
        
        .metric-title {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94a3b8;
            margin-bottom: 6px;
        }
        
        .metric-value {
            font-size: 1.8rem;
            font-weight: 700;
            color: #38bdf8;
        }
        
        /* Custom recognition success banner */
        .recognition-success {
            background-color: #064e3b;
            border-left: 6px solid #10b981;
            color: #ecfdf5;
            padding: 16px;
            border-radius: 8px;
            margin-bottom: 16px;
        }
        
        /* Custom recognition failed banner */
        .recognition-fail {
            background-color: #7f1d1d;
            border-left: 6px solid #ef4444;
            color: #fef2f2;
            padding: 16px;
            border-radius: 8px;
            margin-bottom: 16px;
        }

        /* Membership Badge */
        .badge-silver {
            background-color: #475569;
            color: #ffffff;
            padding: 4px 10px;
            border-radius: 9999px;
            font-weight: 600;
            font-size: 0.85rem;
        }

        .badge-gold {
            background-color: #d97706;
            color: #ffffff;
            padding: 4px 10px;
            border-radius: 9999px;
            font-weight: 600;
            font-size: 0.85rem;
        }

        .badge-platinum {
            background-color: #7c3aed;
            color: #ffffff;
            padding: 4px 10px;
            border-radius: 9999px;
            font-weight: 600;
            font-size: 0.85rem;
        }

        /* ASCII Receipt Box */
        .receipt-box {
            font-family: 'Courier New', Courier, monospace;
            background-color: #0f172a;
            color: #38bdf8;
            padding: 20px;
            border-radius: 8px;
            border: 1px dashed #38bdf8;
            white-space: pre-wrap;
            line-height: 1.3;
        }
    </style>
    """
