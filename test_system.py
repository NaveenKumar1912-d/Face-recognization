"""
Automated System Testing Suite for Face Recognition-Based Smart Shopping System.
Executes test cases TC01 through TC13.
"""

import cv2
import json
import os
import unittest
import numpy as np
import config
import database
import rewards
from face_engine import BiometricFaceEngine, generate_synthetic_demo_face
import utils

class TestSmartShoppingSystem(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Initialize database before running tests."""
        database.init_db()

    def test_TC01_customer_enrollment(self):
        """TC01: Test enrolling a new customer."""
        cid = "TC_C001"
        name = "Test User One"
        phone = "9000000001"
        membership = "Gold"
        
        # Remove if exists from prior test
        if database.customer_exists(cid):
            with database.get_connection() as conn:
                conn.execute("DELETE FROM customers WHERE customer_id = ?", (cid,))

        face_img = generate_synthetic_demo_face(cid, name)
        success, msg, face_crop, bbox, template, num_faces = BiometricFaceEngine.generate_template_from_image(face_img)
        self.assertTrue(success, "Face template extraction should succeed")
        
        db_success, db_msg = database.add_customer(cid, name, phone, membership, template, 500)
        self.assertTrue(db_success, "Customer addition should succeed in DB")
        
        cust = database.get_customer(cid)
        self.assertIsNotNone(cust)
        self.assertEqual(cust["name"], name)
        self.assertEqual(cust["membership"], membership)

    def test_TC02_duplicate_customer_id(self):
        """TC02: Test preventing duplicate customer ID."""
        cid = "C001" # Existing sample customer
        exists = database.customer_exists(cid)
        self.assertTrue(exists)
        
        db_success, db_msg = database.add_customer(cid, "Duplicate", "0000", "Silver", [])
        self.assertFalse(db_success, "Duplicate registration should fail")

    def test_TC03_face_detected(self):
        """TC03: Test single face detection."""
        img = generate_synthetic_demo_face("TC03", "Detector Test")
        faces, eq_gray = BiometricFaceEngine.detect_faces(img)
        self.assertEqual(len(faces), 1, "Should detect exactly 1 face")

    def test_TC04_no_face_detected(self):
        """TC04: Test image with no face."""
        blank_img = np.zeros((300, 300, 3), dtype=np.uint8)
        success, msg, face_crop, bbox, template, num_faces = BiometricFaceEngine.generate_template_from_image(blank_img)
        self.assertFalse(success, "Should fail when no face is present")
        self.assertEqual(num_faces, 0)

    def test_TC05_recognized_customer(self):
        """TC05: Test authenticating registered customer."""
        cust_c001 = database.get_customer("C001")
        self.assertIsNotNone(cust_c001)
        
        # Test input image
        img = generate_synthetic_demo_face("C001", cust_c001["name"])
        all_custs = database.get_all_customers()
        
        auth_result = BiometricFaceEngine.authenticate_face(img, all_custs, threshold=50.0)
        self.assertTrue(auth_result["is_recognized"])
        self.assertEqual(auth_result["best_match_customer"]["customer_id"], "C001")

    def test_TC06_unknown_customer(self):
        """TC06: Test authenticating unregistered face against strict threshold."""
        img = generate_synthetic_demo_face("UNKNOWN_999", "Stranger Person")
        all_custs = database.get_all_customers()
        
        auth_result = BiometricFaceEngine.authenticate_face(img, all_custs, threshold=99.0) # High threshold
        self.assertFalse(auth_result["is_recognized"])

    def test_TC07_silver_discount(self):
        """TC07: Test Silver discount calculation (5%)."""
        disc_pct, disc_amt, final_amt = rewards.calculate_discount(1000.0, "Silver")
        self.assertEqual(disc_pct, 5.0)
        self.assertEqual(disc_amt, 50.0)
        self.assertEqual(final_amt, 950.0)

    def test_TC08_gold_discount(self):
        """TC08: Test Gold discount calculation (10%)."""
        disc_pct, disc_amt, final_amt = rewards.calculate_discount(1000.0, "Gold")
        self.assertEqual(disc_pct, 10.0)
        self.assertEqual(disc_amt, 100.0)
        self.assertEqual(final_amt, 900.0)

    def test_TC09_platinum_discount(self):
        """TC09: Test Platinum discount calculation (15%)."""
        disc_pct, disc_amt, final_amt = rewards.calculate_discount(1000.0, "Platinum")
        self.assertEqual(disc_pct, 15.0)
        self.assertEqual(disc_amt, 150.0)
        self.assertEqual(final_amt, 850.0)

    def test_TC10_loyalty_point_calculation(self):
        """TC10: Test loyalty point accumulation."""
        # Gold: 2 points per ₹10 on ₹900 final paid
        pts_gold = rewards.calculate_loyalty_points(900.0, "Gold")
        self.assertEqual(pts_gold, 180)
        
        # Platinum: 3 points per ₹10 on ₹850 final paid
        pts_plat = rewards.calculate_loyalty_points(850.0, "Platinum")
        self.assertEqual(pts_plat, 255)

    def test_TC11_empty_cart_handling(self):
        """TC11: Empty cart discount & points return 0."""
        disc_pct, disc_amt, final_amt = rewards.calculate_discount(0.0, "Gold")
        self.assertEqual(final_amt, 0.0)
        pts = rewards.calculate_loyalty_points(0.0, "Gold")
        self.assertEqual(pts, 0)

    def test_TC12_successful_checkout(self):
        """TC12: Test complete checkout database insertion and points update."""
        import time
        txn_id = f"TEST_TXN_{int(time.time() * 1000)}"
        cid = "C001"
        cust_before = database.get_customer(cid)
        pts_before = cust_before["loyalty_points"]
        
        items = [{"product_id": "P001", "name": "Rice", "price": 500.0, "quantity": 1}]
        database.save_transaction(
            transaction_id=txn_id,
            customer_id=cid,
            subtotal=500.0,
            discount=50.0,
            final_amount=450.0,
            points_earned=90,
            items=items
        )
        
        cust_after = database.get_customer(cid)
        self.assertEqual(cust_after["loyalty_points"], pts_before + 90)

    def test_TC13_database_persistence(self):
        """TC13: Verify DB persistence and stats."""
        stats = database.get_admin_dashboard_stats()
        self.assertGreater(stats["total_customers"], 0)
        self.assertGreater(stats["total_transactions"], 0)

if __name__ == "__main__":
    unittest.main()
