"""
Database module for Face Recognition-Based Smart Shopping System.
Handles SQLite operations for customers, products, transactions, and admin metrics.
"""

import sqlite3
import datetime
import json
import os
import pandas as pd
from pathlib import Path
from config import DB_PATH, INITIAL_PRODUCTS, SAMPLE_CUSTOMERS, SAMPLE_PRODUCTS_PATH

def get_connection():
    """Establish and return SQLite database connection with foreign keys enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def init_db():
    """Initialize database tables and seed initial products/customers if empty."""
    with get_connection() as conn:
        cursor = conn.cursor()
        
        # 1. Customers Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS customers (
                customer_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                phone TEXT NOT NULL,
                membership TEXT NOT NULL,
                face_template TEXT,
                loyalty_points INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        # 2. Products Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS products (
                product_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                price REAL NOT NULL,
                stock INTEGER DEFAULT 100
            );
        """)
        
        # 3. Transactions Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                transaction_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                subtotal REAL NOT NULL,
                discount REAL NOT NULL,
                final_amount REAL NOT NULL,
                points_earned INTEGER NOT NULL,
                transaction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
            );
        """)
        
        # 4. Transaction Items Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS transaction_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT NOT NULL,
                product_id TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                price REAL NOT NULL,
                FOREIGN KEY (transaction_id) REFERENCES transactions(transaction_id) ON DELETE CASCADE,
                FOREIGN KEY (product_id) REFERENCES products(product_id)
            );
        """)
        
        conn.commit()

    # Seed products if empty
    seed_products()
    # Seed sample customers if empty
    seed_sample_customers()

def seed_products():
    """Seed initial product database and save sample CSV file."""
    products_df = pd.DataFrame(INITIAL_PRODUCTS)
    products_df.to_csv(SAMPLE_PRODUCTS_PATH, index=False)

    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM products;")
        count = cursor.fetchone()[0]
        if count == 0:
            for item in INITIAL_PRODUCTS:
                cursor.execute("""
                    INSERT INTO products (product_id, name, price, stock)
                    VALUES (?, ?, ?, ?);
                """, (item["product_id"], item["name"], item["price"], item["stock"]))
            conn.commit()

def seed_sample_customers():
    """Seed demo customers if database has no customers."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM customers;")
        count = cursor.fetchone()[0]
        if count == 0:
            for cust in SAMPLE_CUSTOMERS:
                cursor.execute("""
                    INSERT INTO customers (customer_id, name, phone, membership, face_template, loyalty_points)
                    VALUES (?, ?, ?, ?, ?, ?);
                """, (
                    cust["customer_id"],
                    cust["name"],
                    cust["phone"],
                    cust["membership"],
                    json.dumps([]), # Placeholder template for demo mode seed
                    cust["loyalty_points"]
                ))
            conn.commit()

# --- Customer Operations ---

def customer_exists(customer_id):
    """Check if customer ID already exists in DB."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM customers WHERE customer_id = ?;", (customer_id,))
        return cursor.fetchone() is not None

def add_customer(customer_id, name, phone, membership, face_template_data, loyalty_points=0):
    """Add a new customer with face template."""
    if customer_exists(customer_id):
        return False, f"Customer ID '{customer_id}' already exists!"
    
    template_str = json.dumps(face_template_data) if isinstance(face_template_data, (list, dict)) else str(face_template_data)
    
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO customers (customer_id, name, phone, membership, face_template, loyalty_points)
            VALUES (?, ?, ?, ?, ?, ?);
        """, (customer_id, name, phone, membership, template_str, loyalty_points))
        conn.commit()
    return True, "Customer registered successfully!"

def update_customer_template(customer_id, face_template_data):
    """Update face template for existing customer."""
    template_str = json.dumps(face_template_data) if isinstance(face_template_data, (list, dict)) else str(face_template_data)
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("UPDATE customers SET face_template = ? WHERE customer_id = ?;", (template_str, customer_id))
        conn.commit()

def get_customer(customer_id):
    """Retrieve customer by ID."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT customer_id, name, phone, membership, face_template, loyalty_points, created_at FROM customers WHERE customer_id = ?;", (customer_id,))
        row = cursor.fetchone()
        if row:
            return {
                "customer_id": row[0],
                "name": row[1],
                "phone": row[2],
                "membership": row[3],
                "face_template": json.loads(row[4]) if row[4] and row[4].startswith("[") else row[4],
                "loyalty_points": row[5],
                "created_at": row[6]
            }
        return None

def get_all_customers():
    """Retrieve all customers."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT customer_id, name, phone, membership, loyalty_points, created_at, face_template FROM customers ORDER BY created_at DESC;")
        rows = cursor.fetchall()
        result = []
        for row in rows:
            template = None
            if row[6]:
                try:
                    template = json.loads(row[6])
                except Exception:
                    template = row[6]
            result.append({
                "customer_id": row[0],
                "name": row[1],
                "phone": row[2],
                "membership": row[3],
                "loyalty_points": row[4],
                "created_at": row[5],
                "face_template": template
            })
        return result

def update_customer_points(customer_id, new_total_points):
    """Update loyalty points for a customer."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("UPDATE customers SET loyalty_points = ? WHERE customer_id = ?;", (new_total_points, customer_id))
        conn.commit()

# --- Product Operations ---

def get_all_products():
    """Retrieve all products from inventory."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT product_id, name, price, stock FROM products ORDER BY product_id;")
        rows = cursor.fetchall()
        return [{"product_id": r[0], "name": r[1], "price": r[2], "stock": r[3]} for r in rows]

def get_product(product_id):
    """Retrieve single product by ID."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT product_id, name, price, stock FROM products WHERE product_id = ?;", (product_id,))
        row = cursor.fetchone()
        if row:
            return {"product_id": row[0], "name": row[1], "price": row[2], "stock": row[3]}
        return None

# --- Transaction Operations ---

def save_transaction(transaction_id, customer_id, subtotal, discount, final_amount, points_earned, items):
    """
    Save complete transaction and item details, and update stock & customer loyalty points.
    items list format: [{"product_id": "P001", "name": "Rice", "price": 500, "quantity": 1}, ...]
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 1. Insert transaction
        cursor.execute("""
            INSERT INTO transactions (transaction_id, customer_id, subtotal, discount, final_amount, points_earned, transaction_date)
            VALUES (?, ?, ?, ?, ?, ?, ?);
        """, (transaction_id, customer_id, subtotal, discount, final_amount, points_earned, now_str))
        
        # 2. Insert items & decrement stock
        for item in items:
            cursor.execute("""
                INSERT INTO transaction_items (transaction_id, product_id, quantity, price)
                VALUES (?, ?, ?, ?);
            """, (transaction_id, item["product_id"], item["quantity"], item["price"]))
            
            cursor.execute("""
                UPDATE products SET stock = MAX(0, stock - ?) WHERE product_id = ?;
            """, (item["quantity"], item["product_id"]))
            
        # 3. Increment customer loyalty points
        cursor.execute("""
            UPDATE customers SET loyalty_points = loyalty_points + ? WHERE customer_id = ?;
        """, (points_earned, customer_id))
        
        conn.commit()

def get_all_transactions():
    """Retrieve full transaction list with customer names."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT t.transaction_id, t.customer_id, c.name, c.membership, t.subtotal, t.discount, t.final_amount, t.points_earned, t.transaction_date
            FROM transactions t
            JOIN customers c ON t.customer_id = c.customer_id
            ORDER BY t.transaction_date DESC;
        """)
        rows = cursor.fetchall()
        return [{
            "transaction_id": r[0],
            "customer_id": r[1],
            "customer_name": r[2],
            "membership": r[3],
            "subtotal": r[4],
            "discount": r[5],
            "final_amount": r[6],
            "points_earned": r[7],
            "transaction_date": r[8]
        } for r in rows]

def get_transaction_items(transaction_id):
    """Retrieve transaction item breakdown."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT ti.product_id, p.name, ti.quantity, ti.price
            FROM transaction_items ti
            JOIN products p ON ti.product_id = p.product_id
            WHERE ti.transaction_id = ?;
        """, (transaction_id,))
        rows = cursor.fetchall()
        return [{"product_id": r[0], "name": r[1], "quantity": r[2], "price": r[3]} for r in rows]

# --- Admin Statistics ---

def get_admin_dashboard_stats():
    """Gather metrics and statistics for Admin Dashboard."""
    with get_connection() as conn:
        cursor = conn.cursor()
        
        # Customers summary
        cursor.execute("SELECT COUNT(*), membership FROM customers GROUP BY membership;")
        membership_counts = {"Silver": 0, "Gold": 0, "Platinum": 0}
        total_customers = 0
        for count, tier in cursor.fetchall():
            if tier in membership_counts:
                membership_counts[tier] = count
            total_customers += count
            
        # Total Sales & Transactions
        cursor.execute("SELECT COUNT(*), COALESCE(SUM(final_amount), 0), COALESCE(SUM(points_earned), 0) FROM transactions;")
        t_row = cursor.fetchone()
        total_transactions = t_row[0]
        total_sales = t_row[1]
        
        # Total Loyalty Points in system
        cursor.execute("SELECT COALESCE(SUM(loyalty_points), 0) FROM customers;")
        total_points = cursor.fetchone()[0]
        
        return {
            "total_customers": total_customers,
            "silver_members": membership_counts["Silver"],
            "gold_members": membership_counts["Gold"],
            "platinum_members": membership_counts["Platinum"],
            "total_transactions": total_transactions,
            "total_sales": total_sales,
            "total_loyalty_points": total_points
        }
