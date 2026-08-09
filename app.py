"""
Face Recognition-Based Smart Shopping System
Main Streamlit Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import cv2
import json
import time
import datetime
from PIL import Image
from pathlib import Path

# Local Modules
import config
import database
import rewards
import utils
from face_engine import BiometricFaceEngine, generate_synthetic_demo_face

# Page Configuration
st.set_page_config(
    page_title="Smart Shopping System",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom CSS
st.markdown(utils.load_custom_css(), unsafe_allow_html=True)

# Initialize Database on launch
database.init_db()

# --- Session State Initialization ---
if 'cart' not in st.session_state:
    st.session_state['cart'] = []
if 'active_customer' not in st.session_state:
    st.session_state['active_customer'] = None
if 'demo_mode' not in st.session_state:
    st.session_state['demo_mode'] = False
if 'last_receipt' not in st.session_state:
    st.session_state['last_receipt'] = None
if 'last_recognition' not in st.session_state:
    st.session_state['last_recognition'] = None


# --- Sidebar Navigation ---
st.sidebar.title("🛒 Smart Shopping")
st.sidebar.markdown(f"**{config.SYSTEM_SUBTITLE}**")
st.sidebar.markdown("---")

# Navigation Menu
nav_selection = st.sidebar.radio(
    "Navigation Menu",
    [
        "🏠 Dashboard",
        "👤 Customer Enrollment",
        "📷 Face Recognition",
        "🛒 Smart Shopping",
        "🧾 Checkout",
        "📊 Admin Dashboard",
        "🔐 Biometric Workflow"
    ]
)

st.sidebar.markdown("---")

# Demo Mode Toggle
st.session_state['demo_mode'] = st.sidebar.checkbox(
    "⚡ Enable Demo Mode",
    value=st.session_state['demo_mode'],
    help="Demo mode allows testing face recognition with simulated biometric samples if webcam is unavailable."
)

if st.session_state['demo_mode']:
    st.sidebar.info("⚡ Demo Mode Active: Synthetic biometric data available for instant testing.")

# Active Recognized Customer Widget in Sidebar
st.sidebar.markdown("### 👤 Active Customer")
if st.session_state['active_customer']:
    cust = st.session_state['active_customer']
    st.sidebar.success(f"**{cust['name']}** ({cust['customer_id']})")
    badge_class = f"badge-{cust['membership'].lower()}"
    st.sidebar.markdown(f"Tier: <span class='{badge_class}'>{cust['membership']}</span>", unsafe_allow_html=True)
    st.sidebar.markdown(f"Loyalty Points: **{cust['loyalty_points']} pts**")
    if st.sidebar.button("Clear Recognized Customer", key="sidebar_logout"):
        st.session_state['active_customer'] = None
        st.rerun()
else:
    st.sidebar.warning("No customer recognized yet.")
    st.sidebar.caption("Go to **Face Recognition** to authenticate.")


# ==============================================================================
# PAGE 1: DASHBOARD
# ==============================================================================
if nav_selection == "🏠 Dashboard":
    st.title("🛒 Face Recognition-Based Smart Shopping System")
    st.subheader("Smart Supermarket Biometric Recognition")
    st.markdown("""
    Welcome to the **Smart Supermarket System** powered by **Local Biometric Security & Computer Vision**.
    This project automates customer recognition, loyalty benefits retrieval, automatic discount application, and reward point calculation seamlessly through facial authentication.
    """)
    st.markdown("---")

    # Top Metric Summary Row
    stats = database.get_admin_dashboard_stats()
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Enrolled Customers</div>
            <div class="metric-value">{stats['total_customers']}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Completed Sales</div>
            <div class="metric-value">{stats['total_transactions']}</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Revenue Generated</div>
            <div class="metric-value">₹{stats['total_sales']:.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Loyalty Points</div>
            <div class="metric-value">{stats['total_loyalty_points']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🚀 Quick Operations")
    q_col1, q_col2, q_col3 = st.columns(3)
    
    with q_col1:
        st.info("### 1. Customer Enrollment")
        st.write("Register new customers, capture facial biometrics, and store template securely in local SQLite database.")
        st.caption("Includes duplicate checking & consent verification.")

    with q_col2:
        st.success("### 2. Face Recognition")
        st.write("Scan customer face via webcam or file upload. Extract features & authenticate against enrolled biometric templates.")
        st.caption("Applies configurable similarity thresholds.")

    with q_col3:
        st.warning("### 3. Smart Cart & Checkout")
        st.write("Add items to cart. Recognized customer automatically receives tier-based discounts and earns loyalty points.")
        st.caption("Generates itemized downloadable receipts.")

    st.markdown("---")
    st.markdown("### 🏷️ Membership Benefits Structure")
    m_col1, m_col2, m_col3 = st.columns(3)
    for idx, (tier_name, tier_info) in enumerate(config.MEMBERSHIP_TIERS.items()):
        target_col = [m_col1, m_col2, m_col3][idx]
        with target_col:
            st.markdown(f"#### {tier_info['badge']}")
            st.markdown(f"- **Automatic Discount:** `{tier_info['discount_pct']}%`")
            st.markdown(f"- **Reward Earnings:** `{tier_info['points_per_unit']} Point(s) per ₹10`")
            st.caption(tier_info['desc'])


# ==============================================================================
# PAGE 2: CUSTOMER ENROLLMENT
# ==============================================================================
elif nav_selection == "👤 Customer Enrollment":
    st.title("👤 Customer Enrollment & Biometric Registration")
    st.markdown("Enroll a new supermarket customer by acquiring customer metadata and generating a local biometric face template.")
    st.markdown("---")

    col_form, col_cam = st.columns([1, 1])

    with col_form:
        st.subheader("Customer Details")
        cust_id = st.text_input("Customer ID*", value=f"C{len(database.get_all_customers()) + 1:03d}", help="Unique identifier e.g. C004").strip()
        cust_name = st.text_input("Full Name*", placeholder="e.g. Ananya Roy").strip()
        cust_phone = st.text_input("Phone Number*", placeholder="e.g. 9876543210").strip()
        cust_membership = st.selectbox("Membership Tier*", ["Silver", "Gold", "Platinum"], index=0)

        st.markdown("---")
        consent = st.checkbox("I consent to the use of my facial data for this academic demonstration.*")

    with col_cam:
        st.subheader("Biometric Face Capture")
        capture_method = st.radio("Select Capture Source:", ["📷 Webcam", "📁 File Upload", "⚡ Synthetic Demo Face"], horizontal=True)

        captured_bgr = None

        if capture_method == "📷 Webcam":
            webcam_img = st.camera_input("Take a photo of the customer")
            if webcam_img:
                pil_image = Image.open(webcam_img)
                captured_bgr = utils.PIL_to_cv2(pil_image)

        elif capture_method == "📁 File Upload":
            uploaded_file = st.file_uploader("Upload Face Image (JPG/PNG)", type=["jpg", "jpeg", "png"])
            if uploaded_file:
                pil_image = Image.open(uploaded_file)
                captured_bgr = utils.PIL_to_cv2(pil_image)
                st.image(pil_image, caption="Uploaded Image", width=250)

        else: # Synthetic Demo Face
            st.info("Synthetic demo mode face generator for offline testing.")
            demo_cid = cust_id if cust_id else "C999"
            demo_cname = cust_name if cust_name else "Demo User"
            captured_bgr = generate_synthetic_demo_face(demo_cid, demo_cname)
            st.image(utils.cv2_to_PIL(captured_bgr), caption=f"Generated Synthetic Face for {demo_cname}", width=250)

    st.markdown("---")
    
    if st.button("Register & Enroll Customer 🚀", type="primary"):
        # Validation checks
        if not consent:
            st.error("⚠️ Consent Required! You must check the consent box before enrolling biometric data.")
        elif not cust_id or not cust_name or not cust_phone:
            st.error("⚠️ Validation Error: Please fill in all required fields (Customer ID, Name, Phone).")
        elif database.customer_exists(cust_id):
            st.error(f"⚠️ Duplicate Error: Customer ID '{cust_id}' is already registered in the system! Use a unique ID.")
        elif captured_bgr is None:
            st.error("⚠️ Image Error: Please capture or upload a face image.")
        else:
            with st.spinner("Processing biometric face pipeline (Acquisition -> Detection -> Pre-processing -> Feature Extraction)..."):
                # Run Biometric Pipeline
                success, msg, face_crop, bbox, template_vector, num_faces = BiometricFaceEngine.generate_template_from_image(captured_bgr)

                if not success:
                    st.error(f"❌ Biometric Enrollment Failed: {msg}")
                else:
                    # Save to SQLite Database
                    db_success, db_msg = database.add_customer(
                        customer_id=cust_id,
                        name=cust_name,
                        phone=cust_phone,
                        membership=cust_membership,
                        face_template_data=template_vector,
                        loyalty_points=0
                    )

                    if db_success:
                        # Save cropped face to dataset directory
                        cust_folder = config.DATASET_DIR / f"customer_{cust_id}"
                        cust_folder.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(cust_folder / "face.jpg"), face_crop)

                        st.success(f"✅ Customer Enrolled Successfully! {db_msg}")
                        
                        res_col1, res_col2 = st.columns(2)
                        with res_col1:
                            annotated_img = BiometricFaceEngine.draw_bounding_box(captured_bgr, bbox, label=f"Enrolled: {cust_name}")
                            st.image(utils.cv2_to_PIL(annotated_img), caption="Detected & Bounded Face", width=300)
                        with res_col2:
                            st.image(utils.cv2_to_PIL(face_crop), caption="Pre-processed Biometric Face Crop (128x128)", width=150)
                            st.json({
                                "Customer ID": cust_id,
                                "Name": cust_name,
                                "Membership": cust_membership,
                                "Biometric Vector Dimensions": len(template_vector),
                                "Face Bounding Box (x,y,w,h)": bbox
                            })
                    else:
                        st.error(f"❌ Database Insertion Error: {db_msg}")


# ==============================================================================
# PAGE 3: FACE RECOGNITION
# ==============================================================================
elif nav_selection == "📷 Face Recognition":
    st.title("📷 Biometric Face Authentication")
    st.markdown("Scan customer face image to perform local biometric matching against registered SQLite database templates.")
    st.markdown("---")

    # Configurable Recognition Threshold
    col_thresh, col_source = st.columns([1, 2])
    with col_thresh:
        st.subheader("Recognition Controls")
        rec_threshold = st.slider("Recognition Threshold (%)", min_value=40.0, max_value=90.0, value=config.DEFAULT_MATCH_THRESHOLD, step=1.0, help="Minimum Cosine Similarity % required to confirm identity match.")
        st.caption(f"Current Configured Threshold: `{rec_threshold}%`")

    with col_source:
        st.subheader("Face Input Source")
        rec_source = st.radio("Select Source:", ["📷 Webcam", "📁 File Upload", "⚡ Select Enrolled Demo Customer"], horizontal=True)

    input_bgr = None

    if rec_source == "📷 Webcam":
        rec_cam = st.camera_input("Scan face for recognition")
        if rec_cam:
            input_bgr = utils.PIL_to_cv2(Image.open(rec_cam))

    elif rec_source == "📁 File Upload":
        uploaded_rec = st.file_uploader("Upload Image to Recognize", type=["jpg", "jpeg", "png"], key="rec_uploader")
        if uploaded_rec:
            pil_img = Image.open(uploaded_rec)
            input_bgr = utils.PIL_to_cv2(pil_img)
            st.image(pil_img, caption="Input Face Image", width=250)

    else: # Select Enrolled Demo Customer
        st.info("Test recognition with enrolled customer sample datasets.")
        all_custs = database.get_all_customers()
        if all_custs:
            selected_cust_id = st.selectbox("Select Customer to Test:", [f"{c['customer_id']} - {c['name']} ({c['membership']})" for c in all_custs])
            sel_cid = selected_cust_id.split(" - ")[0]
            sel_cust_obj = database.get_customer(sel_cid)
            
            # Check if dataset face image exists or generate synthetic face matching ID
            cust_img_path = config.DATASET_DIR / f"customer_{sel_cid}" / "face.jpg"
            if cust_img_path.exists():
                input_bgr = cv2.imread(str(cust_img_path))
            else:
                input_bgr = generate_synthetic_demo_face(sel_cid, sel_cust_obj['name'])
                
            st.image(utils.cv2_to_PIL(input_bgr), caption=f"Biometric Input Image for {sel_cust_obj['name']}", width=250)
        else:
            st.warning("No enrolled customers found in database! Please enroll a customer first.")

    st.markdown("---")

    if st.button("Perform Face Recognition 🔍", type="primary"):
        if input_bgr is None:
            st.error("⚠️ Please capture or upload a face image first.")
        else:
            enrolled_customers = database.get_all_customers()
            if not enrolled_customers:
                st.error("⚠️ No enrolled customers in database! Please enroll customers before running recognition.")
            else:
                with st.spinner("Running Biometric Authentication Engine..."):
                    auth_result = BiometricFaceEngine.authenticate_face(
                        image_bgr=input_bgr,
                        enrolled_customers=enrolled_customers,
                        threshold=rec_threshold
                    )

                    st.session_state['last_recognition'] = auth_result

                    # Display Visual Bounding Box Result
                    res_img = BiometricFaceEngine.draw_bounding_box(
                        input_bgr,
                        auth_result["bbox"],
                        label=auth_result["best_match_customer"]["name"] if auth_result["is_recognized"] else "Unrecognized",
                        is_success=auth_result["is_recognized"]
                    )

                    col_left, col_right = st.columns([1, 1])

                    with col_left:
                        st.image(utils.cv2_to_PIL(res_img), caption="Biometric Scan Result", use_container_width=True)

                    with col_right:
                        if auth_result["is_recognized"]:
                            cust = auth_result["best_match_customer"]
                            st.session_state['active_customer'] = cust
                            tier_info = rewards.get_membership_info(cust['membership'])

                            st.markdown(f"""
                            <div class="recognition-success">
                                <h2>CUSTOMER RECOGNIZED ✓</h2>
                                <hr style="margin: 8px 0;">
                                <h4>Name: <b>{cust['name']}</b></h4>
                                <p>Customer ID: <b>{cust['customer_id']}</b></p>
                                <p>Membership: <b>{tier_info['badge']}</b></p>
                                <p>Recognition Confidence: <b>{auth_result['confidence']}%</b> (Threshold: {rec_threshold}%)</p>
                                <p>Automatic Discount: <b>{tier_info['discount_pct']}% OFF</b></p>
                                <p>Current Loyalty Points: <b>{cust['loyalty_points']} Points</b></p>
                            </div>
                            """, unsafe_allow_html=True)

                            st.success("✅ Active customer set! Proceed to **Smart Shopping** to enjoy membership benefits.")

                        else:
                            st.session_state['active_customer'] = None
                            st.markdown(f"""
                            <div class="recognition-fail">
                                <h2>CUSTOMER NOT RECOGNIZED ❌</h2>
                                <hr style="margin: 8px 0;">
                                <p>{auth_result['message']}</p>
                                <p>Highest Match Score: <b>{auth_result['confidence']}%</b> (Required Threshold: {rec_threshold}%)</p>
                            </div>
                            """, unsafe_allow_html=True)
                            st.error("No matching registered customer found above threshold.")

                    # Show Comparison Table against Database Candidates
                    if auth_result["all_scores"]:
                        st.markdown("### 📊 Candidate Similarity Breakdown")
                        scores_df = pd.DataFrame(auth_result["all_scores"])
                        scores_df["Similarity %"] = scores_df["similarity"].apply(lambda x: f"{x:.2f}%")
                        scores_df["Status"] = scores_df["similarity"].apply(lambda x: "MATCH (Passed Threshold)" if x >= rec_threshold else "Rejected (Below Threshold)")
                        st.table(scores_df[["customer_id", "name", "Similarity %", "Status"]])


# ==============================================================================
# PAGE 4: SMART SHOPPING CART
# ==============================================================================
elif nav_selection == "🛒 Smart Shopping":
    st.title("🛒 Smart Supermarket Cart")
    st.markdown("Browse supermarket catalog, manage items, and automatically receive facial biometric membership benefits.")
    st.markdown("---")

    # Customer Recognition Status Header
    active_cust = st.session_state['active_customer']
    if active_cust:
        tier_info = rewards.get_membership_info(active_cust['membership'])
        st.success(f"🛒 **Active Shopper:** {active_cust['name']} ({active_cust['customer_id']}) | Tier: **{tier_info['badge']}** | Automatic **{tier_info['discount_pct']}% Discount** Applied!")
    else:
        st.warning("⚠️ No recognized customer active! You can still shop, but guest checkout receives no membership discount or loyalty points. [Authenticate Here](#)")
        if st.button("⚡ Quick Load Demo Recognized Customer (Arun - Gold)", key="quick_demo_cust"):
            demo_c = database.get_customer("C001")
            if demo_c:
                st.session_state['active_customer'] = demo_c
                st.rerun()

    st.markdown("---")
    col_cat, col_cart = st.columns([1.2, 1])

    # --- Product Catalog Column ---
    with col_cat:
        st.subheader("📦 Product Catalog")
        products = database.get_all_products()

        for prod in products:
            p_col1, p_col2, p_col3 = st.columns([2, 1, 1])
            with p_col1:
                st.markdown(f"**{prod['name']}** `({prod['product_id']})`")
                st.caption(f"Stock Available: {prod['stock']} units")
            with p_col2:
                st.markdown(f"**₹{prod['price']:.2f}**")
            with p_col3:
                if st.button(f"Add ➕", key=f"add_{prod['product_id']}"):
                    # Add to cart logic
                    cart = st.session_state['cart']
                    existing_item = next((item for item in cart if item['product_id'] == prod['product_id']), None)
                    if existing_item:
                        existing_item['quantity'] += 1
                    else:
                        cart.append({
                            "product_id": prod['product_id'],
                            "name": prod['name'],
                            "price": prod['price'],
                            "quantity": 1
                        })
                    st.toast(f"Added {prod['name']} to cart!")
                    st.rerun()
            st.markdown("<hr style='margin: 4px 0;'>", unsafe_allow_html=True)

    # --- Shopping Cart Column ---
    with col_cart:
        st.subheader("🛍️ Current Shopping Cart")
        cart = st.session_state['cart']

        if not cart:
            st.info("Your shopping cart is empty. Click 'Add ➕' on catalog items.")
        else:
            cart_subtotal = 0.0
            for idx, item in enumerate(cart):
                item_total = item['price'] * item['quantity']
                cart_subtotal += item_total

                c_item_1, c_item_2, c_item_3, c_item_4 = st.columns([2, 1.2, 1, 0.8])
                with c_item_1:
                    st.write(f"**{item['name']}**")
                    st.caption(f"₹{item['price']:.0f} each")
                with c_item_2:
                    btn_m, btn_q, btn_p = st.columns(3)
                    if btn_m.button("-", key=f"minus_{item['product_id']}"):
                        if item['quantity'] > 1:
                            item['quantity'] -= 1
                        else:
                            cart.pop(idx)
                        st.rerun()
                    btn_q.write(f"{item['quantity']}")
                    if btn_p.button("+", key=f"plus_{item['product_id']}"):
                        item['quantity'] += 1
                        st.rerun()
                with c_item_3:
                    st.write(f"₹{item_total:.2f}")
                with c_item_4:
                    if st.button("🗑️", key=f"del_{item['product_id']}"):
                        cart.pop(idx)
                        st.rerun()

            st.markdown("---")
            st.markdown("### 💰 Cart Summary")

            # Calculate Discount & Points
            mem_tier = active_cust['membership'] if active_cust else "Silver"
            disc_pct, disc_amt, final_amt = rewards.calculate_discount(cart_subtotal, mem_tier)
            est_points = rewards.calculate_loyalty_points(final_amt, mem_tier) if active_cust else 0

            st.write(f"**Subtotal:** ₹{cart_subtotal:.2f}")
            if active_cust:
                st.write(f"**Membership Discount ({active_cust['membership']} - {disc_pct}%):** -₹{disc_amt:.2f}")
                st.markdown(f"### **Final Amount: ₹{final_amt:.2f}**")
                st.info(f"🎁 **Estimated Loyalty Points to Earn:** +{est_points} pts")
            else:
                st.markdown(f"### **Final Amount: ₹{cart_subtotal:.2f}**")
                st.caption("Recognize your face to unlock automatic member discounts!")

            st.markdown("---")
            col_checkout, col_clear = st.columns([1.5, 1])
            with col_checkout:
                if st.button("Proceed to Checkout 🧾", type="primary", use_container_width=True):
                    st.switch_page if hasattr(st, 'switch_page') else None
                    nav_selection = "🧾 Checkout"
                    st.rerun()
            with col_clear:
                if st.button("Clear Cart 🗑️", use_container_width=True):
                    st.session_state['cart'] = []
                    st.rerun()


# ==============================================================================
# PAGE 5: CHECKOUT & RECEIPT
# ==============================================================================
elif nav_selection == "🧾 Checkout":
    st.title("🧾 Smart Shopping Checkout")
    st.markdown("Review final bill breakdown, apply biometric loyalty rewards, save transaction, and print receipt.")
    st.markdown("---")

    active_cust = st.session_state['active_customer']
    cart = st.session_state['cart']

    if not cart:
        st.warning("⚠️ Your shopping cart is empty! Add items from **Smart Shopping** before checking out.")
    elif not active_cust:
        st.error("⚠️ Customer Authentication Required! Please perform **Face Recognition** to associate customer membership for checkout.")
        if st.button("⚡ Use Demo Recognized Customer (Arun Kumar - C001)"):
            st.session_state['active_customer'] = database.get_customer("C001")
            st.rerun()
    else:
        # Calculate final breakdown
        subtotal = sum(item['price'] * item['quantity'] for item in cart)
        mem_tier = active_cust['membership']
        disc_pct, disc_amt, final_amt = rewards.calculate_discount(subtotal, mem_tier)
        points_earned = rewards.calculate_loyalty_points(final_amt, mem_tier)
        new_total_points = active_cust['loyalty_points'] + points_earned
        
        txn_id = f"TXN-{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"

        # Generate printable ASCII receipt
        receipt_text = utils.generate_receipt_text(
            transaction_id=txn_id,
            customer=active_cust,
            cart_items=cart,
            subtotal=subtotal,
            discount_pct=disc_pct,
            discount_amount=disc_amt,
            final_amount=final_amt,
            points_earned=points_earned,
            new_total_points=new_total_points
        )

        col_rec, col_actions = st.columns([1.2, 1])

        with col_rec:
            st.subheader("🧾 Generated Receipt Preview")
            st.markdown(f"<div class='receipt-box'>{receipt_text}</div>", unsafe_allow_html=True)

        with col_actions:
            st.subheader("💳 Complete Transaction")
            st.markdown(f"**Customer:** {active_cust['name']} ({active_cust['customer_id']})")
            st.markdown(f"**Membership:** {active_cust['membership']} Tier")
            st.markdown(f"**Previous Loyalty Points:** {active_cust['loyalty_points']} pts")
            st.markdown(f"**Points Earned:** `+{points_earned} pts`")
            st.markdown(f"**New Loyalty Points Balance:** `{new_total_points} pts`")
            st.markdown("---")

            if st.button("Complete Checkout & Save Transaction ✅", type="primary", use_container_width=True):
                # Save transaction in SQLite
                database.save_transaction(
                    transaction_id=txn_id,
                    customer_id=active_cust['customer_id'],
                    subtotal=subtotal,
                    discount=disc_amt,
                    final_amount=final_amt,
                    points_earned=points_earned,
                    items=cart
                )

                # Update active customer in session state
                active_cust['loyalty_points'] = new_total_points
                st.session_state['active_customer'] = active_cust
                st.session_state['last_receipt'] = receipt_text
                st.session_state['cart'] = []

                st.balloons()
                st.success("🎉 Transaction Completed & Saved Successfully!")

            if st.session_state['last_receipt']:
                st.download_button(
                    label="Download Text Receipt 📄",
                    data=st.session_state['last_receipt'],
                    file_name=f"{txn_id}_receipt.txt",
                    mime="text/plain",
                    use_container_width=True
                )


# ==============================================================================
# PAGE 6: ADMIN DASHBOARD
# ==============================================================================
elif nav_selection == "📊 Admin Dashboard":
    st.title("📊 Supermarket Admin Dashboard")
    st.markdown("System analytics, customer membership distribution, product inventory, and sales records.")
    st.markdown("---")

    stats = database.get_admin_dashboard_stats()

    # Top Metric Bar
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Customers", stats['total_customers'])
    m2.metric("Silver Members", stats['silver_members'])
    m3.metric("Gold Members", stats['gold_members'])
    m4.metric("Platinum Members", stats['platinum_members'])
    m5.metric("Total Revenue", f"₹{stats['total_sales']:.2f}")

    st.markdown("---")

    tab_txns, tab_custs, tab_prods = st.tabs(["🛒 Sales Transactions", "👤 Customer Directory", "📦 Product Inventory"])

    with tab_txns:
        st.subheader("Recent Sales Transactions")
        transactions = database.get_all_transactions()
        if transactions:
            df_t = pd.DataFrame(transactions)
            df_t["subtotal"] = df_t["subtotal"].apply(lambda x: f"₹{x:.2f}")
            df_t["discount"] = df_t["discount"].apply(lambda x: f"₹{x:.2f}")
            df_t["final_amount"] = df_t["final_amount"].apply(lambda x: f"₹{x:.2f}")
            st.dataframe(df_t, use_container_width=True)
        else:
            st.info("No sales transactions recorded yet.")

    with tab_custs:
        st.subheader("Registered Customers & Biometric Status")
        custs = database.get_all_customers()
        if custs:
            df_c = pd.DataFrame(custs)
            df_c["Has Biometric Template"] = df_c["face_template"].apply(lambda x: "Yes (Vector Present)" if x else "No")
            st.dataframe(df_c[["customer_id", "name", "phone", "membership", "loyalty_points", "Has Biometric Template", "created_at"]], use_container_width=True)
        else:
            st.info("No registered customers found.")

    with tab_prods:
        st.subheader("Current Inventory Stock")
        prods = database.get_all_products()
        df_p = pd.DataFrame(prods)
        df_p["price"] = df_p["price"].apply(lambda x: f"₹{x:.2f}")
        st.dataframe(df_p, use_container_width=True)


# ==============================================================================
# PAGE 7: BIOMETRIC WORKFLOW
# ==============================================================================
elif nav_selection == "🔐 Biometric Workflow":
    st.title("🔐 Biometric Security Workflow & Pipeline Architecture")
    st.markdown("Detailed breakdown of the **7 Core Biometric Security Pipeline Stages** implemented in this application:")

    st.markdown("---")

    stages_info = [
        ("1. Image / Data Acquisition", "Captures customer face frame from live webcam feed or static image file upload using OpenCV / Streamlit interface."),
        ("2. Pre-processing", "Converts RGB image to Grayscale, applies Contrast Limited Adaptive Histogram Equalization (CLAHE) for illumination invariance, Gaussian Blur for noise removal, detects face region using OpenCV Haar Cascades, and resizes crop to 128x128."),
        ("3. Feature Extraction", "Computes Local Binary Patterns (LBP) histogram features across 4x4 spatial cells and concatenates with normalized thumbnail features to build a robust 1D biometric vector signature."),
        ("4. Template Storage", "Serializes feature vector into JSON array format and stores locally in SQLite database along with customer metadata."),
        ("5. Matching / Authentication", "Calculates Cosine Similarity distance metric between live query face vector and enrolled SQLite database templates."),
        ("6. Decision Making", "Compares maximum similarity percentage against configured threshold (e.g. 65%). Accepts match if >= threshold; rejects if below."),
        ("7. Result Generation", "Outputs identification decision, retrieves customer membership tier, calculates automatic discounts, and grants reward points.")
    ]

    for stage_title, stage_desc in stages_info:
        with st.expander(f"📌 {stage_title}", expanded=True):
            st.write(stage_desc)

    st.markdown("---")
    st.markdown("### 🧪 Live Biometric Pipeline Visualizer")
    st.markdown("Upload any face image to inspect intermediate outputs of each processing stage:")

    test_img_file = st.file_uploader("Upload Image to Inspect Pipeline", type=["jpg", "png", "jpeg"], key="pipeline_inspector")
    if test_img_file:
        pil_in = Image.open(test_img_file)
        bgr_in = utils.PIL_to_cv2(pil_in)

        faces, eq_gray = BiometricFaceEngine.detect_faces(bgr_in)
        
        p_col1, p_col2, p_col3, p_col4 = st.columns(4)
        with p_col1:
            st.image(pil_in, caption="1. Original Acquisition", use_container_width=True)
        with p_col2:
            st.image(eq_gray, caption="2. CLAHE Pre-processed", use_container_width=True)
        with p_col3:
            if len(faces) > 0:
                face_crop = BiometricFaceEngine.preprocess_face(eq_gray, tuple(faces[0]))
                st.image(face_crop, caption="3. Cropped Face (128x128)", use_container_width=True)
            else:
                st.error("No face detected")
        with p_col4:
            if len(faces) > 0:
                vec = BiometricFaceEngine.extract_lbp_features(face_crop)
                st.write(f"**4. Biometric Feature Vector**")
                st.caption(f"Length: {len(vec)} values")
                st.line_chart(vec[:50])
