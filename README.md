# Face Recognition-Based Smart Shopping System

**Technology Stack:** Python 3.x | Streamlit | OpenCV | SQLite | NumPy | Pandas | Pillow

---

## 📋 Table of Contents
1. [Project Title & Overview](#1-project-title--overview)
2. [Project Scenario](#2-project-scenario)
3. [Problem Statement](#3-problem-statement)
4. [Project Objectives](#4-project-objectives)
5. [Introduction](#5-introduction)
6. [Biometric Technology](#6-biometric-technology)
7. [Why Face Recognition?](#7-why-face-recognition)
8. [System Architecture](#8-system-architecture)
9. [Biometric Workflow & Pipeline](#9-biometric-workflow--pipeline)
10. [System Flowchart](#10-system-flowchart)
11. [Customer Enrollment Process](#11-customer-enrollment-process)
12. [Authentication & Recognition Process](#12-authentication--recognition-process)
13. [Face Recognition Methodology](#13-face-recognition-methodology)
14. [Database Design](#14-database-design)
15. [Membership Benefits & Rewards Engine](#15-membership-benefits--rewards-engine)
16. [Discount & Loyalty Point Calculation](#16-discount--loyalty-point-calculation)
17. [Sample Input & Output](#17-sample-input--output)
18. [Test Cases & Validation](#18-test-cases--validation)
19. [Advantages & Limitations](#19-advantages--limitations)
20. [Security & Privacy Considerations](#20-security--privacy-considerations)
21. [Future Enhancements](#21-future-enhancements)
22. [Installation & How to Run](#22-installation--how-to-run)

---

## 1. Project Title & Overview
**Face Recognition-Based Smart Shopping System** is a complete, working academic prototype designed to automate customer identification, loyalty benefits retrieval, tier-based discount application, and reward points tracking in modern supermarkets using computer vision and local facial biometric security.

---

## 2. Project Scenario
A supermarket wants to recognize registered loyalty members automatically using webcam face recognition during checkout. The system identifies the customer, retrieves their membership benefits (Silver, Gold, or Platinum), applies automatic discounts to their bill, calculates earned loyalty points, updates the database, and prints an itemized receipt without requiring physical membership cards or manual code entries.

---

## 3. Problem Statement
Traditional retail loyalty systems rely on physical cards, phone numbers, or plastic badges, which can be forgotten, misplaced, or shared inappropriately. Manual identification at checkout creates queues and introduces human error. There is a need for a contactless, friction-free, and automated biometric identification system that operates locally without reliance on paid cloud services or external APIs.

---

## 4. Project Objectives
- Implement an end-to-end biometric recognition system locally using Python and OpenCV.
- Design a modular 7-stage biometric processing pipeline (Acquisition, Pre-processing, Extraction, Storage, Matching, Decision, Result).
- Maintain an SQLite database for customer biometrics, product catalog, sales transactions, and loyalty points.
- Provide automatic tier-based discounts (Silver: 5%, Gold: 10%, Platinum: 15%) and points accumulation.
- Build an interactive, user-friendly Streamlit web interface complete with an Admin Dashboard and visual receipt generation.

---

## 5. Introduction
Biometric authentication leverages unique biological characteristics for secure identity verification. Face recognition is non-intrusive and ideal for commercial retail environments. This project demonstrates how computer vision techniques can transform retail operations by connecting biometric security directly with automated business logic.

---

## 6. Biometric Technology
This project uses **Facial Recognition**, a physiological biometric technology. It analyzes structural facial landmark patterns, spatial ratios, and micro-textures (using Local Binary Patterns - LBP) to generate a numerical signature unique to each customer.

---

## 7. Why Face Recognition?
- **Contactless & Hygienic:** Requires no physical touching of scanners or cards.
- **Convenient:** Customers don't need to carry cards or remember passwords.
- **Fast:** Identity matching completes in milliseconds.
- **Seamless Integration:** Integrates naturally with supermarket point-of-sale (POS) webcams.

---

## 8. System Architecture

```mermaid
graph TD
    A[Customer Face] -->|Webcam / Upload| B[Streamlit UI app.py]
    B --> C[OpenCV Face Engine face_engine.py]
    C -->|Haar Cascade| D[Face Detection & Crop]
    D -->|CLAHE & Gaussian Blur| E[Pre-processed Image]
    E -->|LBP Spatial Histogram| F[Biometric Feature Vector]
    F -->|Cosine Similarity| G[Matching Engine]
    G <-->|Fetch Templates| H[(SQLite Database database/shopping.db)]
    G -->|Threshold Decision| I[Customer Identification Status]
    I -->|If Matched| J[Membership & Rewards Engine rewards.py]
    J --> K[Smart Shopping Cart]
    K -->|Automatic Discount| L[Checkout & Receipt Generator utils.py]
    L -->|Update Points & Sales| H
    L --> M[Admin Dashboard Metrics]
```

---

## 9. Biometric Workflow & Pipeline

The implementation follows the classic 7-stage biometric processing model:

1. **Image/Data Acquisition:** Captures RGB face frame via webcam or file upload.
2. **Pre-processing:** Grayscale conversion, CLAHE illumination normalization, Gaussian noise filtering, and 128x128 bounding box cropping.
3. **Feature Extraction:** Extracts Local Binary Patterns (LBP) cell histograms and spatial features into a 1D normalized float vector.
4. **Template Storage:** Serializes biometric vector into JSON format and stores in `customers` table in SQLite (`shopping.db`).
5. **Matching / Authentication:** Calculates Cosine Similarity Percentage between input template vector and all stored database vectors.
6. **Decision Making:** Compares highest similarity against configured threshold (e.g. 65%). If $\ge$ threshold $\rightarrow$ MATCH; else $\rightarrow$ UNKNOWN.
7. **Result Generation:** Displays customer identity, updates active session, grants membership discount, and computes reward points.

---

## 10. System Flowchart

```mermaid
flowchart TD
    Start([Start System]) --> Mode{Select Option}
    Mode -->|Enroll Customer| Enroll[Customer Enrollment Page]
    Mode -->|Authenticate| Recog[Face Recognition Page]
    
    Enroll --> Consent{Consent Accepted?}
    Consent -- NO --> ConsentErr[Display Error: Consent Required] --> Enroll
    Consent -- YES --> DupCheck{Duplicate ID?}
    DupCheck -- YES --> DupErr[Display Error: Duplicate ID] --> Enroll
    DupCheck -- NO --> AcquireE[Acquire Face Image]
    AcquireE --> PreProcE[Pre-process & Crop Face]
    PreProcE --> ExtrE[Extract LBP Feature Vector]
    ExtrE --> StoreDB[(Store Template in SQLite)]
    StoreDB --> SuccE[Display: Customer Enrolled Successfully ✓]
    
    Recog --> AcquireR[Acquire Input Image]
    AcquireR --> DetectR{Face Detected?}
    DetectR -- NO --> NoFaceErr[Display: No Face Detected]
    DetectR -- Single Face --> ExtrR[Extract Biometric Vector]
    DetectR -- Multiple Faces --> MultiErr[Display: Multiple Faces Detected]
    
    ExtrR --> FetchDB[(Fetch Enrolled Templates)]
    FetchDB --> MatchEngine[Calculate Cosine Similarity Scores]
    MatchEngine --> MatchCheck{Highest Score >= Threshold?}
    
    MatchCheck -- NO --> Unrecog[Display: CUSTOMER NOT RECOGNIZED ❌]
    MatchCheck -- YES --> RecogOk[Display: CUSTOMER RECOGNIZED ✓]
    
    RecogOk --> Cart[Smart Shopping Cart]
    Cart --> ApplyDisc[Retrieve Membership & Apply Auto Discount]
    ApplyDisc --> PointsCalc[Calculate Loyalty Points Earned]
    PointsCalc --> Checkout[Checkout & Save Transaction]
    Checkout --> UpdateDB[(Update Points & Stock in SQLite)]
    UpdateDB --> Receipt[Generate & Download Receipt]
    Receipt --> End([End])
```

---

## 11. Customer Enrollment Process
1. Enter Customer ID, Name, Phone Number, and select Membership Tier (Silver/Gold/Platinum).
2. Check mandatory explicit consent checkbox.
3. Capture face image using webcam, file upload, or demo generator.
4. System validates single face presence and checks for duplicate IDs.
5. Biometric pipeline extracts 1D LBP feature template vector.
6. Stores record in SQLite `customers` table and saves cropped face in `dataset/customer_XXX/face.jpg`.

---

## 12. Authentication & Recognition Process
1. Navigate to "Face Recognition" page.
2. Select threshold slider (Default: 65%).
3. Capture face via webcam, file upload, or demo customer selector.
4. Feature vector is compared against all registered database templates using Cosine Similarity.
5. If score $\ge$ threshold: Displays Green Success Card with Customer Name, ID, Membership Tier, Discount %, and Current Loyalty Points.
6. Sets customer as active shopper for automatic discount application during checkout.

---

## 13. Face Recognition Methodology
- **Detection:** OpenCV Haar Cascade Classifier (`haarcascade_frontalface_default.xml`).
- **Illumination Handling:** Contrast Limited Adaptive Histogram Equalization (CLAHE).
- **Descriptor:** Local Binary Pattern (LBP) Spatial Histograms over 4x4 grid cells.
- **Metric:** Cosine Similarity Metric:

$$\text{Similarity}(\mathbf{u}, \mathbf{v}) = \left(\frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}\right) \times 100\%$$

---

## 14. Database Design

### SQLite Database File: `database/shopping.db`

#### Table: `customers`
| Column | Type | Constraints | Description |
|---|---|---|---|
| `customer_id` | TEXT | PRIMARY KEY | Unique Customer ID (e.g. C001) |
| `name` | TEXT | NOT NULL | Customer Full Name |
| `phone` | TEXT | NOT NULL | Contact Phone Number |
| `membership` | TEXT | NOT NULL | Tier: Silver, Gold, Platinum |
| `face_template` | TEXT | JSON | Serialized Biometric Vector |
| `loyalty_points`| INTEGER| DEFAULT 0 | Accumulated Loyalty Points |
| `created_at` | TIMESTAMP| DEFAULT CURRENT_TIMESTAMP | Registration Date |

#### Table: `products`
| Column | Type | Constraints | Description |
|---|---|---|---|
| `product_id` | TEXT | PRIMARY KEY | SKU Code (e.g. P001) |
| `name` | TEXT | NOT NULL | Item Name |
| `price` | REAL | NOT NULL | Item Price (₹) |
| `stock` | INTEGER| DEFAULT 100 | Quantity Available |

#### Table: `transactions`
| Column | Type | Constraints | Description |
|---|---|---|---|
| `transaction_id`| TEXT | PRIMARY KEY | Unique Txn ID (e.g. TXN-...) |
| `customer_id` | TEXT | FOREIGN KEY | References customers(customer_id) |
| `subtotal` | REAL | NOT NULL | Gross Total |
| `discount` | REAL | NOT NULL | Discount Amount Saved |
| `final_amount` | REAL | NOT NULL | Net Amount Paid |
| `points_earned`| INTEGER| NOT NULL | Points Earned from Purchase |
| `transaction_date`| TIMESTAMP| DEFAULT CURRENT_TIMESTAMP | Timestamp |

#### Table: `transaction_items`
| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | INTEGER| PRIMARY KEY AUTOINCREMENT | Item Entry ID |
| `transaction_id`| TEXT | FOREIGN KEY | References transactions(transaction_id) |
| `product_id` | TEXT | FOREIGN KEY | References products(product_id) |
| `quantity` | INTEGER| NOT NULL | Quantity Purchased |
| `price` | REAL | NOT NULL | Unit Price at Purchase |

---

## 15. Membership Benefits & Rewards Engine

| Membership Tier | Automatic Discount | Loyalty Points Rate | Visual Badge |
|---|---|---|---|
| **Silver** | **5% OFF** | 1 Point per ₹10 | 🥈 Silver Member |
| **Gold** | **10% OFF** | 2 Points per ₹10 | 🥇 Gold Member |
| **Platinum** | **15% OFF** | 3 Points per ₹10 | 👑 Platinum Member |

---

## 16. Discount & Loyalty Point Calculation

### Example Calculation:
- **Recognized Customer:** Arun Kumar (C001) — **Gold Member**
- **Cart Contents:** Rice (₹500 x1) + Milk (₹60 x2) + Soap (₹40 x1) = ₹660 Subtotal

$$\text{Discount Amount} = ₹660 \times 10\% = ₹66$$
$$\text{Final Paid Amount} = ₹660 - ₹66 = ₹594$$
$$\text{Points Earned} = \lfloor ₹594 / 10 \rfloor \times 2 = 59 \times 2 = 118 \text{ Points}$$
$$\text{Updated Total Loyalty Points} = 850 + 118 = 968 \text{ Points}$$

---

## 17. Sample Input & Output

### Sample Input:
- **Enrollment Input:** ID: `C004`, Name: `Ananya Roy`, Phone: `9876543213`, Tier: `Gold`, Image: Webcam snapshot / Upload.
- **Recognition Input:** Live webcam feed frame / Uploaded face crop.

### Sample Output Receipt:
```text
================================================
          SMART SHOPPING SYSTEM RECEIPT          
================================================
 Transaction ID : TXN-20260809104500
 Date & Time    : 2026-08-09 10:45:00
 Customer Name  : Arun Kumar
 Customer ID    : C001
 Membership     : GOLD
------------------------------------------------
 ITEM                 QTY   PRICE    SUBTOTAL  
------------------------------------------------
 Rice (5kg)           x1    ₹500     ₹500      
 Milk (1L)            x2    ₹60      ₹120      
 Soap Bar             x1    ₹40      ₹40       
------------------------------------------------
 Subtotal:                            ₹660.00
 Membership Discount (10%):           -₹66.00
================================================
 FINAL AMOUNT PAID:                   ₹594.00
================================================
 Previous Loyalty Points:                    850
 Points Earned This Purchase:               +118
 TOTAL LOYALTY POINTS:                       968
================================================
     Thank you for shopping with us!     
     Biometric Security Academic Demo    
================================================
```

---

## 18. Test Cases & Validation

| Test ID | Test Scenario | Input Data | Expected Output | Status |
|---|---|---|---|---|
| **TC01** | New Customer Enrollment | Valid details + Single face image | Customer enrolled successfully, template saved in SQLite. | ✅ PASS |
| **TC02** | Duplicate Customer ID | Existing ID `C001` | Error message: Customer ID already exists! | ✅ PASS |
| **TC03** | Face Detected in Image | Image with 1 human face | Face bounded in Green box, template extracted. | ✅ PASS |
| **TC04** | No Face Detected | Blank or image without face | Error: No face detected! Please check image. | ✅ PASS |
| **TC05** | Recognized Customer | Enrolled face image | Display "CUSTOMER RECOGNIZED ✓", set active customer. | ✅ PASS |
| **TC06** | Unknown Customer | Unregistered face image | Display "CUSTOMER NOT RECOGNIZED ❌" below threshold. | ✅ PASS |
| **TC07** | Silver Tier Discount | Subtotal ₹1000, Silver Tier | 5% Discount (₹50), Final ₹950. | ✅ PASS |
| **TC08** | Gold Tier Discount | Subtotal ₹1000, Gold Tier | 10% Discount (₹100), Final ₹900. | ✅ PASS |
| **TC09** | Platinum Tier Discount | Subtotal ₹1000, Platinum Tier | 15% Discount (₹150), Final ₹850. | ✅ PASS |
| **TC10** | Loyalty Points Calculation | Final ₹900, Gold Tier | Earns 180 points (90 x 2). | ✅ PASS |
| **TC11** | Empty Cart Checkout | Cart with 0 items | Warning: Cart is empty! Add items first. | ✅ PASS |
| **TC12** | Successful Checkout | Recognized customer + Cart items | Transaction saved, stock reduced, points updated. | ✅ PASS |
| **TC13** | Database Persistence | Restart application | Enrolled customers and transaction history remain intact. | ✅ PASS |

---

## 19. Advantages & Limitations

### Advantages:
- 100% Local processing without external paid APIs or cloud dependencies.
- Automatic membership retrieval eliminates physical loyalty cards.
- End-to-end integration from biometric scan to invoice generation.
- Built-in Demo Mode ensures seamless evaluation under any environment.

### Limitations:
- Extreme pose variations or severe occlusion may require re-scanning.
- OpenCV Haar Cascades can be sensitive to extreme lighting shifts.

---

## 20. Security & Privacy Considerations
- **Local Data Storage:** All face templates and metadata remain inside `database/shopping.db`.
- **Consent Enforcement:** Enrollment requires explicit user consent acceptance.
- **Privacy Design:** Raw facial images are stored locally under consent; template extraction converts visual data to non-reversible numerical vectors.
- **Academic Context Note:** For full enterprise production, AES-256 database encryption and biometric liveness detection should be appended.

---

## 21. Future Enhancements
- Integration of 3D Liveness Detection (blink & facial movement verification) to counter photo spoofing.
- Incorporation of Deep Learning embeddings (e.g. OpenCV SFace / MobileFaceNet).
- Support for automated hardware barcode scanning cameras alongside webcam face detection.

---

## 22. Installation & How to Run

### Step 1: Navigate to Project Directory
```bash
cd face-smart-shopping
```

### Step 2: Install Required Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Initialize Sample Biometric Dataset (Optional)
```bash
python init_sample_data.py
```

### Step 4: Launch Streamlit Application
```bash
python -m streamlit run app.py
```

Application will automatically open in your default browser at `http://localhost:8501`.
#   F a c e - r e c o g n i z a t i o n  
 #   F a c e - r e c o g n i z a t i o n  
 