# Olist E-Commerce Delivery Delay Early-Warning System
**End-to-End Operational AI: Relational SQL Pipeline, LightGBM, SHAP Explainability & ROI-Driven Threshold Tuning**

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/SQL-SQLite%20%7C%20CTEs%20%26%20Window%20Functions-003B57?logo=sqlite&logoColor=white)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-brightgreen)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-orange)

An end-to-end, production-oriented Machine Learning system built on real-world Brazilian e-commerce data (**~100K orders across 9 relational tables**). Rather than optimizing accuracy in isolation, this project demonstrates how to prevent data leakage in time-series logistics data, overcome the checkout **Information Ceiling** via a **Progressive Prediction (Dispatch Checkpoint)** architecture, explain individual risk drivers with **SHAP**, and convert model probabilities into measurable financial savings (**+187.5% ROI**).

---

## 1. Business Problem & Financial Impact

In e-commerce logistics, late deliveries directly erode customer trust and retention. Initial SQL analysis across **96,353 delivered orders with reviews** quantified the reputational damage:

| Delivery Status | Total Orders | Avg. Review Score (out of 5) | Bad Review Rate (1–2 Stars) |
| :--- | :---: | :---: | :---: |
| **On-Time** | 88,653 | **4.29** | **9.23%** |
| **Late** | 7,700 | **2.57** | **54.03%** *(**5.85x** higher)* |

* **Strategic Bottleneck (Rate vs. Volume):** While **Maranhão (`MA`)** recorded the highest delay *rate* (**19.67%** across 717 orders), **Rio de Janeiro (`RJ`)** represents the largest operational bleed—a **13.47%** delay rate across **12,350 orders** (~**1,664** late shipments, accounting for **21.6%** of all late deliveries nationwide).

**Objective:** Build an operational early-warning system that flags high-risk shipments early enough for proactive intervention (carrier prioritization or proactive customer outreach) while maximizing net financial savings.

---

## 2. Dataset & Relational Schema

Built on the **[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)** (Sep 2016 – Oct 2018), ingested into a relational **SQLite** database comprising **9 normalized tables**:

| Table | Rows | Role in Pipeline |
| :--- | :---: | :--- |
| `orders` | 99,441 | Core fact table: 4 lifecycle timestamps & order status |
| `order_items` | 112,650 | Item-level pricing, freight value, product & seller keys |
| `order_payments` | 103,886 | Payment methods, installments, and transaction values |
| `order_reviews` | 99,224 | Customer ratings (used strictly for Business EDA; excluded from training) |
| `customers` | 99,441 | Customer locations and state codes |
| `sellers` | 3,095 | Seller locations and state codes |
| `products` | 32,951 | Package weight, dimensions, and categories |
| `geolocation` | 1,000,163 | Zip-code coordinates for Haversine distance computation |
| `category_translation` | 71 | Portuguese-to-English product category mapping |

* **Modeling Scope:** Filtered strictly to `order_status = 'delivered'` (**96,470 orders**, **8.11%** overall late rate), excluding canceled or in-transit orders without ground-truth delivery timestamps.

---

## 3. Data Engineering & Feature Pipeline

### A. Relational SQL Layer (`CTEs` & `Window Functions`)
To mirror enterprise data warehouses, all multi-table joins and historical aggregations were executed in **SQLite**:
* **Preventing Fan-Out / Join Explosion:** Aggregated `One-to-Many` tables (`order_items`, `order_payments`, and `geolocation`) inside **Common Table Expressions (CTEs)** before joining to `orders`, preserving exact 1-row-per-order granularity (**96,470** rows).
* **Leakage-Free Seller History in SQL:** Used **SQL Window Functions** (`ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`)—the SQL equivalent of `shift(1).cumsum()`—to compute cumulative past orders (`seller_prev_orders`) and past delays (`seller_prev_late_orders`) strictly from historical records.

### B. Domain-Driven Feature Engineering
* **Geospatial Distance (`distance_km`):** Computed via the **Haversine formula**; late rates rise **2.14x** from **6.4%** (`0–100 km`) to **13.7%** (`2000+ km`).
* **Historical Seller Reliability (`seller_prev_late_rate`, `seller_prev_avg_handling_days`):** Sellers with poor track records (`30%+` historical delays) exhibit a **24.8%** future delay rate vs. **5.5%** for top sellers (**4.5x** lift).
* **30-Day Rolling Congestion Radar (`global_recent_late_rate_30d`, `state_recent_late_rate_30d`):** Captures live regional bottlenecks and postal strikes using strictly backward-looking `merge_asof(direction="backward")` on already-delivered orders, stabilized with **Bayesian Smoothing** for low-volume states.
* **Dispatch Checkpoint Signals (`t = 1`):** Payment approval lag (`approval_hours`), actual seller prep time (`actual_handling_days`), remaining transit buffer (`remaining_days_for_carrier`), required transit speed (`km_per_remaining_day`), and consumed SLA share (`handling_ratio`).

---

## 4. Engineering Challenges & Solutions

| Challenge | Root-Cause Diagnosis | Implemented Solution |
| :--- | :--- | :--- |
| **1. Join Explosion** | `geolocation` contains 1M+ duplicate zip rows; orders have multiple items/payments | Pre-aggregated all `One-to-Many` tables inside `SQL CTEs` before joining, maintaining an exact 96,470-row master table |
| **2. Distribution Shift & Leakage** | Postal strikes in Feb–Mar 2018 spiked delays to **21.4%** vs. **1.4%** in Jun 2018; random splitting leaks temporal context | Enforced a strict **Time-Based Split** (Train: `< 2018-06-01` [77,867 orders]; Test: Jun–Aug 2018 [18,603 orders]) and excluded raw `month` to prevent calendar overfitting |
| **3. Checkout Information Ceiling (`t = 0`)** | Even after adding congestion radars, seller prep history, and L1/L2 regularization, `ROC-AUC` plateaued at **~0.62** because seller prep delays haven't occurred yet at checkout | Adopted industry-standard **Progressive Prediction** by introducing a **Dispatch Checkpoint (`t = 1`)** upon carrier handoff—explicitly excluding **465** orders already past SLA before handoff to guarantee zero leakage |
| **4. Unprofitable Default Threshold (`0.50`)** | `class_weight="balanced"` at `0.50` flagged **35.3%** of all orders (`6,492`), causing a **`-$10,416`** net loss | Applied post-processing **ROI-Driven Threshold Tuning**, shifting the decision gate to **`0.90`** without retraining and turning the system into a **`+$1,800`** net profit |

---

## 5. Model Progression & SHAP Explainability

| Pipeline Stage / Iteration | `ROC-AUC` | `PR-AUC` | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **1. Checkout Baseline (`t = 0`, v1)** | 0.6175 | 0.0764 | Initial checkout-time baseline (26 features) |
| **2. Checkout Tuned (`t = 0`, v2)** | 0.6159 | 0.0719 | Empirically confirmed the physical Information Ceiling at `t = 0` |
| **3. Dispatch Checkpoint (`t = 1`)** | **0.7887** | **0.3172** | **`+17.1` pts** `ROC-AUC` jump; **`4.15x`** `PR-AUC` lift (**`7.11x`** over `0.0446` random baseline) |

### Top Decision Drivers via `SHAP` (Stage 2 — Dispatch)
1. **`remaining_days_for_carrier`:** Primary driver; compressed remaining SLA buffers sharply increase delay risk.
2. **`customer_state` & `global_recent_late_rate_30d`:** Captures regional transit friction and active macro-level congestion.
3. **`km_per_remaining_day` & `handling_ratio`:** High distance-to-buffer pressure and excessive seller prep time strongly push predictions toward delay.

![SHAP Summary Plot](images/shap_dispatch_summary.png)

---

## 6. Financial ROI & Threshold Tuning

Evaluated on the out-of-time test window (3 months: **18,405** in-SLA dispatched orders, **821** late deliveries, **`$20,525`** unmitigated baseline loss):
* **Cost-Benefit Assumptions:** Unmitigated Delay Loss = **`$25`** | Proactive Intervention Cost = **`$3`** | Mitigation Effectiveness = **`60%`** (`$15` recovered per caught delay → **Break-Even Precision = 20.0%**).

| Metric | Default Threshold (`0.50`) | Optimal Threshold (`0.90`) | Impact |
| :--- | :---: | :---: | :--- |
| **Flagged Orders** | 6,492 *(35.3%)* | **320** *(1.74%)* | **-95.1%** ops workload |
| **Precision** | 9.3% | **57.5%** | **6.2x** improvement |
| **Recall** | 73.6% | **22.4%** *(184 caught)* | High-confidence targeting |
| **Overall Accuracy** | 67% | **96%** | +29 pts |
| **Campaign Spend** | $19,476 | **$960** | Focused intervention budget |
| **Net Savings (3 Months)** | **-$10,416** *(Loss)* | **+$1,800** *(Net Profit)* | **`+$12,216`** financial swing |
| **Return on Investment (ROI)** | -53.5% | **+187.5%** | **~$7,200** annualized savings |

![ROI Curve](images/roi_threshold_curve.png)

---

## 7. Production Artifact & Live Inference Verification

The finalized Dispatch model is serialized into a self-contained artifact (`models/olist_dispatch_delay_system.joblib`) bundling:
* Trained **LightGBM** classifier (300 trees).
* Optimal financial decision gate (**`threshold = 0.90`**).
* Exact feature schema and categorical dtype levels (`cat_categories`) to prevent inference-time schema drift.
* Reusable inference function `predict_dispatch_risk()` returning probability, binary alert, and top-3 **SHAP** drivers.

**Out-of-Time Sanity Check:**
* **High-Risk Shipment:** Predicted **`98.4%`** → `ALERT: Proactive Intervention Required` | Ground Truth: **Late (`1`)** | Top Drivers: `handling_ratio (+1.329)`, `km_per_remaining_day (+1.052)`, `remaining_days_for_carrier (+1.007)`.
* **Low-Risk Shipment:** Predicted **`2.0%`** → `OK: Standard Transit` | Ground Truth: **On-Time (`0`)** | Top Drivers: `remaining_days_for_carrier (-1.014)`, `seller_state (-0.803)`, `estimated_days (-0.540)`.

---

## 8. Future Enhancements (Roadmap)

To evolve this system from an offline production artifact into a full-scale MLOps deployment:

1. **Real-Time Inference Microservice (`FastAPI` + `Docker`):** Expose `predict_dispatch_risk()` behind a low-latency **REST API** (using **FastAPI** and **Pydantic** schema validation) containerized with **Docker**, allowing warehouse management systems (WMS) to score packages automatically upon carrier barcode scan.
2. **Interactive Operations Dashboard (`Streamlit`):** Build a lightweight web app where logistics managers can inspect daily flagged orders, view per-order **SHAP** waterfall charts, and dynamically simulate ROI under varying intervention costs and mitigation rates.
3. **Probability Calibration:** Apply **Isotonic Regression** or **Platt Scaling** on top of the `class_weight="balanced"` LightGBM outputs so predicted scores represent true calibrated empirical delay probabilities for downstream SLA engines.
4. **Automated Retraining & Drift Monitoring (`MLOps`):** Implement scheduled batch retraining (e.g., via **GitHub Actions** or **Apache Airflow**) paired with data/concept drift detection (e.g., **Evidently AI** / PSI) to rapidly adapt to seasonal peaks or carrier disruptions.
5. **External Data Enrichment:** Integrate third-party carrier SLA feeds, national holiday calendars, and regional weather/traffic APIs to further reduce uncertainty at both `t = 0` (Checkout) and `t = 1` (Dispatch).

---

## 9. Repository Structure & Tech Stack

```text
olist-delivery-delay-ai/
├── README.md
├── notebooks/
│   └── olist_operational_ai.ipynb
├── models/
│   └── olist_dispatch_delay_system.joblib
└── images/
    ├── shap_dispatch_summary.png
    └── roi_threshold_curve.png
```
## 👨‍💻 Author
**Mohammed Arif Mahyoub Haider**

*Electrical Engineer - Computer and Industrial Control*

---
