# 🛒 E-commerce Purchase Prediction

## 🚀 Overview

This project predicts whether a user will make a purchase based on large-scale behavioral logs from an e-commerce platform.

Instead of treating this as a standard classification task, we frame it as:

> **Understanding how user behavior signals translate into purchase intent**

Key challenges:
- Highly **imbalanced data (~11.5% positive)**
- **Weak signals** at user level
- Need to extract **intent from noisy behavioral logs**

---

## 🧠 Core Idea

Rather than directly modeling raw logs, we design a **progressive feature system**:

> **Baseline → Behavioral Signals → Representation Learning**

This allows us to answer a key question:

👉 *How much does behavioral complexity actually help prediction?*

---

## 🧩 Feature Strategy (Design, not just engineering)

### 1. Baseline (User-level aggregation)
Captures *who the user is*:
- activity level
- price exposure
- diversity of behavior

➡️ Insight:  
Baseline already provides **reasonable performance**, meaning:
> purchase behavior is partially predictable from simple statistics

---

### 2. Behavioral Features (Event-derived)
Captures *how the user behaves*:
- session structure
- time dynamics
- funnel transitions (view → cart → purchase)
- repeated interest

➡️ Key Finding:
> **This step provides the largest performance gain**

Why?
- Purchase is not static — it is a **process**
- Behavior patterns encode **intent evolution**

---

### 3. Embedding Features (Representation learning)
Captures *what the user prefers*:
- category-level signals
- latent representation via embedding

➡️ Insight:
- Helps **MLP**, but limited impact on simpler models  
- Suggests:
> representation learning only helps when model capacity is sufficient

---

## 🤖 Model Comparison (What actually matters)

### Linear Regression
- Works as a **strong baseline**
- Performs reasonably well with aggregated features
- Fails to capture:
  - non-linear interactions
  - sequential behavior

➡️ Takeaway:
> Linear models underestimate behavioral complexity

---

### XGBoost
- Captures **non-linear feature interactions**
- Strong improvement over linear models
- Particularly effective with behavioral features

➡️ Takeaway:
> Tree models are highly effective for structured behavioral data

---

### MLP (Best Model)
- Learns **feature interactions + embeddings**
- Fully leverages behavioral + category signals

➡️ Key Result:
> **Best performance across almost all metrics**

But more importantly:
> MLP is the only model that benefits consistently from representation learning

---

## 📊 What We Learned (This is the real value)

### 1. Behavior > Static Features
- Event-derived features dominate performance
- User intent is **dynamic**, not static

---

### 2. Most gains come from Step 2 (Behavior)
- Not from complex models
- Not from embeddings

➡️ Meaning:
> **Feature design matters more than model complexity**

---

### 3. Embeddings are not universally helpful
- Help only when:
  - model is expressive (MLP)
- Limited gain for LR / XGBoost

➡️ Meaning:
> representation learning must match model capacity

---

### 4. High ROC-AUC ≠ Good classification
- Models rank well
- But struggle at decision boundary (F1 lower)

➡️ Meaning:
> ranking ≠ decision making

---

## 🎯 Decision: Threshold Tuning

Instead of using default 0.5:

We explicitly optimize for:
- **High precision**
- Controlled false positives

Strategy:
- Maintain strong F1
- Increase threshold → more conservative predictions

👉 Final choice: **~0.7–0.8**

➡️ Insight:
> In imbalanced problems, threshold is part of the model

---

## ⚠️ Limitations (Honest + important)

- Behavioral features are aggregated → lose sequence detail  
- Category modeling is coarse  
- No explicit modeling of user–category interaction  

---

## 🔮 Future Directions

- Sequential models (RNN / Transformer)
- Fine-grained interaction modeling
- Better representation learning for user intent

---

## 🛠️ Tech Stack

- Python (Pandas, NumPy)
- Scikit-learn
- XGBoost
- PyTorch
- Matplotlib / Plotly

---

## 💡 Final Takeaway

> This project shows that **understanding behavior is more important than choosing complex models**

And more importantly:

> **Good features turn simple models into strong baselines,  
but only expressive models can fully unlock rich behavioral signals**
