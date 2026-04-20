# ⚡ EduShare — E-Learning Resource Sharing Platform
Change the app name in one place by setting the `APP_NAME` environment variable, or update the default in [app.py](app.py#L9).
### Flask + ML (Collaborative Filtering) | College Major Project

---

## 📁 Project Structure

```
elearn/
├── app.py               # Main Flask application (routes, models, views)
├── ml_recommender.py    # ML engine — Collaborative Filtering (scikit-learn)
├── requirements.txt     # Python dependencies
├── model/               # Auto-created — stores trained model (.pkl)
├── uploads/             # Auto-created — uploaded resource files
└── templates/
    ├── base.html         # Shared layout, navbar, styles
    ├── login.html
    ├── register.html
    ├── dashboard.html    # Home with ML recommendations
    ├── resources.html    # Browse/search all resources
    ├── resource_detail.html  # View, download, rate a resource
    ├── upload.html       # Upload new resource
    └── profile.html      # User profile + activity log
```

---

## ⚙️ Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
python app.py
```

### 3. Open in browser
```
http://127.0.0.1:5000
```

### 4. Demo login
| Username | Password | Role       |
|----------|----------|------------|
| admin    | admin123 | Instructor |

---

## 🤖 How the ML Works

### Algorithm: Collaborative Filtering (User-User)

| Step | What Happens |
|------|-------------|
| 1    | Every user action (view, download, rate) is stored as an **Interaction** in the database |
| 2    | A **user × resource matrix** is built — each cell = weighted interaction score |
| 3    | **Cosine Similarity** (scikit-learn) computes how similar each pair of users is |
| 4    | For the logged-in user, the **K most similar users** are found |
| 5    | Their interactions are aggregated (weighted by similarity) to score unseen resources |
| 6    | Top-N resources are shown as **"ML Recommended For You"** on the dashboard |

### Action Weights
| Action   | Weight |
|----------|--------|
| view     | 0.3    |
| download | 1.0    |
| rate     | rating ÷ 5 (0.2–1.0) |

### Training
Click **🔁 Retrain ML** on the dashboard to retrain and save the model to `model/cf_matrix.pkl`.

---

## 🗃️ Database Models

| Model       | Key Fields |
|-------------|------------|
| User        | id, username, email, password, role (student/instructor) |
| Resource    | id, title, description, subject, difficulty, tags, filename, views, downloads |
| Interaction | user_id, resource_id, action (view/download/rate), rating, timestamp |

---

## ✨ Features

- 🔐 User authentication (register / login / logout)
- 📤 Upload resources (PDF, PPT, DOC, TXT, MP4, images)
- 🔍 Search & filter by subject, difficulty, keyword
- 🤖 **ML-powered recommendations** (collaborative filtering)
- ⭐ Rate resources (1–5 stars)
- 👤 User profile with activity log
- 🔁 On-demand ML retraining

---

## 🧪 Tech Stack

| Layer     | Technology |
|-----------|-----------|
| Backend   | Flask (Python) |
| Database  | SQLite + SQLAlchemy ORM |
| ML        | scikit-learn (cosine_similarity), NumPy |
| Frontend  | Jinja2 templates, vanilla CSS |
| Auth      | Werkzeug password hashing |

---

## 📝 Notes for Report / Viva

- **ML Model**: User-User Collaborative Filtering using `sklearn.metrics.pairwise.cosine_similarity`
- **Matrix**: Sparse user × resource interaction matrix, values weighted by action type
- **Cold Start**: New users with no history get fallback recommendations (most downloaded)
- **Persistence**: Model stored as `model/cf_matrix.pkl` using Python `pickle`
- **Scalability**: For production, replace SQLite with PostgreSQL and use matrix factorization (SVD)
