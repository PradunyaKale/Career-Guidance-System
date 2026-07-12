# 🧠 Career Guidance System

An AI-powered Career Guidance System that helps students and working professionals make informed career decisions. It combines a **student career predictor**, a **resume-based skill gap analyzer**, a **hybrid course recommender**, and a **RAG-powered career guidance chatbot** — all wrapped in an interactive Gradio interface.

---

## ✨ Features

### 🎓 For Students — Career Path Prediction

- Takes academic performance (Math, Physics, Chemistry, Biology, English, History, Geography), self-study hours, absence days, part-time job status, and extracurricular involvement as input.
- Uses a trained **classification model** (`model.pkl`) with feature scaling (`scaler.pkl`) to predict the **top 5 most suitable career paths** out of 17 possible classes (Software Engineer, Doctor, Scientist, Designer, Business Owner, etc.), along with prediction probabilities.

### 💼 For Professionals — Resume Parsing & Skill Gap Analysis

- Upload a **PDF resume** or manually enter your skills.
- Extracts text from the resume using `pdfplumber` and identifies known technical skills using NLTK tokenization against a curated skills database built from IT job postings.
- Select a target **job role**, and the system:
  - Highlights **missing skills** you need to acquire for that role.
  - Recommends the **top 5 relevant courses** using a **hybrid recommendation engine**:
    - **Content-based filtering** — cosine similarity between job roles and courses (`similarity_matrix.pkl`).
    - **Collaborative filtering** — an SVD-based model (`svd.pkl`) trained on course ratings.
    - Both result sets are merged and deduplicated for the final recommendation list.

### 💬 AI Career Guidance Chatbot (RAG)

- A conversational assistant built with **LangChain + Chroma + Ollama (Llama 3.2)**.
- Retrieves relevant context from a merged vector database (`merged_db`) built from:
  - 700+ specialization-to-skills mappings.
  - Detailed IT job role descriptions and required skills.
- Uses **HuggingFace sentence-transformer embeddings** (`all-MiniLM-L6-v2`) for semantic search.
- Answers questions like *"What skills do I need for a Cloud Engineer role?"* or *"What jobs can I get with Python and SQL?"* with friendly, motivating, context-grounded responses while maintaining conversation history.

### 🖥️ Unified Gradio Interface

A single web app lets the user choose between **Student**, **Professional**, or **Career Chat Assistant** modes, dynamically showing the relevant form.

---

## 📸 Screenshots

### Student Mode — Career Path Prediction

Enter academic scores and lifestyle details to get your top predicted career paths with probabilities.

| Input Form | Prediction Output |
| --- | --- |
| ![Student input form](screenshots/student_form.png) | ![Top 5 career paths output](screenshots/student_results.png) |

### Professional Mode — Resume Skill Gap Analysis

Upload a resume (or enter skills manually), pick a target role, and get missing skills plus course recommendations.

![Skill gap analysis and course recommendations](screenshots/professional_skillgap.png)

### Career Chat Assistant — RAG Chatbot

A conversational assistant that answers career and skill-related questions with context-grounded, motivating responses.

![Chatbot welcome message](screenshots/chatbot_intro.png)

![Chatbot answering a skills question](screenshots/chatbot_query.png)

![Chatbot detailed skill breakdown response](screenshots/chatbot_response.png)

---

## 🏗️ Tech Stack

| Layer          | Technology                                                                  |
| -------------- | --------------------------------------------------------------------------- |
| UI             | Gradio                                                                      |
| ML Models      | scikit-learn (classification, SVD), pickle                                  |
| NLP            | NLTK (tokenization, stopwords)                                              |
| Resume Parsing | pdfplumber                                                                  |
| Vector Store   | ChromaDB                                                                    |
| Embeddings     | HuggingFace `sentence-transformers/all-MiniLM-L6-v2`                        |
| LLM            | Ollama (Llama 3.2) via LangChain / OpenAI-compatible client                 |
| Data Handling  | pandas, numpy                                                               |
| RAG Framework  | LangChain (`langchain-chroma`, `langchain-huggingface`, `langchain-ollama`) |

---

## 📁 Repository Structure

```
Career-Guidance-System/
├── data/
│   ├── IT_Job_Roles_Skills.csv              # Job titles, descriptions, required skills, certifications
│   ├── encoded-IT_Job_Roles_Skills.csv       # Encoded version used for embeddings
│   ├── large_skills_dataset.csv              # Specialization → required skills mapping
│   ├── coursera_course_dataset_v2_no_null.csv
│   ├── coursera_course_dataset_v3.csv        # Coursera course catalog with ratings/reviews
│   └── student-scores.csv                    # Training data for the career predictor
├── merged_db/                                 # Persisted Chroma vector store
├── Main.ipynb                                 # Main app: integrates all modules + Gradio UI + RAG chatbot
├── ResumeParsingAPI.ipynb                     # Resume text & skill extraction logic (training/dev notebook)
├── SkillGap.ipynb                             # Skill gap analysis logic (training/dev notebook)
├── studies_recommendation.ipynb               # Career predictor training (model selection + Random Forest) and course recommendation engine (content + collaborative filtering)
├── model.pkl                                  # Trained career prediction classifier (Random Forest)
├── scaler.pkl                                 # Feature scaler for the career predictor
├── similarity_matrix.pkl                      # Precomputed cosine similarity matrix (content-based filtering)
├── svd.pkl                                    # Trained SVD model (collaborative filtering)
└── .gitignore
```

> **Note:** `ResumeParsingAPI.ipynb`, `SkillGap.ipynb`, and `studies_recommendation.ipynb` contain the standalone development/training logic for their respective modules — the final, integrated versions of this logic run inside `Main.ipynb`, which is the notebook to execute for the actual app.

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.9+
- [Ollama](https://ollama.com/) installed locally, with the `llama3.2` model pulled:

```
ollama pull llama3.2
ollama serve
```

### 1. Clone the repository

```
git clone https://github.com/PradunyaKale/Career-Guidance-System.git
cd Career-Guidance-System
```

### 2. Create a virtual environment (recommended)

```
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```
pip install gradio pdfplumber nltk pandas numpy scikit-learn openai \
            langchain-chroma langchain-huggingface langchain-core langchain-ollama
```
> 💡 Consider creating a `requirements.txt` (see suggestions below) so this becomes a one-line install.

### 4. Download NLTK resources

This is handled automatically inside `Main.ipynb`, but can also be run manually:

```
import nltk
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
```

### 5. Run the app

Open and run all cells in `Main.ipynb` (Jupyter Notebook/Lab or VS Code). The Gradio app will launch in your browser, typically at:

```
http://127.0.0.1:7860
```

---

## 🚀 Usage

1. Launch `Main.ipynb` and run all cells.
2. Choose your mode: **Student**, **Professional**, or **Career Chat Assistant**.
3. **Student**: Fill in academic scores and lifestyle details → click **Get Career Recommendations**.
4. **Professional**: Upload a resume (PDF) or type your skills, pick a target job role → click **Analyze & Recommend** to see missing skills and recommended courses.
5. **Career Chat Assistant**: Ask free-form questions about skills, roles, or career paths.

---

## 🔮 Future Improvements

- Add a `requirements.txt` / `environment.yml` for reproducible installs.
- Containerize with Docker for easier deployment.
- Replace local Ollama dependency with a configurable LLM backend (OpenAI/Groq/local).
- Add unit tests for the recommendation and skill-extraction functions.
- Deploy as a hosted web app (Hugging Face Spaces / Render / Streamlit Cloud equivalent for Gradio).

---

## 👤 Author

**Pradunya Kale**

---

## 📄 License

This project currently has no license specified. Consider adding an [MIT License](https://choosealicense.com/licenses/mit/) if you'd like others to freely use/contribute to it.
