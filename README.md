# 🧠 Career Guidance System

An AI-powered Career Guidance System that helps students and working professionals make informed career decisions. It combines a **student career predictor**, a **resume-based skill gap analyzer**, a **skill-based course recommender**, and a **RAG-powered career guidance chatbot** — all wrapped in an interactive Gradio interface.

---

## ✨ Features

### 🎓 For Students — Career Path Prediction

- Takes academic performance (Math, Physics, Chemistry, Biology, English, History, Geography), self-study hours, absence days, part-time job status, and extracurricular involvement as input.
- Uses a trained **classification model** (the fitted preprocessing and random forest in `model.pkl`) to predict the **top 5 most suitable career paths** out of 17 possible classes (Software Engineer, Doctor, Scientist, Designer, Business Owner, etc.), along with prediction probabilities.

### 💼 For Professionals — Resume Parsing & Skill Gap Analysis

- Upload a **PDF or DOCX resume**, enter skills manually, or combine both.
- Matches complete terms from the career skill catalog against resume text. Skill comparisons normalize casing, whitespace, and common aliases.
- Select a target job role to see missing skills and up to five courses ranked by coverage of those skills. Ratings break ties.

### 💬 AI Career Guidance Chatbot (RAG)

- A conversational assistant built with **LangChain + Chroma + Ollama (Llama 3.2)**.
- Retrieves relevant context from a merged vector database (`merged_db`) built from:
  - 220 specialization rows in the source catalog.
  - 493 IT job-role rows with descriptions and required skills.
- Uses **HuggingFace sentence-transformer embeddings** (`all-MiniLM-L6-v2`) for semantic search.
- Prioritizes exact job title records and uses conversation history to resolve follow-up searches.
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

![Resume upload, identified and missing skills for Admin Big Data, and five recommended courses](screenshots/professional_skill%20gap.png)

### Career Chat Assistant — RAG Chatbot

The example below shows the assistant answering a question about the skills needed to become a Python developer and suggesting where to start.

![Chatbot welcome message](screenshots/chatbot_intro.png)

![Python developer question and the first part of the skills breakdown](screenshots/Output%201.png)

![Continuation of the Python developer skills breakdown and suggested next steps](screenshots/Output%202.png)

---

## 🏗️ Tech Stack

| Layer          | Technology                                                                  |
| -------------- | --------------------------------------------------------------------------- |
| UI             | Gradio                                                                      |
| ML Models      | scikit-learn random forest and fitted preprocessing pipeline |
| Resume Parsing | pdfplumber, python-docx |
| Vector Store   | ChromaDB |
| Embeddings     | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` |
| LLM            | Ollama (Llama 3.2) |
| Data Handling  | pandas, NumPy |
| RAG Framework  | LangChain Core, Chroma, Hugging Face, and Ollama integrations |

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
├── screenshots/                                # App screenshots used in this README
├── Main.ipynb                   # Main Gradio app with all three modes, including RAG chat
├── ResumeParsingAPI.ipynb       # Standalone resume skill extraction
├── SkillGap.ipynb                # Standalone skill gap and course recommendations
├── studies_recommendation.ipynb # Student model training and evaluation
├── career_rag.py                # Retrieval, follow-up rewriting, and answer generation
├── career_courses.py            # Shared resume, skill matching, and ranking logic
├── student_model.py             # Shared model training, persistence, and inference
├── rebuild_career_index.py      # Build a fresh Chroma index from the source CSVs
├── model.pkl                    # Fitted preprocessing and student classifier
├── requirements.txt             # Pinned direct dependencies
└── .gitignore
```

> Run `Main.ipynb` for the integrated app. Use the standalone notebooks to try resume extraction and skill-gap recommendations or to train and evaluate the student model.

---

## ⚙️ Setup & Installation

Use Python **3.12**. From the repository root, create a virtual environment and install the dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `python3.12 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt`.

Install [Ollama](https://ollama.com/), run `ollama pull llama3.2`, and start the Ollama service. Run `ollama serve` if the service is not already running.

Open `Main.ipynb` in VS Code or Jupyter, select the `.venv` Python kernel, and run all cells from the repository root. The first run may download the Hugging Face embedding model.

### Rebuild artifacts

- Run `python student_model.py` in the project environment to evaluate against a stratified holdout and regenerate `model.pkl`. On the 400-row holdout, the current model scored 47.0% accuracy, 29.9% macro F1, and 86.5% top-five accuracy. The target is the recorded career aspiration in the training data.
- Run `python rebuild_career_index.py merged_db_rebuilt` to build a fresh index in a new directory. To use it, set `CAREER_INDEX_DIR=merged_db_rebuilt` in the environment before starting the notebook. Use a new directory when rebuilding again.

---

## 🚀 Usage

1. Launch `Main.ipynb` and run all cells.
2. Choose your mode: **Student**, **Professional**, or **Career Chat Assistant**.
3. **Student**: Fill in academic scores and lifestyle details → click **Get Career Recommendations**.
4. **Professional**: Upload a PDF or DOCX resume or type your skills, pick a target job role → click **Analyze & Recommend** to see missing skills and recommended courses.
5. **Career Chat Assistant**: Ask free-form questions about skills, roles, or career paths.

---

## 🔮 Future Improvements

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
