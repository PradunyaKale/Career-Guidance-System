import re
import unicodedata
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd
import pdfplumber
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from pdfplumber.utils.exceptions import PdfminerException


DATA_DIR = Path(__file__).parent / "data"
SKILL_ALIASES = {
    "amazon web services": "aws",
    "google cloud platform": "gcp",
    "golang": "go",
    "microsoft azure": "azure",
    "python programming": "python",
    "r programming": "r",
    "structured query language": "sql",
}
CASE_SENSITIVE_TERMS = {"c": "C", "r": "R", "go": "Go"}


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def skill_key(skill):
    name = normalize_text(skill).casefold()
    return SKILL_ALIASES.get(name, name)


def parse_skills(text):
    return {
        skill_key(skill): skill.strip()
        for skill in re.split(r"[,;\n]", text) if skill.strip()
    }


def extract_resume_text(path):
    path = Path(path)
    try:
        if path.suffix.lower() == ".pdf":
            with pdfplumber.open(path) as pdf:
                return "\n".join(page.extract_text() or "" for page in pdf.pages)
        if path.suffix.lower() == ".docx":
            document = Document(path)
            paragraphs = [p.text for p in document.paragraphs]
            paragraphs.extend(
                cell.text for table in document.tables
                for row in table.rows for cell in row.cells
            )
            return "\n".join(paragraphs)
    except (OSError, BadZipFile, KeyError, SyntaxError,
            PackageNotFoundError, PdfminerException) as error:
        raise ValueError("Could not read the resume. Check that the file opens and is unlocked.") from error
    raise ValueError("Upload a PDF or DOCX resume.")


class CourseRecommender:
    def __init__(self, jobs_path=DATA_DIR / "IT_Job_Roles_Skills.csv",
                 courses_path=DATA_DIR / "coursera_course_dataset_v3.csv"):
        jobs = pd.read_csv(jobs_path, encoding="ISO-8859-1")
        courses = pd.read_csv(courses_path)

        self.roles = {}
        skill_names = {}
        for title, skills in jobs[["Job Title", "Skills"]].itertuples(index=False, name=None):
            self.roles.setdefault(title, {}).update(parse_skills(skills))
            for term in skills.split(","):
                term = normalize_text(term)
                if term:
                    skill_names.setdefault(term.casefold(), term)
        for alias, canonical in SKILL_ALIASES.items():
            skill_names.setdefault(alias, alias)
            skill_names.setdefault(canonical, canonical)

        alternatives = []
        for term in sorted(skill_names, key=lambda name: (-len(name), name)):
            exact = CASE_SENSITIVE_TERMS.get(term)
            alternatives.append(f"(?-i:{exact})" if exact else re.escape(term))
        self.skill_pattern = re.compile(
            r"(?<![\w+#])(?:" + "|".join(alternatives) + r")(?![\w+#])",
            re.IGNORECASE,
        )
        self.courses = [
            (title, rating, set(parse_skills(skills)))
            for title, rating, skills in courses[["Title", "Ratings", "Skills"]]
            .fillna({"Skills": "", "Ratings": 0})
            .itertuples(index=False, name=None)
        ]

    def resume_skills(self, text):
        return {
            skill_key(match.group()): match.group()
            for match in self.skill_pattern.finditer(normalize_text(text))
        }

    def recommend(self, skills_input, resume_file, job_role):
        if job_role not in self.roles:
            return "Please select a job role.", []

        user_skills = parse_skills(skills_input or "")
        if resume_file:
            try:
                user_skills.update(self.resume_skills(extract_resume_text(resume_file)))
            except ValueError as error:
                return str(error), []
        elif not user_skills:
            return "Please upload a resume or enter your skills.", []
        if not user_skills:
            return "No skills found. If the PDF is scanned, enter your skills manually.", []

        required = self.roles[job_role]
        missing = {skill: name for skill, name in required.items() if skill not in user_skills}
        ranked = []
        for title, rating, skills in self.courses:
            overlap = len(skills.intersection(missing))
            if overlap:
                ranked.append((title, rating, overlap))
        ranked.sort(key=lambda course: (-course[2], -course[1], course[0].casefold()))

        extracted = ", ".join(sorted(user_skills.values(), key=str.casefold))
        skill_gap = ", ".join(missing.values()) or "None"
        summary = f"### Identified skills\n{extracted}\n\n### Missing skills for {job_role}\n{skill_gap}"
        if not missing:
            summary += "\n\nYour skills cover the listed requirements for this role."
        elif not ranked:
            summary += "\n\nNo catalog courses matched the missing skills."
        return summary, [(title, rating) for title, rating, _ in ranked[:5]]
