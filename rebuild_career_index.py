import argparse
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from career_rag import COLLECTION_NAME, EMBEDDING_MODEL


DATA_DIR = Path(__file__).parent / "data"


def career_documents():
    specializations = pd.read_csv(DATA_DIR / "large_skills_dataset.csv").fillna("")
    jobs = pd.read_csv(DATA_DIR / "encoded-IT_Job_Roles_Skills.csv").fillna("")
    documents = {}
    for title, skills in specializations[["Specialization", "Skills Required"]].itertuples(index=False, name=None):
        content = f"Specialization: {title}\nSkills Required: {skills}"
        documents[content] = {"source": "large_skills_dataset.csv", "title": title}
    columns = ["Job Title", "Job Description", "Skills", "Certifications"]
    for title, description, skills, certifications in jobs[columns].itertuples(index=False, name=None):
        content = (
            f"Job Title: {title}\nJob Description: {description}"
            f"\nSkills: {skills}\nCertifications: {certifications}"
        )
        documents[content] = {"source": "encoded-IT_Job_Roles_Skills.csv", "title": title}
    return [
        Document(
            id=str(uuid5(NAMESPACE_URL, f"career-guidance:{content}")),
            page_content=content,
            metadata=metadata,
        )
        for content, metadata in documents.items()
    ]


def build_index(destination):
    # A fresh directory avoids mixing records from different dataset revisions.
    destination.mkdir(parents=True, exist_ok=False)
    documents = career_documents()
    index = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(destination),
        embedding_function=HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL),
    )
    index.add_documents(documents)
    return len(documents)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a career index in a new directory.")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(f"Indexed {build_index(args.destination)} documents in {args.destination}.")
