from typing import Annotated,List
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_classic.schema import Document

class RAGState(TypedDict):
    question: str
    retrieved_docs: List[Document] = []
    answer: str = ""