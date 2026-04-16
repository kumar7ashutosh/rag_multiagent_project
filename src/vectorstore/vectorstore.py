from typing import List, Union
from langchain_classic.schema import Document
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

class VectorStore:
    def __init__(self):
        self.embedding=OpenAIEmbeddings(model="text-embedding-3-small")
        self.vectorstore=None
        self.retriever=None
    
    def create_vectorstore(self,documents:List[Document]):
        self.vectorstore=FAISS.from_documents(documents=documents,embedding=self.embedding)
        self.retriever=self.vectorstore.as_retriever()
        
    def get_retriever(self):
        if self.retriever is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore first.")
        return self.retriever
    
    def retrieve(self,query:str,k:int=4)->List[Document]:
        if self.retriever is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore first.")
        return self.retriever.invoke(query)        