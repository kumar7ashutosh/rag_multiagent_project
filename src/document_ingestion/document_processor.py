import re
from pathlib import Path
from typing import List,Union
from langchain_community.vectorstores import FAISS
from langchain_classic.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader,PyPDFLoader,TextLoader,WebBaseLoader,Docx2txtLoader
import fitz

URL_PATTERN = re.compile(r"https?://\S+")
class DocumentProcessor:
    def __init__(self,chunk_size:int=500,chunk_overlap:int=50):
        self.splitter=RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=chunk_overlap)
        
    def load_from_url(self,url:str)->List[Document]:
        return WebBaseLoader(url).load()
    
    def load_from_txt(self,file_path:Union[str,Path])->List[Document]:
        return TextLoader(str(file_path),encoding="utf-8").load()
    
    def load_from_docx(self, file_path: Union[str, Path]) -> List[Document]:
        return Docx2txtLoader(str(file_path)).load()
    
    def load_from_pdf(self,file_path:Union[str,Path])->List[Document]:
        docs=[]
        pdf=fitz.open(str(file_path))
        
        for page_num,page in enumerate(pdf):
            text=page.get_text()
            links=page.get_links()
            extracted_urls=[]
            for link in links:
                if "uri" in link:
                    extracted_urls.append(link["uri"])
            
            docs.append(Document(
                page_content=text,
                metadata={"source":str(file_path),"page":page_num,"urls":extracted_urls}
            ))
        return docs
    
    def load_documents(self,sources:str)->List[Document]:
        docs:List[Document]=[]
        
        for src in sources:
            if src.startswith(("http://","https://")):
                docs.extend(self.load_from_url(src))
                continue
            
            path=Path(src)
            
            if not path.exists():
                raise ValueError(f"Path does not exist: {src}")
            
            if path.is_dir():
                files=path.rglob("*")
            else:
                files = [path]
            for file in files:
                suffix=file.suffix.lower()
                
                if suffix==".pdf":
                    pdf_docs=self.load_from_pdf(file)
                    for doc in pdf_docs:
                        urls = doc.metadata.get("urls", [])

                        if not urls:
                            text = doc.page_content
                            urls = URL_PATTERN.findall(text)

                        for url in urls:
                            docs.extend(self.load_from_url(url))
                        docs.append(doc)
                elif suffix==".txt":
                    txt_docs=self.load_from_txt(file)
                    for doc in txt_docs:
                        text=doc.page_content
                        urls=URL_PATTERN.findall(text)
                        if urls:
                            for url in urls:
                                docs.extend(self.load_from_url(url))
                        docs.append(doc)
                elif suffix==".docx":
                    docx_docs = self.load_from_docx(file)

                    for doc in docx_docs:
                        text = doc.page_content
                        urls = URL_PATTERN.findall(text)

                        if urls:
                            for url in urls:
                                docs.extend(self.load_from_url(url))

                        docs.append(doc)
        return docs
                    
    def split_documents(self,documents:List[Document])->List[Document]:
        return self.splitter.split_documents(documents)
    
    def process(self,sources:List[str])->List[Document]:
        loaded_docs=self.load_documents(sources)
        return self.split_documents(loaded_docs)                
                        
# if __name__=="__main__":
#     processor=DocumentProcessor()
#     sources=["data"]
#     docs = processor.load_documents(sources)
#     print(f"-----{len(docs)} documents loaded")
#     print(f"-----{len(processor.split_documents(docs))}")
