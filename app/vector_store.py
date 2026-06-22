from __future__ import annotations

import os
from typing import List

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

from app.config import settings

embeddings = OpenAIEmbeddings(model=settings.openai_embedding_model, openai_api_key=settings.openai_api_key)


def add_documents(ids: list[str], docs: list[str], metadatas: list[dict]) -> None:
    documents = [
        Document(
            page_content=doc, 
            metadata={
                **metadata,
                "id": doc_id
                },
            ) 
            for doc_id, doc, metadata in zip(ids, docs, metadatas)]
    
    if(os.path.exists(settings.faiss_path)):
        vectorstore = FAISS.load_local(
            settings.faiss_path, 
            embeddings,
            allow_dangerous_deserialization=True)
        vectorstore.add_documents(documents)
    else:
        vectorstore = FAISS.from_documents(
            documents, 
            embeddings)
    
    vectorstore.save_local(settings.faiss_path)
    print(f"Saved FAISS index to {settings.faiss_path}")

def get_vectorstore() -> FAISS:
    if not os.path.exists(settings.faiss_path):
        return {"documents": [[]], "metadatas": [[]]}
    
    
    return FAISS.load_local(
        settings.faiss_path, 
        embeddings,
        allow_dangerous_deserialization=True)
    
    
def get_all_documents() -> List[Document]:
    vectorstore = get_vectorstore()
    return list(vectorstore.docstore._dict.values())  

def get_retriever(top_k: int = 5) -> EnsembleRetriever:
    vectorstore = get_vectorstore()
    faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    all_docs = get_all_documents()

    
    
    bm25_retriever = BM25Retriever.from_documents(all_docs)
    bm25_retriever.k = top_k
    hybrid_retriever = EnsembleRetriever(
        retrievers=[
            faiss_retriever, 
            bm25_retriever], 
            weights=[0.7, 0.3]
            )
    return hybrid_retriever

