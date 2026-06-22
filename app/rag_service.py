from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.config import settings
from app.vector_store import get_retriever

model = ChatOpenAI(
    model=settings.openai_chat_model,
    api_key=settings.openai_api_key,
    temperature=0.1,)

SYSTEM_PROMPT = """
You are a patient information assistant for a RAG demo using public Swedish Health Services content.
Rules:
- Answer only from the provided context.
- Do not diagnose, prescribe, triage, or give treatment advice.
- For urgent or emergency symptoms, tell the user to call 911 or contact a clinician immediately.
- If the context does not contain the answer, say you do not know based on the available Swedish public information.
- Include concise source URLs at the end.
""".strip()


RAG_PROMPT ="""
Context:
{context}

Question:
{question}

Answer using only the context above.
""".strip()

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("user", RAG_PROMPT),
    ]
)
chain = prompt | model | StrOutputParser()

def build_context(documents: list[Document]) -> tuple[str, list[str]]:
    blocks = []
    sources = []
    
    for doc in documents:
        source = doc.metadata.get("source")
        title = doc.metadata.get("title", "")

        if source:
            sources.append(source)

        blocks.append(
            f"Source: {source or 'unknown'}\n"
            f"Title: {title}\n"
            f"Content: {doc.page_content}\n"
        )
    unique_sources = list(dict.fromkeys(sources))
    return "\n\n---\n\n".join(blocks), unique_sources


def answer_question(question: str, top_k: int = 5) -> dict:
    retriever = get_retriever(top_k=top_k)
    documents = retriever.get_relevant_documents(question)
    context, sources = build_context(documents)

    answer = chain.invoke(
        {
            "context": context,
            "question": question,
        }
    )

    return {
        "answer": answer,
        "sources": sources,
    }
