from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from vector_store import get_retriever
from config import settings

_PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful admission assistant for a university.
Answer the question using ONLY the context below.
If the answer is not found in the context, respond with:
"I don't have information about that in the admission documents."

Context:
{context}

Question: {question}

Answer:"""
)


def _format_docs(docs) -> str:
    return "\n\n".join(d.page_content for d in docs)


def answer(question: str) -> dict:
    retriever = get_retriever()
    llm = ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        temperature=0.1,
    )

    retrieved_docs = retriever.invoke(question)

    chain = (
        {"context": RunnablePassthrough() | (lambda _: _format_docs(retrieved_docs)),
         "question": RunnablePassthrough()}
        | _PROMPT
        | llm
        | StrOutputParser()
    )

    response_text = chain.invoke(question)

    sources = [
        {
            "excerpt": doc.page_content[:300],
            "source": doc.metadata.get("source", "unknown"),
        }
        for doc in retrieved_docs
    ]

    return {
        "question": question,
        "answer": response_text,
        "sources": sources,
        "model": settings.ollama_model,
    }
