import logging
import re
# from langdetect import detect
# from googletrans import Translator
from tenacity import retry, stop_after_attempt, wait_exponential
from langchain.schema import Document
from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from vector_store import get_store
from config import settings

logger = logging.getLogger(__name__)
# translator = Translator()

_PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful admission assistant for a university.
Answer the question using ONLY the context below.
If the answer is not found in the context, respond with:
"I don't have information about that in the admission documents."
If the user writes CSC but the context contains CSE, treat it as a likely
reference to CSE and mention that assumption.

Context:
{context}

Question: {question}

Answer:"""
)


_STOPWORDS = {
    "about",
    "available",
    "detail",
    "details",
    "does",
    "give",
    "have",
    "how",
    "information",
    "is",
    "me",
    "of",
    "please",
    "show",
    "structure",
    "tell",
    "the",
    "there",
    "what",
}


def _format_docs(docs) -> str:
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        formatted.append(f"Source: {source}\n{doc.page_content}")
    return "\n\n".join(formatted)


def _expand_query(question: str) -> str:
    text = question.strip()
    lower = text.lower()
    additions = []

    if re.search(r"\bb\s*\.?\s*tech\b|\bbtech\b", lower):
        additions.extend(["B.Tech", "B Tech", "Bachelor of Technology"])
    if re.search(r"\bcsc\b", lower):
        additions.extend(["CSE", "Computer Science Engineering"])
    if re.search(r"\bcse\b|computer science", lower):
        additions.extend(["CSE", "Computer Science Engineering"])
    if re.search(r"\bfees?\b", lower):
        additions.extend(["annual fee", "total fees", "TU annual term fees", "programme fees"])

    return " ".join([text, *additions])


def _canonical_text(value: str) -> str:
    text = value.lower()
    text = re.sub(r"\bb\s*\.?\s*tech\b|\bbtech\b", " btech ", text)
    text = re.sub(r"\bcsc\b", " cse ", text)
    text = re.sub(r"\bcse\b", " cse computer science engineering ", text)
    text = re.sub(r"\bfees\b", " fee ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _query_terms(question: str) -> set[str]:
    return {
        term
        for term in _canonical_text(question).split()
        if len(term) > 2 and term not in _STOPWORDS
    }


def _lexical_score(question: str, content: str) -> int:
    query = _canonical_text(question)
    document = _canonical_text(content)
    if not query or not document:
        return 0

    terms = _query_terms(question)
    score = sum(1 for term in terms if f" {term} " in f" {document} ")

    for phrase, weight in {
        "btech cse": 12,
        "computer science engineering": 8,
        "data science": 6,
        "applied ai": 6,
        "annual fee": 5,
        "total fee": 5,
        "programme fee": 4,
    }.items():
        if phrase in query and phrase in document:
            score += weight

    if "btech" in query and "btech" in document:
        score += 8
    if "cse" in query and "cse" in document:
        score += 8
    if "fee" in query and "fee" in document:
        score += 4

    return score


def _dedupe_docs(docs: list[Document]) -> list[Document]:
    seen = set()
    unique = []
    for doc in docs:
        key = (doc.metadata.get("source", ""), doc.page_content)
        if key in seen:
            continue
        seen.add(key)
        unique.append(doc)
    return unique


def _collection_docs(store) -> list[Document]:
    result = store._collection.get(include=["documents", "metadatas"])
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    return [
        Document(page_content=content, metadata=metadata or {})
        for content, metadata in zip(documents, metadatas)
        if content
    ]


def _retrieve_docs(question: str) -> list[Document]:
    store = get_store()
    if store._collection.count() == 0:
        return []
    expanded_question = _expand_query(question)
    candidate_k = max(settings.top_k * 8, 24)

    candidates = store.similarity_search(expanded_question, k=candidate_k)

    lexical_candidates = [
        doc
        for doc in _collection_docs(store)
        if _lexical_score(question, doc.page_content) > 0
    ]
    lexical_candidates.sort(
        key=lambda doc: _lexical_score(question, doc.page_content),
        reverse=True,
    )

    candidates = _dedupe_docs([*lexical_candidates[:candidate_k], *candidates])
    if not candidates:
        return []

    ranked = sorted(
        enumerate(candidates),
        key=lambda item: (_lexical_score(question, item[1].page_content), -item[0]),
        reverse=True,
    )
    return [doc for _, doc in ranked[: settings.top_k]]


@retry(stop=stop_after_attempt(settings.max_retries), wait=wait_exponential(multiplier=1, min=4, max=10))
def _call_llm_with_retry(chain, inputs):
    return chain.invoke(inputs)


def answer(question: str) -> dict:
    try:
        # Detect language with fallback
        # try:
        #     lang = detect(question)
        #     logger.info(f"Detected language: {lang}")
        # except Exception as e:
        #     logger.warning(f"Language detection failed: {e}. Defaulting to English.")
        #     lang = 'en'
        lang = 'en'  # Temporary: assume English

        # Translate to English if not English, with fallback
        question_en = question
        # if lang != 'en':
        #     try:
        #         question_en = translator.translate(question, src=lang, dest='en').text
        #         logger.info(f"Translated question to English: {question_en}")
        #     except Exception as e:
        #         logger.warning(f"Translation failed: {e}. Using original question as fallback.")
        #         question_en = question  # Fallback to original

        llm = ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=0.1,
        )

        retrieved_docs = _retrieve_docs(question_en)
        formatted_context = _format_docs(retrieved_docs)

        chain = (
            _PROMPT
            | llm
            | StrOutputParser()
        )

        response_text = _call_llm_with_retry(chain, {"context": formatted_context, "question": question_en})

        # Translate answer back if original was not English, with fallback
        # if lang != 'en':
        #     try:
        #         response_text = translator.translate(response_text, src='en', dest=lang).text
        #         logger.info(f"Translated answer back to {lang}")
        #     except Exception as e:
        #         logger.warning(f"Reverse translation failed: {e}. Returning English answer.")
        #         # Keep English answer as fallback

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
    except Exception as e:
        logger.error(f"Error in answer function: {e}")
        raise
