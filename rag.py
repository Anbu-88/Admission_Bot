import logging
import re
# from langdetect import detect
# from googletrans import Translator
from tenacity import RetryError, retry, retry_if_exception, stop_after_attempt, wait_exponential
from huggingface_hub import InferenceClient
from huggingface_hub.utils import HfHubHTTPError
from langchain.schema import Document
from vector_store import get_store
from config import settings

logger = logging.getLogger(__name__)
# translator = Translator()

_PROMPT_TEMPLATE = """You are a helpful admission assistant for a university.
Answer the question using ONLY the context below.
If the answer is not found in the context, respond with:
"I don't have information about that in the admission documents."
If the user writes CSC but the context contains CSE, treat it as a likely
reference to CSE and mention that assumption.

Context:
{context}

Question: {question}

Answer:"""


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


def _build_prompt(context: str, question: str) -> str:
    safe_context = context.strip() or "No relevant context found in indexed documents."
    return _PROMPT_TEMPLATE.format(context=safe_context, question=question)


def _get_hf_client() -> InferenceClient:
    token = settings.hf_api_token.strip() or None
    base_url = settings.llm_base_url.strip()
    if base_url:
        return InferenceClient(model=base_url, token=token, timeout=settings.timeout)

    provider = settings.hf_provider.strip().lower()
    if provider and provider != "auto":
        return InferenceClient(
            model=settings.llm_model,
            provider=provider,
            token=token,
            timeout=settings.timeout,
        )
    return InferenceClient(model=settings.llm_model, token=token, timeout=settings.timeout)


def _extract_chat_text(response) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""

    first_choice = choices[0]
    message = getattr(first_choice, "message", None)
    if message is None and isinstance(first_choice, dict):
        message = first_choice.get("message")

    if isinstance(message, dict):
        return (message.get("content") or "").strip()

    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content.strip()
    if content is not None:
        return str(content).strip()
    return ""


def _is_retryable_exception(exc: Exception) -> bool:
    # Config errors and auth failures are permanent — never retry them.
    if isinstance(exc, (ValueError, RuntimeError, StopIteration)):
        return False
    if isinstance(exc, HfHubHTTPError):
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        return status_code in (429,) or (status_code is not None and status_code >= 500)
    return True


@retry(
    stop=stop_after_attempt(settings.max_retries),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception(_is_retryable_exception),
)
def _call_llm_with_retry(prompt: str) -> str:
    provider = settings.llm_provider.strip().lower()
    if provider != "huggingface":
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. "
            "Use 'huggingface' for cloud open-source inference."
        )

    client = _get_hf_client()
    try:
        # Prefer chat completion for modern Inference Providers routing.
        # Fall back to text-generation for older endpoint-style backends.
        try:
            chat_response = client.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=settings.llm_max_new_tokens,
                temperature=settings.llm_temperature,
            )
            chat_text = _extract_chat_text(chat_response)
            if chat_text:
                return chat_text
        except ValueError as exc:
            message = str(exc).lower()
            if "task 'conversational'" not in message:
                raise

        response = client.text_generation(
            prompt=prompt,
            max_new_tokens=settings.llm_max_new_tokens,
            temperature=settings.llm_temperature,
            do_sample=settings.llm_temperature > 0,
            return_full_text=False,
        )
    except HfHubHTTPError as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code in (401, 403):
            raise RuntimeError(
                "Hugging Face authentication failed. Set a valid HF_API_TOKEN."
            ) from exc
        if status_code == 404:
            raise RuntimeError(
                "Model or provider route not found. "
                f"Current setting: {settings.llm_base_url or settings.llm_model}. "
                "Try a conversational model like 'Qwen/Qwen2.5-7B-Instruct' "
                "or set HF_PROVIDER to a provider that supports your model."
            ) from exc
        raise
    except StopIteration as exc:
        raise RuntimeError(
            "The selected model/provider combination does not expose a compatible generation route. "
            "Try LLM_MODEL=Qwen/Qwen2.5-7B-Instruct."
        ) from exc
    except Exception as exc:
        if not settings.hf_api_token:
            raise RuntimeError(
                "Hugging Face inference call failed. Set HF_API_TOKEN for production usage."
            ) from exc
        raise
    return str(response).strip()


def answer(question: str) -> dict:
    try:
        # Language detection / translation disabled — assumes English input.
        # To re-enable: uncomment langdetect / googletrans blocks and restore
        # the lang variable and conditional translation calls.
        question_en = question

        retrieved_docs = _retrieve_docs(question_en)
        formatted_context = _format_docs(retrieved_docs)
        prompt = _build_prompt(formatted_context, question_en)
        response_text = _call_llm_with_retry(prompt)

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
            "model": settings.llm_model,
        }
    except RetryError as exc:
        last_exc = exc.last_attempt.exception()
        message = str(last_exc) if last_exc else "LLM request failed after retries."
        logger.error(f"Error in answer function after retries: {message}")
        raise RuntimeError(message) from last_exc
    except Exception as exc:
        logger.error(f"Error in answer function: {exc}")
        raise
