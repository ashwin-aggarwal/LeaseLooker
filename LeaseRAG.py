"""
Lease RAG System - Hybrid Retrieval with FAISS + BM25
Implements semantic search (FAISS) and keyword search (BM25) for lease analysis.

The chat model and the embeddings come from the provider named in config.py:
  "ollama" - local models served by Ollama (default, free)
  "openai" - OpenAI API, with the user's own key
"""

import os
import unicodedata

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

from config import (
    PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_EMBEDDING_MODEL, OLLAMA_NUM_CTX,
    CHUNK_SIZE, CHUNK_OVERLAP, SEPARATORS, NUM_CHUNKS,
    BM25_WEIGHT, FAISS_WEIGHT, MODEL_NAME, EMBEDDING_MODEL, TEMPERATURE,
    PROMPT_TEMPLATE, MAX_RESPONSE_SENTENCES,
    DOCUMENT_TEMPLATE, DOCUMENT_SEPARATOR, DEBUG,
)

# "gemini" is kept from earlier local work; it is not offered in the app.
SUPPORTED_PROVIDERS = ("ollama", "openai", "gemini")


# ----------------------------------------------------------------------
# Helpers shared with the eval scripts. None of these call a model.
# ----------------------------------------------------------------------

def load_pages(pdf_path: str) -> list:
    """Load a PDF as one document per page, tagged with a 1-based page_number."""
    pages = PyPDFLoader(pdf_path).load()
    for page in pages:
        page.metadata["page_number"] = page.metadata.get("page", 0) + 1
    return pages


def load_chunks(pdf_path: str, chunk_size: int = None, chunk_overlap: int = None) -> list:
    """Load a PDF and split it into chunks. Each chunk keeps its page_number."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or CHUNK_SIZE,
        chunk_overlap=chunk_overlap or CHUNK_OVERLAP,
        separators=SEPARATORS,
        add_start_index=True,
    )
    return splitter.split_documents(load_pages(pdf_path))


def format_document(doc) -> str:
    """Render one chunk (or page) the way it appears inside the prompt."""
    return DOCUMENT_TEMPLATE.format(
        page_number=doc.metadata.get("page_number", "Unknown"),
        page_content=doc.page_content,
    )


def format_context(docs) -> str:
    """Render a list of chunks as the {context} block of the prompt."""
    return DOCUMENT_SEPARATOR.join(format_document(d) for d in docs)


def build_prompt_text(question: str, context: str) -> str:
    """The full prompt text sent to the model for a question and a context."""
    return PROMPT_TEMPLATE.format(
        max_sentences=MAX_RESPONSE_SENTENCES, context=context, input=question
    )


class LeaseRAG:
    """
    Hybrid RAG system for lease document analysis.
    Combines FAISS (semantic search) and BM25 (keyword search) for optimal retrieval.
    """

    def __init__(self, pdf_path: str, chunk_size: int = None, chunk_overlap: int = None,
                 provider: str = None, openai_api_key: str = None,
                 gemini_api_key: str = None, llm_provider: str = None):
        """
        Initialize the LeaseRAG system.

        Args:
            pdf_path: Path to the PDF lease document
            chunk_size: Size of text chunks (default from config)
            chunk_overlap: Overlap between chunks (default from config)
            provider: "ollama" or "openai" (default: PROVIDER from config)
            openai_api_key: OpenAI key for provider="openai". Falls back to the
                OPENAI_API_KEY environment variable.
            gemini_api_key: Google Gemini API key (only for provider="gemini")
            llm_provider: older name for `provider`, still accepted
        """
        self.pdf_path = pdf_path
        self.chunk_size = chunk_size or CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or CHUNK_OVERLAP
        self.provider = (provider or llm_provider or PROVIDER).lower()
        self.llm_provider = self.provider  # backwards-compatible alias
        self.openai_api_key = None
        if self.provider == "openai":
            self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        self.gemini_api_key = gemini_api_key
        self.chunks = None
        self.hybrid_retriever = None
        self.retriever_chain = None
        self.num_chunks = 0

        if self.provider not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unknown provider '{self.provider}'. Use 'ollama' or 'openai'."
            )
        if self.provider == "openai" and not self.openai_api_key:
            raise ValueError(
                "provider='openai' needs an OpenAI API key "
                "(pass openai_api_key or set OPENAI_API_KEY)"
            )
        if self.provider == "gemini" and not gemini_api_key:
            raise ValueError("Gemini API key required when provider='gemini'")

        # Initialize the system
        self._load_and_chunk_document()
        self._setup_retrievers()
        self._setup_chain()

    # ------------------------------------------------------------------
    # Provider-specific models
    # ------------------------------------------------------------------

    def _make_embeddings(self):
        if self.provider == "ollama":
            from langchain_ollama import OllamaEmbeddings
            return OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
        if self.provider == "openai":
            from langchain_openai import OpenAIEmbeddings
            return OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=self.openai_api_key)
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(
            model="models/embedding-001", google_api_key=self.gemini_api_key
        )

    def _make_llm(self):
        if self.provider == "ollama":
            from langchain_ollama import ChatOllama
            return ChatOllama(
                model=OLLAMA_MODEL,
                temperature=TEMPERATURE,
                base_url=OLLAMA_BASE_URL,
                num_ctx=OLLAMA_NUM_CTX,
            )
        if self.provider == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=MODEL_NAME, temperature=TEMPERATURE, api_key=self.openai_api_key
            )
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=TEMPERATURE,
            google_api_key=self.gemini_api_key,
        )

    @property
    def model_names(self) -> dict:
        """Names of the chat and embedding models in use."""
        if self.provider == "ollama":
            return {"llm": OLLAMA_MODEL, "embeddings": OLLAMA_EMBEDDING_MODEL}
        if self.provider == "openai":
            return {"llm": MODEL_NAME, "embeddings": EMBEDDING_MODEL}
        return {"llm": "gemini-1.5-flash", "embeddings": "models/embedding-001"}

    # ------------------------------------------------------------------
    # Pipeline setup
    # ------------------------------------------------------------------

    def _load_and_chunk_document(self):
        """Load PDF and split into chunks."""
        if DEBUG:
            print(f"Loading lease from: {self.pdf_path}")

        self.chunks = load_chunks(self.pdf_path, self.chunk_size, self.chunk_overlap)

        # Normalize Unicode characters to ASCII-safe equivalents so that
        # embedding APIs that serialize as ASCII don't fail on curly quotes,
        # em-dashes, and other common PDF artifacts.
        if self.provider == "gemini":
            for chunk in self.chunks:
                chunk.page_content = (
                    unicodedata.normalize("NFKD", chunk.page_content)
                    .encode("ascii", errors="ignore")
                    .decode("ascii")
                )

        self.num_chunks = len(self.chunks)

        if DEBUG:
            print(f"Created {self.num_chunks} chunks from the lease")

    def _setup_retrievers(self):
        """Setup both FAISS and BM25 retrievers, then combine them."""
        if DEBUG:
            print(f"Setting up hybrid retrieval system ({self.provider})...")

        # Semantic Search with FAISS
        vectorstore = FAISS.from_documents(self.chunks, self._make_embeddings())
        faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": NUM_CHUNKS})

        # Keyword Search with BM25
        bm25_retriever = BM25Retriever.from_documents(self.chunks)
        bm25_retriever.k = NUM_CHUNKS

        # Hybrid Ensemble Retriever. Each retriever returns NUM_CHUNKS chunks,
        # so the merged result holds at most 2 * NUM_CHUNKS.
        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, faiss_retriever],
            weights=[BM25_WEIGHT, FAISS_WEIGHT]
        )

        if DEBUG:
            print("Hybrid retrieval system ready!")

    def _setup_chain(self):
        """Setup the LLM chain for question answering."""
        prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE).partial(
            max_sentences=str(MAX_RESPONSE_SENTENCES)
        )

        # Each chunk is written into the context with its page number, so the
        # model can cite pages it was actually shown.
        document_chain = create_stuff_documents_chain(
            self._make_llm(),
            prompt,
            document_prompt=PromptTemplate.from_template(DOCUMENT_TEMPLATE),
            document_separator=DOCUMENT_SEPARATOR,
        )

        self.retriever_chain = create_retrieval_chain(self.hybrid_retriever, document_chain)

        if DEBUG:
            print("LLM chain ready!")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def query(self, question: str) -> dict:
        """
        Query the lease document.

        Args:
            question: The question to ask about the lease

        Returns:
            dict with 'answer', 'sources' and 'contexts' keys. 'contexts' holds
            each retrieved chunk exactly as it was shown to the model.
        """
        if not self.retriever_chain:
            raise ValueError("RAG system not initialized")

        response = self.retriever_chain.invoke({"input": question})
        docs = response.get('context', [])

        # Extract sources with page numbers (1-based, as printed in a PDF viewer)
        sources = []
        for doc in docs:
            sources.append({
                'content': doc.page_content,
                'page': doc.metadata.get('page_number', 'Unknown'),
                'source': doc.metadata.get('source', 'Unknown')
            })

        return {
            'answer': response['answer'],
            'sources': sources,
            'contexts': [format_document(doc) for doc in docs],
            'raw_response': response
        }

    def get_stats(self) -> dict:
        """Get statistics about the loaded document."""
        return {
            'num_chunks': self.num_chunks,
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
            'pdf_path': self.pdf_path,
            'provider': self.provider,
            **self.model_names,
        }


# Example usage and testing
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python LeaseRAG.py <pdf_path> [question]")
        sys.exit(1)

    pdf_path = sys.argv[1]

    print("=" * 60)
    print("Initializing Lease RAG System")
    print("=" * 60)

    rag = LeaseRAG(pdf_path)

    stats = rag.get_stats()
    print(f"\n📊 Document Stats:")
    print(f"  - Provider: {stats['provider']} ({stats['llm']}, {stats['embeddings']})")
    print(f"  - Chunks: {stats['num_chunks']}")
    print(f"  - Chunk size: {stats['chunk_size']}")
    print(f"  - Overlap: {stats['chunk_overlap']}")

    if len(sys.argv) > 2:
        question = " ".join(sys.argv[2:])
    else:
        question = "How much is the rent?"

    print(f"\n❓ Question: {question}")
    print("=" * 60)

    response = rag.query(question)

    print(f"\n💡 Answer:")
    print(f"{response['answer']}")

    print(f"\n📚 Sources ({len(response['sources'])}):")
    for i, source in enumerate(response['sources'], 1):
        print(f"\n  Source {i} (Page {source['page']}):")
        print(f"  {source['content'][:200]}...")
