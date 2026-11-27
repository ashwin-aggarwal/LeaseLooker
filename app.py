import streamlit as st
import os
from LeaseRAG import LeaseRAG
from config import PROVIDER, OLLAMA_MODEL, OLLAMA_EMBEDDING_MODEL, OLLAMA_BASE_URL
import tempfile

# Page configuration
st.set_page_config(
    page_title="LeaseLooker - AI Lease Analyzer",
    page_icon="📄",
    layout="wide"
)

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'pdf_processed' not in st.session_state:
    st.session_state.pdf_processed = False

# Header
st.title("🏠 LeaseLooker - AI Lease Analyzer")
st.subheader("Ask questions about your lease agreement")

# Sidebar for PDF upload
with st.sidebar:
    st.header("📁 Setup")
    
    # Provider selection. Ollama (local, free) is the default.
    provider_labels = {"ollama": "Ollama (local, free)", "openai": "OpenAI (your own key)"}
    provider = st.radio(
        "Model provider",
        options=list(provider_labels),
        index=0 if PROVIDER != "openai" else 1,
        format_func=provider_labels.get,
    )

    api_key = None
    if provider == "openai":
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            help="Your key is used for this session only and is not stored"
        )
    else:
        st.caption(
            f"Using {OLLAMA_MODEL} and {OLLAMA_EMBEDDING_MODEL} "
            f"from Ollama at {OLLAMA_BASE_URL}"
        )

    ready = provider == "ollama" or bool(api_key)

    # File uploader
    uploaded_file = st.file_uploader(
        "Upload Lease PDF",
        type=['pdf']
    )

    # Process PDF button
    if uploaded_file and ready:
        if st.button("🚀 Process Lease", use_container_width=True):
            with st.spinner("Processing your lease..."):
                tmp_path = None
                try:
                    # Save uploaded file to temporary location
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name

                    # Initialize RAG system
                    st.session_state.rag_system = LeaseRAG(
                        tmp_path, provider=provider, openai_api_key=api_key
                    )
                    st.session_state.pdf_processed = True

                    st.success("✅ Lease processed!")
                    st.info(f"📊 {st.session_state.rag_system.num_chunks} chunks created")

                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    if provider == "ollama":
                        st.caption(
                            "Check that Ollama is running and both models are pulled: "
                            f"`ollama pull {OLLAMA_MODEL}` and "
                            f"`ollama pull {OLLAMA_EMBEDDING_MODEL}`"
                        )
                    st.session_state.pdf_processed = False
                finally:
                    # Clean up temp file
                    if tmp_path and os.path.exists(tmp_path):
                        os.unlink(tmp_path)

    elif uploaded_file and not ready:
        st.warning("⚠️ Please enter your OpenAI API key")

    # Sample questions
    if st.session_state.pdf_processed:
        st.markdown("---")
        st.markdown("### 💡 Quick Questions")
        if st.button("How much is the rent?"):
            st.session_state.quick_question = "How much is the rent?"
        if st.button("What is the security deposit?"):
            st.session_state.quick_question = "What is the security deposit?"
        if st.button("Can I have pets?"):
            st.session_state.quick_question = "Can I have pets?"

# Main content area
if not st.session_state.pdf_processed:
    # Welcome screen
    st.info("""
    ### 👋 Welcome!
    
    1. Pick a model provider in the sidebar (Ollama runs locally and is free;
       OpenAI needs your own API key)
    2. Upload your lease PDF
    3. Click "Process Lease"
    4. Ask questions!
    """)

else:
    # Question input
    st.markdown("### 💬 Ask a Question")
    
    # Check for quick question
    default_q = ""
    if 'quick_question' in st.session_state:
        default_q = st.session_state.quick_question
        del st.session_state.quick_question
    
    user_question = st.text_input(
        "Type your question:",
        value=default_q,
        placeholder="e.g., How much is the rent?"
    )
    
    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        ask_button = st.button("🔍 Ask", use_container_width=True)
    
    if (ask_button or default_q) and user_question:
        with st.spinner("Searching your lease..."):
            try:
                # Get response
                response = st.session_state.rag_system.query(user_question)
                
                st.markdown("---")
                
                # BOX 1: ANSWER
                st.markdown("### 📝 Answer")
                answer_text = response['answer']
                st.info(answer_text)
                
                # BOX 2: SOURCES WITH PAGE NUMBERS
                st.markdown("### 📚 Sources")
                sources = response['sources']
                
                for i, source in enumerate(sources, 1):
                    with st.expander(f"Source {i} - Page {source['page']}", expanded=(i==1)):
                        st.text(source['content'])
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                
                with st.expander("Debug Info"):
                    st.code(str(e))

# Footer
st.markdown("---")
st.caption("Built with Streamlit • LangChain • FAISS • BM25 • Ollama")