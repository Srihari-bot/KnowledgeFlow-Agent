

'''🚀 Revolutionizing Document Workflows with AI! 📄🤖

Managing documents can be a hassle, but what if you could extract, summarize, and query any document with a single click?

I built KnowledgeFlow, an AI-powered Document Assistant that:
 ✅ Extracts text & tables from documents, even scanned ones with Tesseract OCR 📑
 ✅ Generates concise AI-driven summaries using Groq's LLaMA ✨ 
 ✅ Enables smart querying with RAG and FAISS vector stores 🔍 
 ✅ Highlights key terms for easy navigation 📊 
 ✅ Processes large documents efficiently with parallel computing ⚡

This project combines Groq API, NLP, Streamlit, and pytesseract to make document analysis faster, smarter, and more accessible.

I'd love your feedback! How do you see AI transforming document management? 💡 #AI #Streamlit #OCR #NLP #RAG'''





import logging
import streamlit as st
import fitz
import os
import json
import time
import hashlib
import pytesseract
from PIL import Image
import io
import re
import pdfplumber
from dotenv import load_dotenv
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import tiktoken
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from functools import lru_cache

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Set up page configuration
st.set_page_config(
    page_title="KnowledgeFlow Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment variables
load_dotenv()
groq_api_key = os.getenv('GROQ_API_KEY_2')

# Initialize embeddings with caching
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embeddings = get_embeddings()

# Configure Tesseract path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
tesseract_available = False
try:
    pytesseract.get_tesseract_version()
    tesseract_available = True
except pytesseract.TesseractNotFoundError:
    st.warning("Tesseract OCR not found. OCR functionality will be disabled.")

# Initialize Groq client with caching
@st.cache_resource
def get_groq_client():
    if not groq_api_key:
        st.error("GROQ_API_KEY not found. Please set it in the .env file.")
        return None
    try:
        client = Groq(api_key=groq_api_key)
        client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[{"role": "user", "content": "test"}],
            max_tokens=10
        )
        return client
    except Exception as e:
        st.error(f"Failed to initialize Groq client: {str(e)}")
        return None

client = get_groq_client()
if not client:
    st.stop()

# Agent state management
if "agent_state" not in st.session_state:
    st.session_state.agent_state = {
        "sub_questions": [],
        "tool_used": None,
        "intermediate_results": [],
        "final_answer": None
    }

def process_page(page, use_ocr=False, ocr_resolution=1.0, ocr_lang="eng"):
    """Process a single PDF page with parallel processing."""
    try:
        text = page.get_text()
        if use_ocr and tesseract_available and len(text.strip()) < 100:
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(ocr_resolution, ocr_resolution))
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                text = pytesseract.image_to_string(img, lang=ocr_lang)
            except Exception as e:
                logger.warning(f"OCR processing failed for page: {str(e)}")
                text = ""
        return text or ""
    except Exception as e:
        logger.error(f"Error processing page: {str(e)}")
        return ""

def load_pdf_from_bytes(pdf_bytes, use_ocr=False, ocr_resolution=1.0, max_pages=None, ocr_lang="eng"):
    """Extract text and tables from PDF with parallel processing."""
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        text = ""
        
        # Process pages in parallel
        with ThreadPoolExecutor(max_workers=min(os.cpu_count(), 4)) as executor:
            futures = []
            for i, page in enumerate(doc):
                if max_pages is not None and i >= max_pages:
                    break
                futures.append(executor.submit(process_page, page, use_ocr, ocr_resolution, ocr_lang))
            
            for future in as_completed(futures):
                result = future.result()
                if result:
                    text += result + "\n"
                else:
                    logger.warning("Empty result from page processing")
        
        # Process tables with pdfplumber
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            with ThreadPoolExecutor(max_workers=min(os.cpu_count(), 4)) as executor:
                futures = []
                for i, page in enumerate(pdf.pages):
                    if max_pages is not None and i >= max_pages:
                        break
                    futures.append(executor.submit(lambda p: p.extract_tables(), page))
                
                for future in as_completed(futures):
                    try:
                        tables = future.result()
                        if tables:  # Check if tables is not None or empty
                            for table in tables:
                                if table and isinstance(table, list):  # Ensure table is a valid list
                                    table_text = "\n".join(
                                        ["\t".join(str(cell) if cell is not None else "" for cell in row) 
                                         for row in table if row and isinstance(row, list)]
                                    )
                                    text += f"\n\n[Table]\n{table_text}\n"
                                else:
                                    logger.warning("Empty or invalid table encountered")
                    except Exception as e:
                        logger.error(f"Error processing table: {str(e)}")
        
        return text if text.strip() else "No content extracted from PDF."
    except Exception as e:
        logger.error(f"Error in load_pdf_from_bytes: {str(e)}")
        return ""

@lru_cache(maxsize=128)
def estimate_tokens(text):
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text, disallowed_special=()))
    except Exception:
        return len(text) // 4

def truncate_text(text, max_tokens=5000):
    if not text:
        return ""
    estimated_tokens = estimate_tokens(text)
    if estimated_tokens <= max_tokens:
        return text
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        tokens = encoding.encode(text, disallowed_special=())
        truncated_tokens = tokens[:max_tokens]
        return encoding.decode(truncated_tokens)
    except Exception:
        return text[:max_tokens * 4]

@st.cache_data(ttl=3600)
def summarize_pdf(pdf_text):
    max_input_tokens = 5000
    text = truncate_text(pdf_text, max_tokens=max_input_tokens)
    prompt = f"Summarize the provided content concisely and accurately in 100-200 words. Capture the main ideas, key points, and essential details while maintaining clarity and coherence. Use a neutral tone, avoiding unnecessary details or personal opinions.\n{text}"
    total_tokens = estimate_tokens(prompt)
    if total_tokens > 6000:
        st.error(f"Content too large ({total_tokens} tokens) to summarize.")
        return None
    retries = 2
    current_tokens = total_tokens
    current_text = text
    for attempt in range(retries):
        try:
            completion = client.chat.completions.create(
                model="llama3-8b-8192",
                messages=[
                    {"role": "system", "content": "You are a helpful chatbot."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,
                max_tokens=300,
                stream=False,
            )
            return completion.choices[0].message.content
        except Exception as e:
            if "rate_limit_exceeded" in str(e) and attempt < retries - 1:
                max_input_tokens = int(max_input_tokens * 0.9)
                current_text = truncate_text(current_text, max_tokens=max_input_tokens)
                prompt = f"Summarize this content in 100-200 words:\n{current_text}"
                current_tokens = estimate_tokens(prompt)
                st.warning(f"Token limit exceeded ({total_tokens} tokens). Retrying with {current_tokens} tokens...")
                time.sleep(2)
                continue
            st.error(f"Summary generation failed: {str(e)}")
            return None
    return None

def save_vector_store(vector_store, pdf_text, chunks, filename, index_path="faiss_index"):
    os.makedirs(f"{index_path}/{filename}", exist_ok=True)
    vector_store.save_local(f"{index_path}/{filename}")
    pdf_hash = hashlib.sha256(pdf_text.encode()).hexdigest()
    with ThreadPoolExecutor(max_workers=2) as executor:
        executor.submit(lambda: open(f"{index_path}/{filename}/pdf_hash.txt", "w").write(pdf_hash))
        executor.submit(lambda: json.dump({"pdf_text": pdf_text, "chunks": chunks}, 
                                        open(f"{index_path}/{filename}/pdf_data.json", "w")))

@st.cache_resource
def load_vector_store(filename, index_path="faiss_index"):
    if os.path.exists(f"{index_path}/{filename}"):
        try:
            with open(f"{index_path}/{filename}/pdf_data.json", "r") as f:
                pdf_data = json.load(f)
            pdf_text = pdf_data["pdf_text"]
            chunks = pdf_data["chunks"]
            with open(f"{index_path}/{filename}/pdf_hash.txt", "r") as f:
                saved_hash = f.read().strip()
            pdf_hash = hashlib.sha256(pdf_text.encode()).hexdigest()
            if pdf_hash != saved_hash:
                return None, None, None
            vector_store = FAISS.load_local(f"{index_path}/{filename}", embeddings, allow_dangerous_deserialization=True)
            return vector_store, pdf_text, chunks
        except FileNotFoundError:
            return None, None, None
    return None, None, None

def create_vector_store(text, filename):
    """Optimized vector store creation."""
    try:
        if not text or not text.strip():
            logger.error(f"No valid text to process for {filename}")
            raise ValueError("No valid text to process")
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
        chunks = text_splitter.split_text(text)
        if not chunks:
            logger.error(f"No chunks created for {filename}")
            raise ValueError("No chunks created from text")
        
        documents = [Document(page_content=chunk, metadata={"filename": filename}) for chunk in chunks]
        vector_store = FAISS.from_documents(documents, embeddings)
        save_vector_store(vector_store, text, chunks, filename)
        return vector_store, chunks
    except Exception as e:
        logger.error(f"Error in create_vector_store for {filename}: {str(e)}")
        raise

def decompose_query(question):
    """Decompose complex query into sub-questions."""
    prompt = f"""
    You are an intelligent agent. Break down the following question into simpler sub-questions to improve retrieval and response accuracy. Return a JSON list of sub-questions.
    Question: {question}
    """
    try:
        completion = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": "You are a helpful chatbot that decomposes questions into sub-questions."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=200,
            stream=False,
        )
        sub_questions = json.loads(completion.choices[0].message.content)
        return sub_questions if isinstance(sub_questions, list) else [question]
    except Exception:
        return [question]

def select_tool(question, pdf_data):
    """Determine the best tool to use for the query."""
    if not pdf_data:
        return "none"
    prompt = f"""
    You are an intelligent agent. Given the question and available tools (vector_search, summarization, none), choose the best tool.
    - Use 'vector_search' for specific information retrieval from documents.
    - Use 'summarization' for overview or general understanding of documents.
    - Use 'none' if the question is unrelated to documents or requires external knowledge.
    Question: {question}
    """
    try:
        completion = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": "You are a tool selection agent."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=50,
            stream=False,
        )
        tool = completion.choices[0].message.content.strip().lower()
        return tool if tool in ["vector_search", "summarization", "none"] else "vector_search"
    except Exception:
        return "vector_search"

@st.cache_data(ttl=300)
def get_groq_response(_pdf_chunks, question, selected_pdfs, tool="vector_search"):
    filtered_chunks = [chunk for chunk in _pdf_chunks if chunk.metadata["filename"] in selected_pdfs]
    if not filtered_chunks and tool == "vector_search":
        return "I can't find that in the selected documents—anything else I can help with?"
    max_chunks = len(filtered_chunks)
    current_chunks = filtered_chunks[:max_chunks]
    max_tokens = 5000
    context = "\n\n".join([doc.page_content for doc in current_chunks])
    context = truncate_text(context, max_tokens=max_tokens)
    if tool == "summarization":
        prompt = f"Summarize the following content in 100-200 words:\n{context}"
    else:
        prompt = f"""
        You are a helpful chatbot. Based on the provided context from selected documents, answer the question in detail.
        If the question cannot be answered, say: "I can't find that in the selected documents—anything else I can help with?"
        <context>
        {context}
        </context>
        Question: {question}
        """
    try:
        completion = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": "You are a helpful chatbot."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=1024,
            stream=False,
        )
        return completion.choices[0].message.content
    except Exception as e:
        st.error(f"Groq API error: {str(e)}")
        return None

def refine_response(response, question, pdf_chunks, selected_pdfs):
    """Refine the response by checking for completeness and re-ranking chunks if needed."""
    prompt = f"""
    You are an intelligent agent. Evaluate the response for completeness and relevance to the question. If incomplete, suggest a follow-up query to improve the response.
    Question: {question}
    Response: {response}
    Return a JSON object: {{"complete": bool, "follow_up_query": str or null}}
    """
    try:
        completion = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": "You are a response evaluation agent."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=200,
            stream=False,
        )
        evaluation = json.loads(completion.choices[0].message.content)
        if not evaluation.get("complete", True):
            follow_up_query = evaluation.get("follow_up_query")
            if follow_up_query:
                new_chunks = []
                for filename in selected_pdfs:
                    vector_store = st.session_state.pdf_data[filename]["vector_store"]
                    relevant_docs = vector_store.similarity_search(follow_up_query, k=3)
                    new_chunks.extend(relevant_docs)
                if new_chunks:
                    response = get_groq_response(new_chunks, follow_up_query, selected_pdfs)
                    return response
        return response
    except Exception:
        return response

def highlight_text(text, query):
    if not query:
        return text
    words = re.split(r'\s+', query.lower())
    highlighted = text
    for word in words:
        if len(word) > 2:
            highlighted = re.sub(
                rf'\b{re.escape(word)}\b',
                f'<mark style="background-color: #ffeb3b;">{word}</mark>',
                highlighted,
                flags=re.IGNORECASE
            )
    return highlighted

def format_chat_history():
    output = ""
    for idx, chat in enumerate(st.session_state.chat_history):
        output += f"Question {idx + 1}: {chat['question']}\n"
        output += f"Answer: {chat['answer']}\n"
        output += f"Tool Used: {chat.get('tool', 'N/A')}\n"
        output += f"Response time: {chat['response_time']:.2f} seconds\n"
        output += "-" * 50 + "\n"
    return output

# Streamlit UI
with st.container():
    st.markdown("<h1 style='text-align: center; color: #1E88E5;'>🤖 KnowledgeFlow Agent</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #666;'>Your AI-powered intelligent document assistant</p>", unsafe_allow_html=True)

# Sidebar
with st.sidebar.container():
    st.markdown("### 📂 Document Management")
    if st.button("🗑️ Clear All Data", use_container_width=True):
        import shutil
        if os.path.exists("faiss_index"):
            shutil.rmtree("faiss_index")
        st.session_state.pdf_data = {}
        st.session_state.chat_history = []
        st.session_state.agent_state = {
            "sub_questions": [],
            "tool_used": None,
            "intermediate_results": [],
            "final_answer": None
        }
        st.success("All data cleared successfully!")
    
    st.markdown("### ⚙️ OCR Settings")
    use_ocr = False
    ocr_resolution = 1.0
    max_pages = None
    ocr_lang = "eng"
    if tesseract_available:
        use_ocr = st.checkbox("Enable OCR for scanned PDFs", value=False)
        if use_ocr:
            ocr_resolution = st.slider("Resolution", 0.5, 2.0, 1.0, help="Higher resolution improves OCR accuracy but slows processing")
            max_pages = st.number_input("Max Pages (0 for all)", min_value=0, value=0)
            max_pages = None if max_pages == 0 else max_pages
    else:
        st.info("OCR unavailable: Tesseract not installed")
    
    st.markdown("### 📤 Upload PDFs")
    st.info("Large documents may require a higher API plan")
    uploaded_files = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True, key="pdf_uploader")

# Initialize session state
if "pdf_data" not in st.session_state:
    st.session_state.pdf_data = {}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Process uploaded PDFs
if uploaded_files:
    for uploaded_file in uploaded_files:
        filename = uploaded_file.name
        if filename not in st.session_state.pdf_data:
            pdf_bytes = uploaded_file.read()
            try:
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                if doc.page_count > 50:
                    st.warning(f"{filename} has {doc.page_count} pages. Consider splitting large documents.")
            except Exception as e:
                logger.error(f"Error opening PDF {filename}: {str(e)}")
                st.error(f"Error opening {filename}: {str(e)}")
                continue
            
            pdf_text = load_pdf_from_bytes(pdf_bytes, use_ocr=use_ocr, ocr_resolution=ocr_resolution, max_pages=max_pages, ocr_lang=ocr_lang)
            if not pdf_text or pdf_text == "No content extracted from PDF.":
                st.error(f"No content could be extracted from {filename}. It may be empty or corrupted.")
                continue
            
            try:
                vector_store, chunks = create_vector_store(pdf_text, filename)
                st.session_state.pdf_data[filename] = {
                    "text": pdf_text,
                    "vector_store": vector_store,
                    "chunks": chunks
                }
                st.sidebar.success(f"Loaded {filename}")
            except Exception as e:
                st.error(f"Error processing {filename}: {str(e)}")
                logger.error(f"Error processing {filename}: {str(e)}")

# Load existing vector stores
if not st.session_state.pdf_data:
    try:
        if os.path.exists("faiss_index"):
            for filename in os.listdir("faiss_index"):
                vector_store, pdf_text, chunks = load_vector_store(filename)
                if vector_store and vector_store.index.ntotal > 0:
                    st.session_state.pdf_data[filename] = {
                        "text": pdf_text,
                        "vector_store": vector_store,
                        "chunks": chunks
                    }
                    st.info(f"Loaded existing index for {filename}")
    except Exception as e:
        st.error(f"Error loading indexes: {str(e)}")

# Main content area
col1, col2 = st.columns([2, 1])

# Left column: Chat and document query
with col1:
    st.markdown("### 💬 Ask a Question")
    with st.form(key="question_form"):
        selected_pdfs = st.multiselect(
            "Select documents to query",
            list(st.session_state.pdf_data.keys()),
            default=list(st.session_state.pdf_data.keys()),
            help="Choose one or more documents to search"
        )
        question = st.text_input("Your question", placeholder="Ask about the selected documents...", key="question_input")
        submit_button = st.form_submit_button("Send")

    if submit_button and question and selected_pdfs:
        # Reset agent state
        st.session_state.agent_state = {
            "sub_questions": [],
            "tool_used": None,
            "intermediate_results": [],
            "final_answer": None
        }
        
        # Decompose query
        sub_questions = decompose_query(question)
        st.session_state.agent_state["sub_questions"] = sub_questions
        
        # Select tool
        tool = select_tool(question, st.session_state.pdf_data)
        st.session_state.agent_state["tool_used"] = tool
        
        all_chunks = []
        if tool == "vector_search":
            for sub_question in sub_questions:
                for filename in selected_pdfs:
                    if filename in st.session_state.pdf_data:
                        vector_store = st.session_state.pdf_data[filename]["vector_store"]
                        relevant_docs = vector_store.similarity_search(sub_question, k=3)
                        all_chunks.extend(relevant_docs)
        
        if all_chunks or tool == "summarization":
            with st.spinner("Generating response..."):
                start = time.process_time()
                response = get_groq_response(all_chunks, question, selected_pdfs, tool=tool)
                if response:
                    # Refine response
                    final_response = refine_response(response, question, all_chunks, selected_pdfs)
                    response_time = time.process_time() - start
                    st.session_state.agent_state["final_answer"] = final_response
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": final_response,
                        "tool": tool,
                        "response_time": response_time
                    })
                    st.markdown(f"**Answer:** {final_response}")
                else:
                    st.warning("Failed to generate response.")
        else:
            st.warning("No content available for selected documents!")
    elif submit_button:
        st.warning("Please upload and select at least one PDF!")

    # Chat history
    if st.session_state.chat_history:
        st.markdown("### 🕒 Chat History")
        with st.expander("View conversation history", expanded=True):
            for idx, chat in enumerate(reversed(st.session_state.chat_history)):
                st.markdown(f"**Q{idx + 1}:** {chat['question']}")
                st.markdown(f"**Answer:** {chat['answer']}")
                st.markdown(f"**Tool Used:** {chat['tool']}")
                st.markdown(f"**Time:** {chat['response_time']:.2f} seconds")
                st.divider()

# Right column: Document summary and content viewer
with col2:
    if st.session_state.pdf_data:
        st.markdown("### 📜 Document Summary")
        selected_pdf_for_summary = st.selectbox(
            "Select document",
            list(st.session_state.pdf_data.keys()),
            key="summary_select"
        )
        if st.button("Generate Summary", use_container_width=True):
            with st.spinner("Summarizing..."):
                summary = summarize_pdf(st.session_state.pdf_data[selected_pdf_for_summary]["text"])
                if summary:
                    st.markdown(summary)

        st.markdown("### 📄 View Document")
        with st.expander("Document content", expanded=False):
            selected_pdf = st.selectbox(
                "Select document to view",
                list(st.session_state.pdf_data.keys()),
                key="view_select"
            )
            pdf_text = st.session_state.pdf_data[selected_pdf]["text"]
            page_size = 10000
            total_chars = len(pdf_text)
            total_pages = (total_chars + page_size - 1) // page_size
            page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
            start = (page - 1) * page_size
            end = min(start + page_size, total_chars)
            highlighted_text = highlight_text(pdf_text[start:end], question)
            st.markdown(highlighted_text, unsafe_allow_html=True)
    else:
        st.info("Upload a PDF to view summaries and content")

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: #666;'>🚀 Built by Srihari | Powered by xAI</p>", unsafe_allow_html=True)






# import streamlit as st
# import fitz
# import os
# import json
# import time
# import hashlib
# import pytesseract
# from PIL import Image
# import io
# import re
# import pdfplumber
# from dotenv import load_dotenv
# from groq import Groq
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS
# from langchain_core.documents import Document
# import tiktoken
# from concurrent.futures import ThreadPoolExecutor, as_completed
# import numpy as np
# from functools import lru_cache

# # Set up page configuration with a clean, modern theme
# st.set_page_config(
#     page_title="KnowledgeFlow",
#     page_icon="📚",
#     layout="wide",
#     initial_sidebar_state="expanded"
# )

# # Load environment variables
# load_dotenv()
# groq_api_key = os.getenv('GROQ_API_KEY_2')

# # Initialize embeddings with caching
# @st.cache_resource
# def get_embeddings():
#     return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# embeddings = get_embeddings()

# # Configure Tesseract path
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# # Check if Tesseract is available
# tesseract_available = False
# try:
#     pytesseract.get_tesseract_version()
#     tesseract_available = True
# except pytesseract.TesseractNotFoundError:
#     st.warning("Tesseract OCR not found. OCR functionality will be disabled.")

# # Initialize Groq client with caching
# @st.cache_resource
# def get_groq_client():
#     if not groq_api_key:
#         st.error("GROQ_API_KEY not found. Please set it in the .env file.")
#         return None
#     try:
#         client = Groq(api_key=groq_api_key)
#         client.chat.completions.create(
#             model="llama3-8b-8192",
#             messages=[{"role": "user", "content": "test"}],
#             max_tokens=10
#         )
#         return client
#     except Exception as e:
#         st.error(f"Failed to initialize Groq client: {str(e)}")
#         return None

# client = get_groq_client()
# if not client:
#     st.stop()

# def process_page(page, use_ocr=False, ocr_resolution=1.0, ocr_lang="eng"):
#     """Process a single PDF page with parallel processing."""
#     text = page.get_text()
    
#     if use_ocr and tesseract_available and len(text.strip()) < 100:
#         try:
#             pix = page.get_pixmap(matrix=fitz.Matrix(ocr_resolution, ocr_resolution))
#             img = Image.open(io.BytesIO(pix.tobytes("png")))
#             text = pytesseract.image_to_string(img, lang=ocr_lang)
#         except Exception:
#             pass
    
#     return text

# def load_pdf_from_bytes(pdf_bytes, use_ocr=False, ocr_resolution=1.0, max_pages=None, ocr_lang="eng"):
#     """Extract text and tables from PDF with parallel processing."""
#     doc = fitz.open(stream=pdf_bytes, filetype="pdf")
#     text = ""
    
#     with ThreadPoolExecutor(max_workers=min(os.cpu_count(), 4)) as executor:
#         futures = []
#         for i, page in enumerate(doc):
#             if max_pages is not None and i >= max_pages:
#                 break
#             futures.append(executor.submit(process_page, page, use_ocr, ocr_resolution, ocr_lang))
        
#         for future in as_completed(futures):
#             text += future.result() or ""
    
#     with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
#         with ThreadPoolExecutor(max_workers=min(os.cpu_count(), 4)) as executor:
#             futures = []
#             for i, page in enumerate(pdf.pages):
#                 if max_pages is not None and i >= max_pages:
#                     break
#                 futures.append(executor.submit(lambda p: p.extract_tables(), page))
            
#             for future in as_completed(futures):
#                 tables = future.result()
#                 for table in tables:
#                     if table:
#                         table_text = "\n".join(
#                             ["\t".join(str(cell) if cell is not None else "" for cell in row) for row in table if row]
#                         )
#                         text += f"\n\n[Table]\n{table_text}\n"
    
#     return text

# @lru_cache(maxsize=128)
# def estimate_tokens(text):
#     """Cached token estimation."""
#     try:
#         encoding = tiktoken.get_encoding("cl100k_base")
#         return len(encoding.encode(text, disallowed_special=()))
#     except Exception:
#         return len(text) // 4

# def truncate_text(text, max_tokens=5000):
#     """Optimized text truncation to exact token count."""
#     if not text:
#         return ""
#     estimated_tokens = estimate_tokens(text)
#     if estimated_tokens <= max_tokens:
#         return text
    
#     try:
#         encoding = tiktoken.get_encoding("cl100k_base")
#         tokens = encoding.encode(text, disallowed_special=())
#         truncated_tokens = tokens[:max_tokens]
#         return encoding.decode(truncated_tokens)
#     except Exception:
#         return text[:max_tokens * 4]

# @st.cache_data(ttl=3600)
# def summarize_pdf(pdf_text):
#     """Cached PDF summarization with retry mechanism."""
#     max_input_tokens = 5000
#     text = truncate_text(pdf_text, max_tokens=max_input_tokens)
    
#     prompt = f"Summarize the provided content concisely and accurately. Capture the main ideas, key points, and essential details while maintaining clarity and coherence. Use a neutral tone, avoiding unnecessary details or personal opinions. Ensure the summary is well-structured, with a logical flow that reflects the original content's intent and purpose.\n{text}"
    
#     total_tokens = estimate_tokens(prompt)
#     if total_tokens > 6000:
#         st.error(f"Content too large ({total_tokens} tokens) to summarize. Try a smaller document or contact support to upgrade your API plan.")
#         return None
    
#     retries = 2
#     current_tokens = total_tokens
#     current_text = text
    
#     for attempt in range(retries):
#         try:
#             completion = client.chat.completions.create(
#                 model="llama3-8b-8192",
#                 messages=[
#                     {"role": "system", "content": "You are a helpful chatbot."},
#                     {"role": "user", "content": prompt}
#                 ],
#                 temperature=0.5,
#                 max_tokens=300,
#                 stream=False,
#             )
#             return completion.choices[0].message.content
#         except Exception as e:
#             if "rate_limit_exceeded" in str(e) and attempt < retries - 1:
#                 max_input_tokens = int(max_input_tokens * 0.9)
#                 current_text = truncate_text(current_text, max_tokens=max_input_tokens)
#                 prompt = f"Summarize this content in 100-200 words:\n{current_text}"
#                 current_tokens = estimate_tokens(prompt)
#                 st.warning(f"Token limit exceeded ({total_tokens} tokens). Retrying with {current_tokens} tokens...")
#                 time.sleep(2)
#                 continue
#             st.error(f"Summary generation failed: {str(e)}")
#             return None
    
#     return None

# def save_vector_store(vector_store, pdf_text, chunks, filename, index_path="faiss_index"):
#     """Optimized vector store saving."""
#     os.makedirs(f"{index_path}/{filename}", exist_ok=True)
#     vector_store.save_local(f"{index_path}/{filename}")
#     pdf_hash = hashlib.sha256(pdf_text.encode()).hexdigest()
    
#     with ThreadPoolExecutor(max_workers=2) as executor:
#         executor.submit(lambda: open(f"{index_path}/{filename}/pdf_hash.txt", "w").write(pdf_hash))
#         executor.submit(lambda: json.dump({"pdf_text": pdf_text, "chunks": chunks}, 
#                                         open(f"{index_path}/{filename}/pdf_data.json", "w")))

# @st.cache_resource
# def load_vector_store(filename, index_path="faiss_index"):
#     """Cached vector store loading."""
#     if os.path.exists(f"{index_path}/{filename}"):
#         try:
#             with open(f"{index_path}/{filename}/pdf_data.json", "r") as f:
#                 pdf_data = json.load(f)
#             pdf_text = pdf_data["pdf_text"]
#             chunks = pdf_data["chunks"]
#             with open(f"{index_path}/{filename}/pdf_hash.txt", "r") as f:
#                 saved_hash = f.read().strip()
#             pdf_hash = hashlib.sha256(pdf_text.encode()).hexdigest()
#             if pdf_hash != saved_hash:
#                 return None, None, None
#             vector_store = FAISS.load_local(f"{index_path}/{filename}", embeddings, allow_dangerous_deserialization=True)
#             return vector_store, pdf_text, chunks
#         except FileNotFoundError:
#             return None, None, None
#     return None, None, None

# def create_vector_store(text, filename):
#     """Optimized vector store creation."""
#     text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
#     chunks = text_splitter.split_text(text)
#     documents = [Document(page_content=chunk, metadata={"filename": filename}) for chunk in chunks]
#     vector_store = FAISS.from_documents(documents, embeddings)
#     save_vector_store(vector_store, text, chunks, filename)
#     return vector_store, chunks

# @st.cache_data(ttl=300)
# def get_groq_response(_pdf_chunks, question, selected_pdfs):
#     """Cached response generation."""
#     filtered_chunks = [chunk for chunk in _pdf_chunks if chunk.metadata["filename"] in selected_pdfs]
#     if not filtered_chunks:
#         return None
    
#     max_chunks = len(filtered_chunks)
#     current_chunks = filtered_chunks[:max_chunks]
#     max_tokens = 5000

#     context = "\n\n".join([doc.page_content for doc in current_chunks])
#     context = truncate_text(context, max_tokens=max_tokens)
#     prompt = f"""
#     You are a helpful chatbot. Based on the provided context from selected documents, answer the question in detail.
#     If the question cannot be answered, say: "I can't find that in the selected documents—anything else I can help with?"
#     <context>
#     {context}
#     </context>
#     Question: {question}
#     """
    
#     try:
#         completion = client.chat.completions.create(
#             model="llama3-8b-8192",
#             messages=[
#                 {"role": "system", "content": "You are a helpful chatbot."},
#                 {"role": "user", "content": prompt}
#             ],
#             temperature=0.7,
#             max_tokens=1024,
#             stream=False,
#         )
#         return completion.choices[0].message.content
#     except Exception as e:
#         st.error(f"Groq API error: {str(e)}")
#         return None

# def highlight_text(text, query):
#     """Highlight query words in text using markdown."""
#     if not query:
#         return text
#     words = re.split(r'\s+', query.lower())
#     highlighted = text
#     for word in words:
#         if len(word) > 2:
#             highlighted = re.sub(
#                 rf'\b{re.escape(word)}\b',
#                 f'<mark style="background-color: #ffeb3b;">{word}</mark>',
#                 highlighted,
#                 flags=re.IGNORECASE
#             )
#     return highlighted

# def format_chat_history():
#     """Format chat history as a string."""
#     output = ""
#     for idx, chat in enumerate(st.session_state.chat_history):
#         output += f"Question {idx + 1}: {chat['question']}\n"
#         output += f"Answer: {chat['answer']}\n"
#         output += f"Response time: {chat['response_time']:.2f} seconds\n"
#         output += "-" * 50 + "\n"
#     return output

# # Streamlit UI - Simplified and Modern Design
# with st.container():
#     st.markdown("<h1 style='text-align: center; color: #1E88E5;'>📚 KnowledgeFlow</h1>", unsafe_allow_html=True)
#     st.markdown("<p style='text-align: center; color: #666;'>Your AI-powered document assistant</p>", unsafe_allow_html=True)

# # Sidebar for document management and settings
# with st.sidebar.container():
#     st.markdown("### 📂 Document Management")
    
#     # Clear FAISS index button
#     if st.button("🗑️ Clear All Data", use_container_width=True):
#         import shutil
#         if os.path.exists("faiss_index"):
#             shutil.rmtree("faiss_index")
#         st.session_state.pdf_data = {}
#         st.session_state.chat_history = []
#         st.success("All data cleared successfully!")

#     # OCR settings
#     st.markdown("### ⚙️ OCR Settings")
#     use_ocr = False
#     ocr_resolution = 1.0
#     max_pages = None
#     ocr_lang = "eng"
#     if tesseract_available:
#         use_ocr = st.checkbox("Enable OCR for scanned PDFs", value=False)
#         if use_ocr:
#             ocr_resolution = st.slider("Resolution", 0.5, 2.0, 1.0, help="Higher resolution improves OCR accuracy but slows processing")
#             max_pages = st.number_input("Max Pages (0 for all)", min_value=0, value=0)
#             max_pages = None if max_pages == 0 else max_pages
#     else:
#         st.info("OCR unavailable: Tesseract not installed")

#     # PDF uploader
#     st.markdown("### 📤 Upload PDFs")
#     st.info("Large documents may require a higher API plan")
#     uploaded_files = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True, key="pdf_uploader")

# # Initialize session state
# if "pdf_data" not in st.session_state:
#     st.session_state.pdf_data = {}
# if "chat_history" not in st.session_state:
#     st.session_state.chat_history = []

# # Process uploaded PDFs
# if uploaded_files:
#     for uploaded_file in uploaded_files:
#         filename = uploaded_file.name
#         if filename not in st.session_state.pdf_data:
#             pdf_bytes = uploaded_file.read()
#             try:
#                 doc = fitz.open(stream=pdf_bytes, filetype="pdf")
#                 if doc.page_count > 50:
#                     st.warning(f"{filename} has {doc.page_count} pages. Consider splitting large documents.")
#             except Exception:
#                 pass
#             pdf_text = load_pdf_from_bytes(pdf_bytes, use_ocr=use_ocr, ocr_resolution=ocr_resolution, max_pages=max_pages, ocr_lang=ocr_lang)
#             try:
#                 vector_store, chunks = create_vector_store(pdf_text, filename)
#                 st.session_state.pdf_data[filename] = {
#                     "text": pdf_text,
#                     "vector_store": vector_store,
#                     "chunks": chunks
#                 }
#                 st.sidebar.success(f"Loaded {filename}")
#             except Exception as e:
#                 st.error(f"Error processing {filename}: {str(e)}")

# # Load existing vector stores
# if not st.session_state.pdf_data:
#     try:
#         if os.path.exists("faiss_index"):
#             for filename in os.listdir("faiss_index"):
#                 vector_store, pdf_text, chunks = load_vector_store(filename)
#                 if vector_store and vector_store.index.ntotal > 0:
#                     st.session_state.pdf_data[filename] = {
#                         "text": pdf_text,
#                         "vector_store": vector_store,
#                         "chunks": chunks
#                     }
#                     st.info(f"Loaded existing index for {filename}")
#     except Exception as e:
#         st.error(f"Error loading indexes: {str(e)}")

# # Main content area with two columns
# col1, col2 = st.columns([2, 1])

# # Left column: Chat and document query
# with col1:
#     st.markdown("### 💬 Ask a Question")
#     with st.form(key="question_form"):
#         selected_pdfs = st.multiselect(
#             "Select documents to query",
#             list(st.session_state.pdf_data.keys()),
#             default=list(st.session_state.pdf_data.keys()),
#             help="Choose one or more documents to search"
#         )
#         question = st.text_input("Your question", placeholder="Ask about the selected documents...", key="question_input")
#         submit_button = st.form_submit_button("Send")

#     if submit_button and question and selected_pdfs:
#         all_chunks = []
#         for filename in selected_pdfs:
#             if filename in st.session_state.pdf_data:
#                 vector_store = st.session_state.pdf_data[filename]["vector_store"]
#                 relevant_docs = vector_store.similarity_search(question, k=3)
#                 all_chunks.extend(relevant_docs)
#         if all_chunks:
#             with st.spinner("Generating response..."):
#                 start = time.process_time()
#                 response = get_groq_response(all_chunks, question, selected_pdfs)
#                 response_time = time.process_time() - start
#                 if response:
#                     st.session_state.chat_history.append({
#                         "question": question,
#                         "answer": response,
#                         "response_time": response_time
#                     })
#         else:
#             st.warning("No content available for selected documents!")
#     elif submit_button:
#         st.warning("Please upload and select at least one PDF!")

#     # Chat history
#     if st.session_state.chat_history:
#         st.markdown("### 🕒 Chat History")
#         with st.expander("View conversation history", expanded=True):
#             for idx, chat in enumerate(st.session_state.chat_history):
#                 st.markdown(f"**Q{idx + 1}:** {chat['question']}")
#                 st.markdown(f"**Answer:** {chat['answer']}")
#                 st.markdown(f"**Time:** {chat['response_time']:.2f} seconds")
#                 st.divider()

# # Right column: Document summary and content viewer
# with col2:
#     if st.session_state.pdf_data:
#         st.markdown("### 📜 Document Summary")
#         selected_pdf_for_summary = st.selectbox(
#             "Select document",
#             list(st.session_state.pdf_data.keys()),
#             key="summary_select"
#         )
#         if st.button("Generate Summary", use_container_width=True):
#             with st.spinner("Summarizing..."):
#                 summary = summarize_pdf(st.session_state.pdf_data[selected_pdf_for_summary]["text"])
#                 if summary:
#                     st.markdown(summary)

#         st.markdown("### 📄 View Document")
#         with st.expander("Document content", expanded=False):
#             selected_pdf = st.selectbox(
#                 "Select document to view",
#                 list(st.session_state.pdf_data.keys()),
#                 key="view_select"
#             )
#             pdf_text = st.session_state.pdf_data[selected_pdf]["text"]
#             page_size = 10000
#             total_chars = len(pdf_text)
#             total_pages = (total_chars + page_size - 1) // page_size
#             page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
#             start = (page - 1) * page_size
#             end = min(start + page_size, total_chars)
#             highlighted_text = highlight_text(pdf_text[start:end], question)
#             st.markdown(highlighted_text, unsafe_allow_html=True)
#     else:
#         st.info("Upload a PDF to view summaries and content")

# # Footer
# st.markdown("---")
# st.markdown("<p style='text-align: center; color: #666;'>🚀 Built by Srihari</p>", unsafe_allow_html=True)


