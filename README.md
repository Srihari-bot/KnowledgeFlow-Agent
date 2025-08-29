# 🤖 KnowledgeFlow Agent

**Revolutionizing Document Workflows with AI!** 📄🤖

KnowledgeFlow is an AI-powered Document Assistant that transforms how you interact with documents. Extract, summarize, and query any document with intelligent AI capabilities.

![KnowledgeFlow](https://img.shields.io/badge/AI-Powered-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)

## ✨ Features

- ✅ **Smart Text Extraction**: Extract text & tables from documents, including scanned ones with Tesseract OCR 📑
- ✅ **AI-Driven Summaries**: Generate concise summaries using Groq's LLaMA models ✨ 
- ✅ **Intelligent Querying**: Enable smart document search with RAG and FAISS vector stores 🔍 
- ✅ **Text Highlighting**: Highlight key terms for easy navigation 📊 
- ✅ **Parallel Processing**: Process large documents efficiently with multi-threading ⚡
- ✅ **Multi-Document Support**: Query across multiple documents simultaneously
- ✅ **Conversation History**: Keep track of your document interactions
- ✅ **OCR Support**: Handle scanned PDFs with configurable OCR settings

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Tesseract OCR (optional, for scanned PDFs)
- Groq API key

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd Linkedin
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Install Tesseract OCR** (Optional - for scanned PDFs)
   - **Windows**: Download from [GitHub Tesseract releases](https://github.com/UB-Mannheim/tesseract/wiki)
   - **macOS**: `brew install tesseract`
   - **Linux**: `sudo apt-get install tesseract-ocr`

4. **Set up environment variables**
```bash
# Create .env file in project root
echo "GROQ_API_KEY_2=your_groq_api_key_here" > .env
```

5. **Run the application**
```bash
streamlit run Rag.py
```

The application will open in your default web browser at `http://localhost:8501`

## 🔧 Configuration

### Environment Variables

Create a `.env` file in the project root with the following variables:

```env
# Required
GROQ_API_KEY_2=your_groq_api_key_here

# Optional OCR settings (if using Tesseract)
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe  # Windows path
```

### OCR Configuration

The application automatically detects Tesseract installation. Configure OCR settings in the sidebar:

- **Enable OCR**: For processing scanned PDFs
- **Resolution**: Higher values improve accuracy but slow processing (0.5-2.0)
- **Max Pages**: Limit processing for large documents
- **Language**: Default is English ("eng")

## 💡 How to Use - Step by Step Guide

### Step 1: Initial Setup & Launch 🚀
1. **Start the Application**
   ```bash
   streamlit run Rag.py
   ```
2. **Access the Interface**: Open `http://localhost:8501` in your browser
3. **Check API Connection**: Ensure Groq API key is configured (application will show error if not)

### Step 2: Configure OCR Settings (Optional) ⚙️
**In the Sidebar - OCR Settings Section:**
1. **Enable OCR**: Check "Enable OCR for scanned PDFs" if you have scanned documents
2. **Adjust Resolution**: Set slider between 0.5-2.0 (higher = better accuracy, slower processing)
3. **Set Page Limit**: Enter max pages to process (0 = all pages)
4. **Language**: Default is English ("eng") - can be customized in code

### Step 3: Upload Your Documents 📤
**In the Sidebar - Upload PDFs Section:**
1. **Click "Choose PDF files"** button
2. **Select one or multiple PDF files** from your computer
3. **Wait for Processing**: Each file will be:
   - Text extracted using PyMuPDF
   - Tables extracted using pdfplumber  
   - OCR applied if enabled and needed
   - Split into chunks and vectorized
   - Indexed using FAISS for search
4. **Success Confirmation**: Green message shows "Loaded [filename]"

### Step 4: Ask Questions About Your Documents 💬
**In the Main Area - Ask a Question Section:**
1. **Select Documents**: Use multiselect dropdown to choose which documents to query
   - By default, all uploaded documents are selected
   - You can select specific documents for targeted searches
2. **Type Your Question**: Enter natural language questions like:
   - "What are the main conclusions?"
   - "Summarize the key findings about climate change"
   - "What is the budget for Q4?"
   - "Compare the results between studies A and B"
3. **Click "Send"** button to submit your query

### Step 5: AI Processing Workflow 🤖
**Behind the scenes, the AI agent performs these steps:**
1. **Query Decomposition**: Breaks complex questions into simpler sub-questions
2. **Tool Selection**: Chooses between:
   - `vector_search`: For specific information retrieval
   - `summarization`: For document overviews
   - `none`: For unrelated questions
3. **Vector Search**: Finds relevant document chunks using similarity search
4. **Response Generation**: Creates contextual answers using Groq LLaMA models
5. **Response Refinement**: Evaluates completeness and improves if needed

### Step 6: Review Your Answer 📋
**The system provides:**
1. **Main Answer**: AI-generated response based on your documents
2. **Tool Used**: Shows which AI tool was selected (vector_search/summarization)
3. **Response Time**: Processing time in seconds
4. **Chat History**: All previous questions and answers are saved

### Step 7: Generate Document Summaries 📜
**In the Right Panel - Document Summary Section:**
1. **Select Document**: Choose from dropdown of uploaded documents
2. **Click "Generate Summary"**: Creates AI-powered overview
3. **Review Summary**: 100-200 word concise summary appears
4. **Cached Results**: Summaries are cached for faster subsequent access

### Step 8: View Document Content 📄
**In the Right Panel - View Document Section:**
1. **Expand "Document content"** section
2. **Select Document**: Choose which document to view
3. **Navigate Pages**: Use page number input for large documents (10,000 chars per page)
4. **Search Highlighting**: Your search terms are automatically highlighted in yellow
5. **Browse Content**: Read through original document text with formatting

### Step 9: Manage Your Session 🗂️
**Session Management Options:**
1. **Chat History**: Review all your questions and answers in the left panel
2. **Clear All Data**: Click "🗑️ Clear All Data" in sidebar to:
   - Remove all uploaded documents
   - Clear chat history
   - Delete FAISS vector indexes
   - Reset agent state
3. **Persistent Storage**: Vector indexes are saved locally and reloaded on restart

### Step 10: Advanced Features 🔧

#### Multi-Document Querying
- Select multiple documents for cross-document analysis
- Ask comparative questions across different sources
- Get comprehensive answers from entire document collections

#### Complex Question Types
- **Factual Questions**: "What is the revenue for 2023?"
- **Analytical Questions**: "What trends do you see in the data?"
- **Comparative Questions**: "How do these two approaches differ?"
- **Summary Questions**: "Give me an overview of this document"

#### Error Handling
- **No Content Found**: System will respond "I can't find that in the selected documents"
- **Large Documents**: Warning for documents >50 pages with processing tips
- **API Limits**: Automatic retry with reduced content if token limits exceeded

## 🔄 Typical Workflow Example

```
1. Launch app → 2. Upload research papers → 3. Enable OCR → 
4. Select all documents → 5. Ask "What are the main methodologies?" → 
6. Review AI answer → 7. Generate summary of key paper → 
8. Ask follow-up "Compare the results" → 9. View highlighted text → 
10. Export chat history
```

## 💡 Pro Tips

- **Specific Questions**: More specific questions yield better answers
- **Document Selection**: Choose relevant documents for focused results  
- **OCR Usage**: Only enable OCR for scanned/image-based PDFs
- **Large Files**: Split very large documents (>100 pages) for better performance
- **Follow-up Questions**: Ask clarifying questions based on initial responses

## 🏗️ Architecture

### Core Components

```
KnowledgeFlow Agent
├── Document Processing
│   ├── PDF Text Extraction (PyMuPDF)
│   ├── Table Extraction (pdfplumber)
│   └── OCR Processing (Tesseract)
├── AI Engine
│   ├── Text Embeddings (HuggingFace)
│   ├── Vector Search (FAISS)
│   └── LLM Integration (Groq/LLaMA)
├── Intelligent Agent
│   ├── Query Decomposition
│   ├── Tool Selection
│   └── Response Refinement
└── User Interface
    ├── Streamlit Web App
    ├── Document Viewer
    └── Chat Interface
```

### AI Agent Workflow

1. **Query Decomposition**: Break complex questions into sub-questions
2. **Tool Selection**: Choose between vector search, summarization, or general knowledge
3. **Information Retrieval**: Search relevant document chunks using similarity matching
4. **Response Generation**: Create contextual answers using retrieved information
5. **Response Refinement**: Improve completeness and relevance of responses

## 📁 Project Structure

```
Linkedin/
├── Rag.py                 # Main application file
├── requirements.txt       # Python dependencies
├── .env                  # Environment variables (create this)
├── faiss_index/          # Vector store indices (auto-created)
├── templates/            # HTML templates
├── uploads/              # File upload directory
└── README.md            # This file
```

## 🔧 Technical Stack

- **Frontend**: Streamlit
- **AI/ML**: 
  - Groq API (LLaMA models)
  - HuggingFace Transformers
  - Sentence Transformers
- **Document Processing**: 
  - PyMuPDF (fitz)
  - pdfplumber
  - pytesseract
- **Vector Database**: FAISS
- **Text Processing**: LangChain
- **Utilities**: tiktoken, python-dotenv

## ⚡ Performance Features

- **Caching**: Streamlit caching for embeddings, summaries, and responses
- **Parallel Processing**: Multi-threaded document processing
- **Token Management**: Intelligent text truncation and token estimation
- **Vector Store Persistence**: Automatic saving and loading of document indices
- **Batch Processing**: Efficient handling of multiple documents

## 🛠️ Advanced Configuration

### Custom Embedding Models

Modify the embedding model in `Rag.py`:

```python
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="your-preferred-model")
```

### Chunk Size Optimization

Adjust text splitting parameters:

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,    # Adjust based on your needs
    chunk_overlap=300   # Overlap for context preservation
)
```

### API Rate Limiting

The application includes automatic retry mechanisms for API rate limits and token management.

## 🚨 Troubleshooting

### Common Issues

1. **Tesseract Not Found**
   - Ensure Tesseract is installed and path is correct
   - OCR functionality will be disabled if not available

2. **Groq API Errors**
   - Verify your API key is correct
   - Check your API usage limits
   - Ensure stable internet connection

3. **Large Document Processing**
   - Use max_pages setting to limit processing
   - Consider splitting very large documents
   - Monitor token usage for API limits

4. **Memory Issues**
   - Clear vector stores periodically
   - Reduce chunk size for large documents
   - Close browser tabs if needed

### Error Messages

- **"Content too large"**: Reduce document size or increase API plan
- **"No content extracted"**: Check PDF format or enable OCR
- **"FAISS index error"**: Clear data and reprocess documents

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Groq** for providing fast LLaMA model inference
- **HuggingFace** for embedding models and transformers
- **Streamlit** for the amazing web framework
- **LangChain** for document processing utilities
- **FAISS** for efficient vector similarity search

## 📞 Support

For questions, issues, or feature requests:

1. Check existing [Issues](https://github.com/your-repo/issues)
2. Create a new issue with detailed description
3. For urgent matters, contact the maintainer

---

**Built with ❤️ for better document workflows**

*Transform your document analysis with AI - faster, smarter, and more accessible than ever before!*