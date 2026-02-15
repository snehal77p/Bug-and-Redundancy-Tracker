# save this script as `summarize_pdf.py`

import os
from PyPDF2 import PdfReader
from langchain.embeddings import OpenAIEmbeddings
# from langchain.vectorstores import FAISS
# from langchain.chains import RetrievalQA
# from langchain.chains import LLMChain
# from langchain.prompts import PromptTemplate
# from langchain.llms import OpenAI
# from langchain.text_splitter import CharacterTextSplitter

from langchain import FAISS
from langchain import RetrievalQA
from langchain import LLMChain
from langchain import PromptTemplate
from langchain import OpenAI
from langchain import CharacterTextSplitter

# Step 1: Read and extract text from the PDF
def read_pdf(file_path):
    """Extract text from a PDF."""
    with open(file_path, "rb") as f:
        reader = PdfReader(f)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
    return text

# Step 2: Chunk the text into smaller parts (for better processing)
def chunk_text(text, chunk_size=1000, chunk_overlap=200):
    """Chunk the text into smaller pieces for better processing."""
    text_splitter = CharacterTextSplitter(
        separator="\n", chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_text(text)
    return chunks

# Step 3: Create an embeddings store and vector store (FAISS)
def create_vector_store(chunks):
    """Generate embeddings for chunks and store them in FAISS."""
    # Initialize OpenAI Embeddings (you can use other embeddings too)
    embeddings = OpenAIEmbeddings()

    # Create FAISS vector store
    vector_store = FAISS.from_texts(chunks, embeddings)
    return vector_store

# Step 4: Setup LangChain RAG and summarization chain
def setup_summarization_chain(vector_store):
    """Set up a summarization chain using retrieval-augmented generation."""
    # Initialize the language model (OpenAI GPT-3 or any other LLM)
    llm = OpenAI(temperature=0.7)

    # Create a retriever from the vector store
    retriever = vector_store.as_retriever()

    # Setup RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)

    return qa_chain

# Step 5: Summarize PDF using RAG
def summarize_pdf(file_path):
    """Summarize the PDF using RAG."""
    # Step 1: Extract text from the PDF
    pdf_text = read_pdf(file_path)

    # Step 2: Chunk the text
    chunks = chunk_text(pdf_text)

    # Step 3: Create a vector store
    vector_store = create_vector_store(chunks)

    # Step 4: Setup RAG chain for summarization
    qa_chain = setup_summarization_chain(vector_store)

    # Step 5: Run the chain to generate the summary
    summary = qa_chain.run("Summarize the document.")
    return summary

# Main function to test the summarization
if __name__ == "__main__":
    # Ensure that your OpenAI API key is set in the environment
    os.environ["OPENAI_API_KEY"] = "your-openai-api-key"  # Replace with your OpenAI API Key

    # PDF file path
    pdf_file_path = "D:\practiceAI\SnehalP_CV.pdf"  # Replace with the actual path to your PDF

    # Summarize the PDF
    summary = summarize_pdf(pdf_file_path)

    # Print out the summary
    print("Summary of the PDF:")
    print(summary)
