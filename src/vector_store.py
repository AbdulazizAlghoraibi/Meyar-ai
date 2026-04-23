import pandas as pd
import os
import shutil
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from tqdm import tqdm

def build_vector_index():
    csv_path = "data/master_clauses_cleaned.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    print("1. Loading cleaned dataset...")
    df = pd.read_csv(csv_path)
    text_cols = [col for col in df.columns if "-Answer" not in col and col != "Filename"]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    docs = []
    print("2. Splitting clauses into semantic chunks...")
    for index, row in df.iterrows():
        contract_id = row['Filename']
        for category in text_cols:
            clause_text = str(row[category])
            if clause_text != 'nan' and len(clause_text.strip()) > 10:
                chunks = text_splitter.split_text(clause_text)
                for i, chunk in enumerate(chunks):
                    doc = Document(
                        page_content=chunk,
                        metadata={
                            "contract_id": contract_id,
                            "category": category,
                            "chunk_index": i
                        }
                    )
                    docs.append(doc)

    print(f"-> Prepared {len(docs)} document chunks.")
    
    print("3. Initializing Ollama embeddings (nomic-embed-text)...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")


    chroma_path = "data/chroma_db"
    if os.path.exists(chroma_path):
        shutil.rmtree(chroma_path)
    os.makedirs(chroma_path, exist_ok=True)
    
    print("4. Building Chroma vector store in safe batches...")
    
    vectorstore = Chroma(
        persist_directory=chroma_path,
        embedding_function=embeddings,
        collection_name="meyar_clauses"
    )
    

    batch_size = 10
    for i in tqdm(range(0, len(docs), batch_size), desc="Embedding Progress", unit="batch"):
        batch = docs[i:i + batch_size]
        vectorstore.add_documents(batch)
        
    print("\nSuccess! Vector store built and persisted at 'data/chroma_db'.")

if __name__ == "__main__":
    build_vector_index()