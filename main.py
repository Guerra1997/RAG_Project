import re
from typing import Any

from chromadb import QueryResult
from pypdf import PdfReader
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb
import ollama

#Checks if line is a header according to our pattern
def looks_like_header(line):

    if 5 > len(line) or len(line) > 30:
        return False

    words = line.split()
    if not all(word[0].isupper() for word in words):
        return False

    p = r'^[A-Za-z\s-]+$'
    if not bool(re.match(p, line)):
        return False

    return True


#Reads PDFs from directory and stores them in a dictionary identifiable by filename
def readPDFs() -> dict[Any, Any]:
    papers_dir = Path("Papers")
    pdfs = dict()
    for files in papers_dir.glob("*.pdf"):
        reader = PdfReader(files)
        text = "\n".join(page.extract_text() for page in reader.pages)
        pdfs[files.stem] = text
    return pdfs

#Chunking the files
def chunking(pdfs: dict[Any, Any], model: SentenceTransformer) -> dict[Any, Any]:

    #Some common section titles
    KNOWN_SECTIONS = [
        "abstract", "introduction", "related work", "background",
        "notation and background", "method", "methodology", "approach", "experiments",
        "experimental setup", "results", "discussion", "conclusion and future work",
        "conclusion", "conclusions", "acknowledgements", "references"
    ]


    chunked_pdfs = dict()
    for filename, text in pdfs.items():
        sections = dict()
        section_name = "General Information"
        sections[section_name] = []
        lines = text.split("\n")
        chunk_list = []
        new_line = ""
        for line in lines:
            clean_line = line.strip().lower()
            cleaner_line = re.sub(r'^\d+\.?\s*', '', clean_line).strip()
            if cleaner_line in KNOWN_SECTIONS or looks_like_header(line):
                chunk_list.append(new_line)
                sections[section_name] = chunk_list
                section_name = cleaner_line
                sections[section_name] = []
                chunk_list = []
                new_line = ""
            else:
                if len(model.tokenizer.encode(line)) + len(model.tokenizer.encode(new_line))  > 256:
                    chunk_list.append(new_line)
                    new_line = line + "\n"
                else:
                    new_line += line + "\n"

        chunk_list.append(new_line)
        sections[section_name] = chunk_list
        chunked_pdfs[filename] = sections

    return chunked_pdfs

def embedding(chunk_pdfs: dict[Any, Any], model: SentenceTransformer, client) -> list[Any]:
    collection = client.get_or_create_collection("papers")

    ids = []
    documents = []
    metadatas = []
    chunk_id = 1

    for filename, sections in chunk_pdfs.items():
        for section_name, chunks in sections.items():
            for chunk in chunks:
                ids.append("chunk_" + str(chunk_id))
                documents.append(chunk)
                metadatas.append({"source": filename, "section": section_name})
                chunk_id += 1

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=model.encode(documents).tolist(),
        metadatas=metadatas
    )
    return collection

def generate_prompt(query: str, results: QueryResult)-> str:

    context = ""
    for result in results['documents'][0]:
        context += result+ "\n---\n"

    prompt = (("Use only this as context for your answer, "
              "if the context doesn't contain enough information to answer, "
              "say so clearly rather than guessing:")
              + context + "\n---\n" + "Now, try and answer this question: " + query)

    return prompt

def get_llm_answer(prompt: str):
    response = ollama.chat(model='llama3.1', messages=[
        {"role": "user", "content": prompt}
    ])
    return response['message']['content']



def main():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection("papers")

    if collection.count() == 0:
        pdfs = readPDFs()
        chunked_pdfs = chunking(pdfs, model)
        collection = embedding(chunked_pdfs, model, client)

    query = input("Ask a question about the papers: ")
    query_embedding = model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=5
    )
    prompt = generate_prompt(query, results)
    print(results['metadatas'][0])
    answer = get_llm_answer(prompt)
    print(answer)






if __name__ == "__main__":
    main()