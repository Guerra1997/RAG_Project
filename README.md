# **Multi-Agent Systems Paper RAG**
*A retrieval-augmented generation system built from scratch in Python*).

## Motivation

A simple RAG that reads some AI papers I read for my master's thesis. Built
to learn RAG systems from scratch and gain hands-on experience with the underlying libraries and concepts, 
understanding design decisions and tradeoffs.


## Architecture

Divided into 6 sections:

1. PDF ingestion: Import PDFs from a local folder into a dictionary, divided by file and using filename as the keys
2. Section-splitting: The process of identifying each paper's sections within the imported text and dividing it accordingly
3. Chunking: Split each section into chunks limited by token size
4. Embedding: Transform each chunk into embedding vectors and insert them into a collection where they're easily identifiable (by ids and metadata)
5. Retrieval: Collect relevant chunks using the embedded query from the user
6. Generation: Build a consistent prompt using the query and retrieved results, feed it to the LLM, and display the answer

## Tech Stack

- **`pypdf`** — extracts raw text from PDF papers
- **`sentence-transformers`** — generates embeddings locally (`all-MiniLM-L6-v2`)
- **`chromadb`** — persistent vector storage and similarity search
- **`ollama`** — runs Llama 3.1 locally for answer generation

## Setup

1. Clone the repo
2. Create and activate a virtual environment
   \`\`\`
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   \`\`\`
3. Install dependencies
   \`\`\`
   pip install -r requirements.txt
   \`\`\`
4. Install [Ollama](https://ollama.com) and pull the model
   \`\`\`
   ollama pull llama3.1
   \`\`\`
5. Add your papers as PDFs to the `Papers/` folder. Any scientific paper should work
6. Run the project
   \`\`\`
   python main.py
   \`\`\`

## Key Challenges

### PDF Extraction Quality

Text format quality was just not very good and influenced the final results. Random line breaks,
running headers mixed in the body text, trouble translating mathematical formulas, etc. It just came out as a very
uneven and unstructured piece of text.

### Section splitting

Due to the aforementioned PDF extraction quality problems, it was really hard figuring out a method for consistently
picking where to split. I ended up settling for checking each line for a few requirement (small number of words, only letters
, digits and title consistent symbols like hyphens, words capitalized, or matching a closed list with common section names)
which ended up generating a lot of false positives and negatives.

### Understanding tokenization

Discovering and understanding the embedding model's hard 256-token ceiling, 
what happens when exceeded (silent truncation) and how to work around it during the chunking
process. Decided to start a new chunk when the current line will increase the max token count
of the current chunk if appended.

### Understanding and scoping what a RAG can and can't answer

Recognizing that a RAG works best as a content lookup mechanism and not with stuff like an aggregation/counting question.
Learned this by asking it what papers talked about a certain theme.


## Known Limitations


- **Imperfect Section Detection**: False positives and false negatives can merge real sections into each other
and create sections that don't exist within the original text.
- **No support for non content lookup questions**: As detailed in the previous section, this RAG can only answer paper specific questions
and not more abstract or corpus wide ones.
- **Retrieval can surface topically-related but not directly relevant chunks**: semantic similarity doesn't 
guarantee the retrieved chunk actually answers the question
- **Local generation is slow**: ~30s–1min per query on CPU, a tradeoff for avoiding API costs.
- **No conversation memory**: each query is independent, no follow-up question support
