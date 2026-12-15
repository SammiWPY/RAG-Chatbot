# RAG Q&A Chatbot

A chatbot that answers questions about your own PDFs. It finds the most relevant passages in the documents, passes them to a language model, and shows which file and page each passage came from.

I built it to learn how retrieval-augmented generation (RAG) works end to end, from splitting documents to monitoring response times.

<img width="1600" alt="Chat page answering the question 'what do I need to submit' with a table, next to a settings sidebar" src="https://github.com/user-attachments/assets/d4739eae-24fa-4c54-9396-5c04f0f99d03" />

<img width="1600" alt="Monitoring dashboard showing the number of queries, average latency and a latency chart" src="https://github.com/user-attachments/assets/547763ca-bd0f-42bd-b5e5-9cfbc2c07fb2" />

## Features

- Answers questions using only the uploaded documents, and is told to say it doesn't know when the answer isn't there
- Shows the retrieved passages with their file name and page number
- Times retrieval and generation separately for every question
- Logs each question and answer to SQLite
- Displays query counts and response times on a Streamlit dashboard

## How it works

```
Prepare:  PDFs -> text chunks -> embeddings -> FAISS index
Answer:   question -> 4 closest chunks -> prompt -> LLM on Groq -> answer
                                                                     |
                                                  SQLite log -> dashboard
```

| File | What it does |
|---|---|
| `ingest.py` | Loads the PDFs, splits them into chunks and builds the FAISS index |
| `chain.py` | Retrieves the closest chunks and asks the model for an answer |
| `interface.py` | Streamlit chat page |
| `logger.py` | Times each step and saves the query to SQLite |
| `dashboard.py` | Streamlit monitoring page |
| `config.py` | Model, chunking, retrieval and prompt settings |
| `chain_draft/` | My first step-by-step version, kept for reference |

## Built with

Python, LangChain, FAISS, Hugging Face `all-MiniLM-L6-v2` embeddings, Groq API, SQLite, Streamlit, pandas and Plotly

## Design choices

- **Local embeddings.** The embedding model runs on the CPU, so building the index doesn't need a paid API.
- **Chunks of 1,500 characters with a 150-character overlap.** My first version used 1,000. The splitter tries paragraph breaks first, then lines and sentences, to keep related text together.
- **Retrieval kept separate from generation.** This lets the app time each step, so it's clear which one is slow.
- **Settings in one file.** Chunk size, model and prompt can be changed in `config.py` without touching the rest of the code.

## Run it yourself

You need Python and a [Groq API key](https://console.groq.com/keys). These commands are for Windows PowerShell.

1. Clone the project and install the packages:

   ```powershell
   git clone https://github.com/SammiWPY/RAG-Chatbot.git
   cd RAG-Chatbot
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   mkdir data, logs
   ```

2. Create a file called `.env` in the project folder with your key:

   ```
   GROQ_API_KEY=your_key_here
   ```

3. Put your PDFs in `data/`, then build the index:

   ```powershell
   python ingest.py
   ```

4. Start the chatbot:

   ```powershell
   streamlit run interface.py
   ```

5. To see the dashboard, run this in a second terminal after asking a question:

   ```powershell
   streamlit run dashboard.py
   ```

To try other chunk sizes, rebuild the index and restart the chatbot:

```powershell
python ingest.py --chunk_size 500 --chunk_overlap 50
```

If Groq no longer offers the model in `config.py`, change `LLM_MODEL_NAME` to one available on your account.

## Limitations and next steps

- Each question is answered on its own, so the chatbot doesn't remember earlier messages.
- It can't read scanned PDFs that have no text layer.
- The log doesn't record the chunk settings or source files yet, so the dashboard can't compare them.
- I compared answers by hand. Next, I'd like to build a fixed set of test questions to measure accuracy.
