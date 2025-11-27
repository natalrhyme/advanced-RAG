# Customer Support Chatbot (Sample Website)

A minimal website with a customer support chatbot powered by an LLM and a local knowledge base (markdown files). The backend builds embeddings for the KB at startup and does simple cosine similarity retrieval.

## Features
- Simple, modern chat UI
- Express backend with `/api/chat`
- Retrieval-augmented generation using OpenAI Embeddings + Chat models
- In-memory vector store from local markdown files in `kb/`

## Prerequisites
- Node.js 18+
- An OpenAI API key
- (Optional) Pinecone account and an index

## Setup
1. Clone/copy this folder.
2. Create a `.env` file in the project root:

```
OPENAI_API_KEY=your_api_key_here
# Optional
# PORT=3000
# CHAT_MODEL=gpt-4o-mini
# EMBEDDING_MODEL=text-embedding-3-small

# If using Pinecone with a non-1536 dimension (e.g., 768), set:
# EMBEDDING_DIM=768

# Pinecone (optional but recommended for persistence)
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX=your_index_name
# To avoid re-uploading on every restart, you can skip Pinecone upsert:
# PINECONE_UPSERT_ON_START=false
```

3. Install dependencies:

```
npm install
```

4. Run the server:

```
npm run dev
```

5. Open the app:
- http://localhost:3000

## Knowledge Base
Add or edit markdown files in `kb/`. On startup the server will read and embed each paragraph-like chunk.

### Ingesting PDFs into Pinecone
You can ingest PDF documents and store their embeddings in Pinecone.

1) Place your PDFs in `./pdfs`
2) Ensure env is configured:
```
OPENAI_API_KEY=...
PINECONE_API_KEY=...
PINECONE_INDEX=...
# If your Pinecone index dimension != 1536, set this:
# EMBEDDING_DIM=768
```
3) Install deps and run:
```
npm install
npm run ingest:pdf
```
Notes:
- Chunks are ~1600 chars with 200-char overlap.
- Metadata includes `source`, `text`, and `type=pdf`.
- Ensure your Pinecone index dimension matches the embedding size.

## Notes
- If Pinecone is configured, embeddings are retrieved from your index. To skip re-uploading on each restart, set `PINECONE_UPSERT_ON_START=false`.
- Conversation history is stored client-side (last 5 turns). See `CONVERSATION_HISTORY.md` for details.
- Feedback is collected after conversations end. See `SUPPORT_BOT_BEST_PRACTICES.md` for workflow patterns.
- This is a demo; for production, add auth, rate limiting, and proper persistence.

## Documentation
- `CONVERSATION_HISTORY.md` - Details on history storage and recommendations
- `SUPPORT_BOT_BEST_PRACTICES.md` - Industry best practices and workflow patterns

