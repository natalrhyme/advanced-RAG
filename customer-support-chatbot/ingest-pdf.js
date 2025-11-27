'use strict';

require('dotenv').config();
const fs = require('fs/promises');
const path = require('path');
const pdf = require('pdf-parse');
const OpenAI = require('openai');
const { Pinecone } = require('@pinecone-database/pinecone');

const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
const EMBEDDING_MODEL = process.env.EMBEDDING_MODEL || 'text-embedding-3-small';
const EMBEDDING_DIM = process.env.EMBEDDING_DIM ? parseInt(process.env.EMBEDDING_DIM, 10) : undefined;
const PINECONE_API_KEY = process.env.PINECONE_API_KEY;
const PINECONE_INDEX = process.env.PINECONE_INDEX;

const BATCH_SIZE = 50;
const PDF_DIR = path.join(__dirname, 'pdfs');

const client = new OpenAI({ apiKey: OPENAI_API_KEY });

function chunkText(text, maxChars = 1600, overlap = 200) {
  const clean = (text || '').replace(/\s+/g, ' ').trim();
  const chunks = [];
  let i = 0;
  while (i < clean.length) {
    const end = Math.min(i + maxChars, clean.length);
    const slice = clean.slice(i, end).trim();
    if (slice) chunks.push(slice);
    if (end === clean.length) break;
    i = Math.max(0, end - overlap);
  }
  return chunks;
}

async function embed(text) {
  const payload = { model: EMBEDDING_MODEL, input: text };
  if (EMBEDDING_DIM && Number.isFinite(EMBEDDING_DIM)) payload.dimensions = EMBEDDING_DIM;
  const res = await client.embeddings.create(payload);
  return res.data[0].embedding;
}

async function ingestPdf(filePath) {
  const buf = await fs.readFile(filePath);
  const data = await pdf(buf);
  const source = path.basename(filePath);
  const chunks = chunkText(data.text || '');
  console.log(`PDF: ${source} -> ${chunks.length} chunks`);

  const pinecone = new Pinecone({ apiKey: PINECONE_API_KEY });
  const index = pinecone.index(PINECONE_INDEX);

  const vectors = [];
  for (let i = 0; i < chunks.length; i++) {
    const text = chunks[i];
    const values = await embed(text);
    vectors.push({
      id: `${source}#${i + 1}`,
      values,
      metadata: {
        text,
        source,
        type: 'pdf'
      }
    });
  }

  for (let i = 0; i < vectors.length; i += BATCH_SIZE) {
    const batch = vectors.slice(i, i + BATCH_SIZE);
    await index.upsert(batch);
  }
  console.log(`Upserted ${vectors.length} vectors from ${source}.`);
}

(async () => {
  try {
    if (!OPENAI_API_KEY) throw new Error('Missing OPENAI_API_KEY');
    if (!PINECONE_API_KEY) throw new Error('Missing PINECONE_API_KEY');
    if (!PINECONE_INDEX) throw new Error('Missing PINECONE_INDEX');

    try {
      await fs.access(PDF_DIR);
    } catch {
      throw new Error(`PDFs directory not found: ${PDF_DIR}`);
    }

    const files = await fs.readdir(PDF_DIR);
    const pdfs = files.filter((f) => f.toLowerCase().endsWith('.pdf'));
    if (!pdfs.length) {
      console.log('No PDF files found in', PDF_DIR);
      return;
    }

    for (const f of pdfs) {
      const full = path.join(PDF_DIR, f);
      await ingestPdf(full);
    }
    console.log('Done.');
  } catch (err) {
    console.error('Ingestion failed:', err.message || err);
    process.exit(1);
  }
})();


