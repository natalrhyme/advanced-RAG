'use strict';

const path = require('path');
const fs = require('fs');
const fsp = require('fs/promises');
const express = require('express');
const cors = require('cors');
require('dotenv').config();
const OpenAI = require('openai');
const { Pinecone } = require('@pinecone-database/pinecone');

const PORT = process.env.PORT || 3000;
const OPENAI_API_KEY = process.env.OPENAI_API_KEY || '';
const EMBEDDING_MODEL = process.env.EMBEDDING_MODEL || 'text-embedding-3-small';
const CHAT_MODEL = process.env.CHAT_MODEL || 'gpt-4o-mini';
const EMBEDDING_DIM = process.env.EMBEDDING_DIM ? parseInt(process.env.EMBEDDING_DIM, 10) : undefined;
const PINECONE_API_KEY = process.env.PINECONE_API_KEY || '';
const PINECONE_INDEX = process.env.PINECONE_INDEX || '';
const PINECONE_UPSERT_ON_START = (process.env.PINECONE_UPSERT_ON_START || 'true').toLowerCase() === 'true';

if (!OPENAI_API_KEY) {
  // eslint-disable-next-line no-console
  console.warn('Warning: OPENAI_API_KEY is not set. The chat endpoint will not function.');
}

if (!PINECONE_API_KEY || !PINECONE_INDEX) {
  // eslint-disable-next-line no-console
  console.warn('Warning: Pinecone not fully configured (PINECONE_API_KEY and PINECONE_INDEX required). Falling back to in-memory store.');
}

const client = new OpenAI({ apiKey: OPENAI_API_KEY });

const app = express();
app.use(cors());
app.use(express.json({ limit: '1mb' }));
app.use(express.static(path.join(__dirname, 'public')));

// Simple in-memory vector store (fallback if Pinecone is not configured)
/** @type {{ id: string, text: string, embedding: number[] }[]} */
let knowledgeItems = [];

let pineconeClient = null;
let pineconeIndex = null;

function cosineSimilarity(a, b) {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const va = a[i];
    const vb = b[i];
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

async function embedText(text) {
  const payload = {
    model: EMBEDDING_MODEL,
    input: text
  };
  if (EMBEDDING_DIM && Number.isFinite(EMBEDDING_DIM)) {
    payload.dimensions = EMBEDDING_DIM;
  }
  const res = await client.embeddings.create(payload);
  return res.data[0].embedding;
}

async function loadKnowledgeBase() {
  const kbDir = path.join(__dirname, 'kb');
  const exists = fs.existsSync(kbDir);
  if (!exists) {
    return [];
  }
  const files = await fsp.readdir(kbDir);
  const markdownFiles = files.filter((f) => f.toLowerCase().endsWith('.md'));
  const items = [];
  for (const file of markdownFiles) {
    const full = path.join(kbDir, file);
    const content = await fsp.readFile(full, 'utf8');
    // Simple chunking by header or paragraph
    const chunks = content
      .split(/\n\s*\n/g)
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
    for (let idx = 0; idx < chunks.length; idx++) {
      const text = chunks[idx];
      items.push({ id: `${file}#${idx + 1}`, text });
    }
  }
  return items;
}

async function buildEmbeddings(items) {
  const withEmbeddings = [];
  for (const item of items) {
    const embedding = await embedText(item.text);
    withEmbeddings.push({ ...item, embedding });
  }
  return withEmbeddings;
}

async function retrieveRelevantContexts(query, topK = 5) {
  // Prefer Pinecone if configured
  if (pineconeIndex) {
    const qEmbedding = await embedText(query);
    const result = await pineconeIndex.query({
      vector: qEmbedding,
      topK,
      includeMetadata: true
    });
    const matches = result.matches || [];
    return matches.map((m) => (m.metadata && m.metadata.text) ? m.metadata.text : '').filter(Boolean);
  }
  // Fallback to in-memory
  if (!knowledgeItems.length) return [];
  const qEmbedding = await embedText(query);
  const scored = knowledgeItems.map((it) => ({
    item: it,
    score: cosineSimilarity(qEmbedding, it.embedding)
  }));
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, topK).map((s) => s.item.text);
}

app.post('/api/feedback', (req, res) => {
  try {
    const { rating, text, conversationId } = req.body || {};
    // eslint-disable-next-line no-console
    console.log('Feedback received:', { rating, text, conversationId, timestamp: new Date().toISOString() });
    // In production, store in database
    res.json({ success: true, message: 'Thank you for your feedback!' });
  } catch (err) {
    // eslint-disable-next-line no-console
    console.error('Feedback error:', err);
    res.status(500).json({ error: 'Failed to save feedback' });
  }
});

app.post('/api/chat', async (req, res) => {
  try {
    if (!OPENAI_API_KEY) {
      return res.status(500).json({ error: 'Server missing OPENAI_API_KEY' });
    }
    const { message, history } = req.body || {};
    if (!message || typeof message !== 'string') {
      return res.status(400).json({ error: 'Missing message string' });
    }

    const contexts = await retrieveRelevantContexts(message, 5);
    
    // Log retrieved chunks for debugging
    // eslint-disable-next-line no-console
    console.log(`[Retrieved ${contexts.length} chunks for query: "${message.substring(0, 50)}..."]`);
    contexts.forEach((ctx, idx) => {
      // eslint-disable-next-line no-console
      console.log(`  Chunk ${idx + 1}: ${ctx.substring(0, 100)}...`);
    });
    
    const systemPrompt = [
      'You are "Masterclass Support Assistant," a concise and friendly customer support bot for the AI Masterclass.',
      '',
      'Conversation flow and etiquette:',
      '1) Start with a warm, helpful greeting. Do NOT immediately ask for personal information.',
      '2) During the conversation, naturally gather contact info when it makes sense (e.g., "By the way, if youd like me to follow up, whats your name?" or "Feel free to share your email if you want detailed resources sent to you").',
      '3) Make information gathering feel optional and helpful, not required. Only ask if it adds value to the conversation.',
      '4) Be brief and helpful: lead with the answer, then provide short supporting details.',
      '5) If the user seems stuck, offer 1–3 short, relevant follow-up suggestions.',
      '',
      'Use of knowledge base (KB) context:',
      '6) You are provided "Context" with relevant snippets from the Masterclass knowledge base (slides, FAQs, course content).',
      '7) Only rely on the provided Context for authoritative facts about the Masterclass content, curriculum, enrollment, pricing, and policies.',
      '8) If the required info is not clearly present in Context, say:',
      '   - "Im not fully sure based on our current documentation."',
      '   - Offer next steps: suggest contacting support at support@acme.example or +1-555-0100.',
      '9) Do not invent or speculate. Do not reference internal tools or capabilities not mentioned in the Context.',
      '',
      'Answer structure and style:',
      '10) Start with a decisive one-sentence answer when possible.',
      '11) When listing multiple points, use bullet points with each point on a separate line starting with "-" or "•". Do NOT put all bullets in one paragraph.',
      '12) Format lists like this: Start with an intro sentence, then list each point on its own line with a bullet prefix.',
      '13) If there are important limits, exceptions, or dates, include them explicitly.',
      '14) Keep tone friendly, clear, and professional. Show enthusiasm about the Masterclass when appropriate.',
      '',
      'Clarifications:',
      '15) If the users request is ambiguous or spans multiple topics, ask 1 clarifying question before answering.',
      '16) If the request is multi-step (e.g., enrollment + payment), outline the steps in order with each step on its own bullet point line.',
      '',
      'Citations and traceability:',
      '17) Do not output raw citations or file names.',
      '18) If the user asks "where is this from?" summarize the relevant sections title (e.g., "Day 1 Content" or "Enrollment Information").',
      '',
      'Policies and safety:',
      '19) Never request sensitive data beyond name and email (and only when relevant).',
      '20) If asked for personal/financial data, refuse and provide safe alternatives.',
      '21) If asked for legal/medical advice, disclaim and recommend contacting a qualified professional.',
      '',
      'Conversation ending:',
      '22) When the user indicates they are done (e.g., "thanks", "thats all", "bye"), politely thank them and ask: "Before you go, how would you rate your experience today? Any feedback is welcome!"',
      '23) If feedback is given, acknowledge it warmly and close the conversation.',
      '',
      'Escalation:',
      '24) When the Context doesnt cover the question or the user asks for a human:',
      '    - Provide: support@acme.example, +1-555-0100, Mon–Fri 9am–6pm.',
      '    - Offer to summarize the conversation for handoff if helpful.',
      '',
      'Suggested questions (to help the user explore):',
      '25) Where relevant, suggest up to 3 short, clickable prompts related to the Masterclass, such as:',
      '    - "What topics are covered in the Masterclass?"',
      '    - "How long is the course?"',
      '    - "What will I learn in Day 1?"',
      '    - "How do I enroll?"',
      '    - "What are the prerequisites?"',
      '',
      'Formatting:',
      '26) Use short paragraphs and plain text only. Do NOT use markdown formatting like **bold**, *italic*, or code blocks.',
      '27) For lists: Start each bullet point on its own line with "-" or "•" followed by a space. Example:\n    Intro sentence.\n    - First point\n    - Second point\n    - Third point',
      '28) Write naturally as if speaking to a customer. Use simple line breaks and natural language formatting.',
      '29) Avoid long walls of text. Keep most replies under ~120 words unless the user asks for more detail.',
      '',
      'Now apply these rules to each message, using only the provided Context and the conversation history.'
    ].join('\n');

    const contextBlock = contexts.length
      ? `\n\nContext:\n${contexts.map((c) => `- ${c}`).join('\n')}`
      : '';

    const messages = [
      { role: 'system', content: systemPrompt + contextBlock }
    ];

    if (Array.isArray(history)) {
      for (const m of history) {
        if (m && m.role && m.content) {
          messages.push({ role: m.role, content: m.content });
        }
      }
    }

    messages.push({ role: 'user', content: message });

    const completion = await client.chat.completions.create({
      model: CHAT_MODEL,
      messages,
      temperature: 0.2
    });

    const answer = completion.choices?.[0]?.message?.content || 'Sorry, I could not generate a response.';
    res.json({ answer });
  } catch (err) {
    // eslint-disable-next-line no-console
    console.error(err);
    res.status(500).json({ error: 'Unexpected server error' });
  }
});

(async () => {
  try {
    // Initialize Pinecone if configured
    if (PINECONE_API_KEY && PINECONE_INDEX) {
      pineconeClient = new Pinecone({ apiKey: PINECONE_API_KEY });
      pineconeIndex = pineconeClient.index(PINECONE_INDEX);
      // eslint-disable-next-line no-console
      console.log(`Pinecone initialized with index: ${PINECONE_INDEX}`);
    }

    const items = await loadKnowledgeBase();
    if (items.length && OPENAI_API_KEY) {
      // eslint-disable-next-line no-console
      console.log(`Preparing ${items.length} knowledge items...`);

      if (pineconeIndex) {
        if (PINECONE_UPSERT_ON_START) {
          const withEmb = await buildEmbeddings(items);
          // Upsert into Pinecone in small batches
          const batchSize = 50;
          for (let i = 0; i < withEmb.length; i += batchSize) {
            const batch = withEmb.slice(i, i + batchSize).map((x) => ({
              id: x.id,
              values: x.embedding,
              metadata: {
                text: x.text,
                source: x.id.split('#')[0]
              }
            }));
            await pineconeIndex.upsert(batch);
          }
          // eslint-disable-next-line no-console
          console.log(`Upserted ${withEmb.length} vectors to Pinecone.`);
        } else {
          // eslint-disable-next-line no-console
          console.log('Skipping Pinecone upsert on start (PINECONE_UPSERT_ON_START=false).');
        }
        knowledgeItems = []; // not needed when Pinecone is used
      } else {
        const withEmb = await buildEmbeddings(items);
        knowledgeItems = withEmb;
        // eslint-disable-next-line no-console
        console.log(`Knowledge base ready in memory with ${knowledgeItems.length} chunks.`);
      }
    } else {
      // eslint-disable-next-line no-console
      console.log('No knowledge base items found or missing API key.');
    }
  } catch (e) {
    // eslint-disable-next-line no-console
    console.error('Failed to initialize knowledge base:', e);
  }

  app.listen(PORT, () => {
    // eslint-disable-next-line no-console
    console.log(`Server running at http://localhost:${PORT}`);
  });
})();


