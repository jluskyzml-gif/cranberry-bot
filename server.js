const express = require('express');
const cors = require('cors');
require('dotenv').config();
const OpenAI = require('openai');
const { spawn } = require('child_process');


const app = express();
app.use(cors());
app.use(express.json());


const path = require('path');

// serve static files (index.html, etc.) from the project root
app.use(express.static(__dirname));

// simple healthcheck
app.get('/healthz', (req, res) => res.send('ok'));


const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
const model = process.env.OPENAI_MODEL || 'gpt-4o-mini';

function requireAdmin(req, res, next) {
  const token = req.headers['x-admin-token'];
  if (!process.env.ADMIN_TOKEN || token !== process.env.ADMIN_TOKEN) {
    return res.status(401).send('Unauthorized');
  }
  next();
}

// Rebuild the local RAG index by running: node build-index.js
app.post('/admin/reindex', requireAdmin, async (req, res) => {
  try {
    // Stream logs back to the browser
    res.setHeader('Content-Type', 'text/plain; charset=utf-8');
    res.setHeader('Transfer-Encoding', 'chunked');

    const child = spawn(process.execPath, ['build-index.js'], {
      cwd: __dirname,
      env: process.env
    });

    child.stdout.on('data', (d) => res.write(d.toString()));
    child.stderr.on('data', (d) => res.write(d.toString()));

    child.on('close', (code) => {
      res.write(`\n--- Reindex finished with code ${code} ---\n`);
      res.end();
    });
  } catch (e) {
    try { res.end('\n[Error: ' + (e.message || String(e)) + ']'); } catch {}
  }
});

// List corpus stats from local-rag-index.json
app.get('/rag-stats', (req, res) => {
  try {
    const idxPath = path.join(__dirname, 'local-rag-index.json');
    if (!fs.existsSync(idxPath)) {
      return res.status(400).json({ error: 'No local index. Run: node build-index.js' });
    }
    const index = JSON.parse(fs.readFileSync(idxPath, 'utf8'));
    const files = [...new Set(index.chunks.map(c => c.file))];
    res.json({
      total_documents: files.length,
      total_chunks: index.chunks.length,
      filenames: files.sort()
    });
  } catch (e) {
    res.status(500).json({ error: e.message || String(e) });
  }
});


app.post('/chat', async (req, res) => {
  try {
    const messages = Array.isArray(req.body.messages) ? req.body.messages : [];
    const r = await client.chat.completions.create({ model, messages });
    res.json(r.choices[0].message);
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: e.message || String(e) });
  }
});

const port = process.env.PORT || 3000;
app.listen(port, function () {
  console.log('Server running on http://localhost:' + port);
});
// --- Streaming endpoint ---
app.post('/chat-stream', async (req, res) => {
  try {
    const messages = Array.isArray(req.body.messages) ? req.body.messages : [];

    // Tell the browser we'll stream text chunks
    res.setHeader('Content-Type', 'text/plain; charset=utf-8');
    res.setHeader('Transfer-Encoding', 'chunked');

    const stream = await client.chat.completions.create({
      model,
      stream: true,
      messages
    });

    for await (const part of stream) {
      const delta = part?.choices?.[0]?.delta?.content || '';
      if (delta) res.write(delta);
    }
    res.end();
  } catch (e) {
    console.error(e);
    // If something goes wrong, end gracefully
    try { res.end('\n[Streaming error: ' + (e.message || String(e)) + ']'); } catch {}
  }
});

// --- RAG via Responses API (streaming) — attach vector store at TOP LEVEL
const fs = require('fs');
const path = require('path');

let ragIds = {};
try {
  ragIds = JSON.parse(fs.readFileSync(path.join(__dirname, 'rag-ids.json'), 'utf8'));
} catch {}

// --- LOCAL RAG: cosine similarity over local-rag-index.json + streaming answer ---

function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12);
}

// --- LOCAL RAG with corpus-aware meta answers + nicer sources ---


function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12);
}

app.post('/chat-rag', async (req, res) => {
  try {
    const idxPath = path.join(__dirname, 'local-rag-index.json');
    if (!fs.existsSync(idxPath)) {
      return res.status(400).json({ error: 'No local index. Run: node build-index.js' });
    }
    const index = JSON.parse(fs.readFileSync(idxPath, 'utf8'));
    const filesAll = [...new Set(index.chunks.map(c => c.file))].sort();

    const messages = Array.isArray(req.body.messages) ? req.body.messages : [];
    const query = (messages.map(m => m.content).join('\n') || '').trim();
    if (!query) return res.status(400).json({ error: 'Missing query' });

    // 1) Intercept corpus meta-questions (no model call, exact answer)
    const corpusQ = /(how many|number of|count of).*(documents|docs|files|sources)/i;
    if (corpusQ.test(query)) {
      res.setHeader('Content-Type', 'text/plain; charset=utf-8');
      res.write(`There are ${filesAll.length} documents indexed.\n\nFiles:\n- ${filesAll.join('\n- ')}\n`);
      return res.end();
    }

    // 2) Normal RAG flow
    // Embed the query
    const qEmb = await client.embeddings.create({
      model: index.model || 'text-embedding-3-small',
      input: query
    });
    const qVec = qEmb.data[0].embedding;

    // Rank chunks
    const scored = index.chunks.map(c => ({ ...c, score: cosine(qVec, c.embedding) }));
    scored.sort((a, b) => b.score - a.score);

// Take topK chunks and compute the ordered, de-duplicated file list
const topK = scored.slice(0, 10);
const usedFiles = [];
for (const c of topK) {
  if (!usedFiles.includes(c.file)) usedFiles.push(c.file);
}

// Build context (unchanged)
const context = topK
  .map((c, i) => `[[Source ${i + 1}: ${c.file}]]\n${c.text}`)
  .join('\n\n');

// System prompt
const sys =
  'You are a cranberry chemistry/analytics assistant. ' +
  'Use ONLY the provided CONTEXT to answer. Be concise. ' +
  'CITE using numeric markers like [1], [2] that correspond to the SOURCES_ORDER list. ' +
  'Only place a marker when a statement is supported by a specific source. ' +
  'Multiple markers are allowed when a statement is supported by multiple sources.';

// We give the model the file order to use for numeric markers
const sourcesOrderLine =
  'SOURCES_ORDER (index → file):\n' +
  usedFiles.map((f, i) => `${i + 1}) ${f}`).join('\n');

// User prompt with explicit instructions
const prompt =
  `CONTEXT:\n${context}\n\n` +
  `${sourcesOrderLine}\n\n` +
  `QUESTION:\n${query}\n\n` +
  `CITATION RULES:\n` +
  `- Use numeric markers like [1], [2] that map to SOURCES_ORDER.\n` +
  `- Place markers immediately after the supported sentence or clause.\n` +
  `- Do not invent sources or indices; use only those in SOURCES_ORDER.\n` +
  `- If unsure, say so briefly.`;

// Stream the answer
res.setHeader('Content-Type', 'text/plain; charset=utf-8');
res.setHeader('Transfer-Encoding', 'chunked');

const stream = await client.chat.completions.create({
  model: process.env.OPENAI_MODEL || 'gpt-4o-mini',
  messages: [
    { role: 'system', content: sys },
    { role: 'user', content: prompt }
  ],
  stream: true
});

for await (const part of stream) {
  const delta = part?.choices?.[0]?.delta?.content || '';
  if (delta) res.write(delta);
}

// Emit the structured sources capsule in the SAME ORDER
res.write(`\n\n[[SOURCES]]${JSON.stringify({ files: usedFiles })}[[/SOURCES]]`);
res.end();

  } catch (e) {
    console.error(e);
    try { res.end('\n[Error: ' + (e.message || String(e)) + ']'); } catch {}
  }
});
