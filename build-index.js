// build-index.js — Local RAG indexer for ./docs (PDF + TXT)
// - Extracts text from PDFs (if pdf-parse is available) and TXT files
// - Splits into chunks
// - Embeds with OpenAI (text-embedding-3-small)
// - Saves to local-rag-index.json

require('dotenv').config();
const fs = require('fs');
const path = require('path');
const OpenAI = require('openai');
const { globSync } = require('glob');

const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

/** Try to load pdf-parse in a way that works across CJS/ESM variants. */
let pdfParse = null;
try {
  const mod = require('pdf-parse');
  pdfParse = typeof mod === 'function' ? mod : (mod && mod.default ? mod.default : null);
} catch (e) {
  // not installed or load failed — we'll just skip PDFs gracefully
}

/** Robust chunker: guarantees forward progress and clamps overlap */
function chunkText(text, chunkSize = 1200, overlap = 150) {
  if (!text || !text.trim()) return [];

  // Normalize whitespace to keep sizes reasonable
  const clean = text.replace(/\s+/g, ' ').trim();

  // Clamp overlap between 0 and half the chunk size
  overlap = Math.max(0, Math.min(overlap, Math.floor(chunkSize / 2)));

  const chunks = [];
  let start = 0;

  while (start < clean.length) {
    let end = Math.min(clean.length, start + chunkSize);
    let slice = clean.slice(start, end);

    // Try to end at a sentence boundary if we’re not at the end
    if (end < clean.length) {
      const punct = Math.max(slice.lastIndexOf('. '), slice.lastIndexOf('? '), slice.lastIndexOf('! '));
      if (punct > Math.floor(chunkSize * 0.6)) {
        slice = slice.slice(0, punct + 1);
        end = start + slice.length;
      }
    }

    // Final safety: avoid empty slices
    if (slice.length > 0) chunks.push(slice);

    // Compute next start; guarantee forward movement by at least 1 char
    const step = Math.max(1, (end - start) - overlap);
    start = start + step;
  }

  return chunks;
}

/** Read file text for .pdf (if pdf-parse available) and .txt */
async function readFileText(fp) {
  const ext = path.extname(fp).toLowerCase();
  if (ext === '.pdf') {
    if (!pdfParse) {
      console.warn(`⚠️  pdf-parse not available; skipping PDF: ${path.basename(fp)}`);
      return '';
    }
    const buf = fs.readFileSync(fp);
    const data = await pdfParse(buf);
    return (data && data.text) ? data.text : '';
  }
  if (ext === '.txt') {
    return fs.readFileSync(fp, 'utf8');
  }
  return '';
}

/** Create embeddings in batches */
async function embedBatch(texts) {
  const res = await client.embeddings.create({
    model: 'text-embedding-3-small',
    input: texts
  });
  return res.data.map(d => d.embedding);
}

(async () => {
  try {
    const docsDir = path.join(__dirname, 'docs');
    if (!fs.existsSync(docsDir)) {
      console.log('Create a ./docs folder and add PDFs or TXTs, then rerun.');
      process.exit(0);
    }

    // Find .pdf and .txt (recursive)
    const files = globSync(path.join(docsDir, '**/*.@(pdf|txt)').replace(/\\/g, '/'));
    if (files.length === 0) {
      console.log('No PDF/TXT found in ./docs. Add files and rerun.');
      process.exit(0);
    }

    const allChunks = [];
    for (const fp of files) {
      const base = path.basename(fp);
      const raw = await readFileText(fp);
      if (!raw || !raw.trim()) {
        console.warn(`(empty or unreadable) ${base} — skipped`);
        continue;
      }
      const chunks = chunkText(raw);
      chunks.forEach((c, idx) => {
        allChunks.push({
          id: `${base}#${idx}`,
          file: base,
          text: c
        });
      });
      console.log(`Prepared ${chunks.length} chunks from ${base}`);
    }

    if (allChunks.length === 0) {
      console.log('No text extracted from any file. Check your docs.');
      process.exit(0);
    }

    // Embed chunks in batches
    const B = 50; // batch size
    for (let i = 0; i < allChunks.length; i += B) {
      const batch = allChunks.slice(i, i + B);
      const vecs = await embedBatch(batch.map(b => b.text));
      batch.forEach((b, j) => (b.embedding = vecs[j]));
      console.log(`Embedded ${Math.min(i + B, allChunks.length)}/${allChunks.length}`);
    }

    // Save local index
    const out = {
      created_at: new Date().toISOString(),
      model: 'text-embedding-3-small',
      chunks: allChunks
    };
    fs.writeFileSync(path.join(__dirname, 'local-rag-index.json'), JSON.stringify(out, null, 2));
    console.log('✅ Built local index: local-rag-index.json');
  } catch (e) {
    console.error('Index error:', e?.response?.data || e);
    process.exit(1);
  }
})();
