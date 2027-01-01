"""
Chunking strategies for RAG. Methods 1-7 need only Python.
Method 8 needs PINECONE_API_KEY, method 9 needs GEMINI_API_KEY.

    python chunking.py
"""
import ast
import math
import re


# 1. FIXED SIZE: cut every N characters
def fixed_chunks(text, size=200, overlap=40):
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    chunks = []
    for start in range(0, len(text), size - overlap):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
    return chunks


# 2. WORD WINDOW: like fixed size, but never cuts a word in half
def word_chunks(text, size=40, overlap=8):
    words = text.split()
    return [" ".join(c) for c in fixed_chunks(words, size, overlap)]


# 3. SENTENCE: group whole sentences up to a size limit
def split_sentences(text):
    """Simple rule; it mis-splits abbreviations like 'Dr. Rao'. Use spaCy/NLTK for those."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def sentence_chunks(text, max_chars=200, overlap=1):
    """overlap = number of sentences repeated from the previous chunk."""
    chunks, current = [], []
    for sentence in split_sentences(text):
        if current and len(" ".join(current + [sentence])) > max_chars:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
            # drop the overlap if it would push the new chunk over the limit
            if len(" ".join(current + [sentence])) > max_chars:
                current = []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


# 4. RECURSIVE: try paragraphs, then lines, sentences, words. A good default
def recursive_chunks(text, max_chars=200, separators=("\n\n", "\n", ". ", " ")):
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    if not separators:
        return fixed_chunks(text, max_chars, 0)
    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    parts = [p + sep for p in parts[:-1]] + [parts[-1]]  # keep the separator
    chunks, current = [], ""
    for part in parts:
        if len((current + part).strip()) <= max_chars:
            current += part
            continue
        if current.strip():
            chunks.append(current.strip())
        current = ""
        if len(part.strip()) <= max_chars:
            current = part
        else:
            chunks.extend(recursive_chunks(part, max_chars, rest))
    if current.strip():
        chunks.append(current.strip())
    return chunks


# 5. MARKDOWN: split at headings and remember the heading path
def markdown_chunks(md, max_chars=500):
    chunks, path, lines, in_code = [], [], [], False

    def flush():
        heading = " > ".join(title for _, title in path)
        for piece in recursive_chunks("\n".join(lines), max_chars):
            chunks.append({"heading": heading, "text": piece})
        lines.clear()

    for line in md.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        match = None if in_code else re.match(r"(#{1,6})\s+(.*)", line)
        if match:
            flush()
            level = len(match[1])
            path[:] = [p for p in path if p[0] < level] + [(level, match[2])]
        else:
            lines.append(line)
    flush()
    return chunks


# 6. CODE: one chunk per top-level function or class (Python source)
def code_chunks(source):
    lines, chunks = source.splitlines(), []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            chunks.append({"name": node.name,
                           "text": "\n".join(lines[start - 1:node.end_lineno])})
    return chunks


# 7. PARENT-CHILD: search the small child, give the LLM the big parent
def parent_child_chunks(text, parent_chars=400, child_chars=120):
    return [
        {"_id": f"p{p}#c{c}", "chunk_text": child, "parent_text": parent}
        for p, parent in enumerate(recursive_chunks(text, parent_chars))
        for c, child in enumerate(recursive_chunks(parent, child_chars))
    ]


# 8. SEMANTIC: start a new chunk where the topic changes
def pinecone_embed(texts):
    from pinecone import Pinecone
    pc, vectors = Pinecone(), []
    for i in range(0, len(texts), 90):  # send in batches
        response = pc.inference.embed(model="llama-text-embed-v2",
                                      inputs=texts[i:i + 90],
                                      parameters={"input_type": "passage"})
        vectors += [e.values for e in response]
    return vectors


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.hypot(*a) * math.hypot(*b))


def semantic_chunks(text, embed=pinecone_embed, breaks=0.25):
    """breaks = share of sentence gaps to cut at: the least similar neighbours."""
    sentences = split_sentences(text)
    if len(sentences) < 2:
        return sentences
    vectors = embed(sentences)
    sims = [cosine(a, b) for a, b in zip(vectors, vectors[1:])]
    count = max(1, round(len(sims) * breaks))
    cuts = set(sorted(range(len(sims)), key=sims.__getitem__)[:count])
    chunks, current = [], [sentences[0]]
    for i, sentence in enumerate(sentences[1:]):
        if i in cuts:
            chunks.append(" ".join(current))
            current = []
        current.append(sentence)
    chunks.append(" ".join(current))
    return chunks


# 9. CONTEXTUAL: an LLM adds a line saying where the chunk fits in the document
def contextual_chunks(text, max_chars=400):
    from llm import ask_llm
    return [
        ask_llm(f"<document>\n{text}\n</document>\n<chunk>\n{chunk}\n</chunk>\n"
                "In one sentence, say what this chunk is about and where it fits in "
                "the document, to help search find it. Return only that sentence.")
        + "\n" + chunk
        for chunk in recursive_chunks(text, max_chars)
    ]


SAMPLE = """Refund requests must be submitted within 30 days of purchase. Approved refunds reach the original payment method in 5 to 7 business days. Digital gift cards cannot be refunded.

Standard shipping takes 3 to 5 business days. Express shipping takes 1 day. International orders may be charged customs duty, which the buyer pays.

Error E1042 means the connection timed out. Check your firewall and retry."""

SAMPLE_MD = """# Help
## Refunds
Submit within 30 days.
### Gift cards
Cannot be refunded.
## Shipping
Takes 3 to 5 days."""

SAMPLE_CODE = '''import os

def add(a, b):
    return a + b

class Cart:
    def total(self):
        return 0
'''


def show(title, chunks):
    print(f"\n== {title}: {len(chunks)} chunks")
    for c in chunks:
        print("  -", repr(c))


if __name__ == "__main__":
    import os
    show("1 Fixed", fixed_chunks(SAMPLE))
    show("2 Words", word_chunks(SAMPLE))
    show("3 Sentence", sentence_chunks(SAMPLE))
    show("4 Recursive", recursive_chunks(SAMPLE))
    show("5 Markdown", markdown_chunks(SAMPLE_MD))
    show("6 Code", code_chunks(SAMPLE_CODE))
    show("7 Parent-child", parent_child_chunks(SAMPLE))
    if os.environ.get("PINECONE_API_KEY"):
        show("8 Semantic", semantic_chunks(SAMPLE))
    try:
        show("9 Contextual", contextual_chunks(SAMPLE))
    except Exception as e:
        print(f"\n[SKIPPED] 9 Contextual: {type(e).__name__}: {e}")
