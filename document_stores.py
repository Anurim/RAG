"""
The database part of document_rag.py: the same methods for each database.

    clear(space)                    remove everything stored under a space
    remove(space, file)             remove one file's chunks
    add(space, records)             store [{"id", "file", "parent", "text"}]
    search(space, question, top_k)  hybrid search, returns [{"parent", "text", "score"}]
    close()

Only the chosen database needs to be installed.
"""
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor


class Pinecone:
    """Cloud. Pinecone makes the vectors itself, so Gemini is not used for embedding."""

    def __init__(self):
        import pinecone
        self.sdk, client = pinecone, pinecone.Pinecone()  # reads PINECONE_API_KEY
        name = "rag-concepts"  # the index from pinecone_rag.py, in separate namespaces
        if not client.indexes.exists(name=name):
            schema = pinecone.SchemaBuilder().add_string_field("chunk_text", embed=True).build()
            client.indexes.create(name=name, schema=schema)
        self.index, self.newest = client.index(name), {}

    def clear(self, space):
        try:
            self.index.documents.delete(namespace=f"docs-{space}", delete_all=True)
        except self.sdk.NotFoundError:
            pass  # nothing stored yet

    def remove(self, space, file):
        try:
            self.index.documents.delete(namespace=f"docs-{space}",
                                        filter={"file": {"$eq": file}})
        except self.sdk.NotFoundError:
            pass

    def add(self, space, records):
        def send(part):
            self.index.documents.upsert(namespace=f"docs-{space}", documents=[
                {"_id": r["id"], "chunk_text": r["text"], "file": r["file"],
                 "parent": r["parent"]} for r in part])
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(send, [records[i:i + 90] for i in range(0, len(records), 90)]))
        self.newest[space] = records[-1]

    def _wait_until_ready(self, space):
        """New data takes a moment to become searchable. Stop waiting once it is found."""
        newest = self.newest.pop(space, None)
        deadline = time.monotonic() + 30
        while newest and time.monotonic() < deadline:
            found = self._find(space, newest["text"][:500], 10)
            if any(h.id == newest["id"] for h in found):
                break
            time.sleep(1)

    def _find(self, space, question, top_k):
        sdk = self.sdk
        return self.index.documents.search(
            namespace=f"docs-{space}", top_k=top_k, include_fields=["chunk_text", "parent"],
            score_by=[sdk.EmbedQuery(field="chunk_text", query=question),
                      sdk.TextQuery(fields=["chunk_text"], query=question)],
            fusion=sdk.RrfFusion()).matches

    def search(self, space, question, top_k):
        self._wait_until_ready(space)
        return [{"parent": h["parent"], "text": h["chunk_text"], "score": h.score}
                for h in self._find(space, question, top_k)]

    def close(self):
        pass


class Qdrant:
    """On your computer, in the folder qdrant_docs_data."""

    def __init__(self):
        from qdrant_client import QdrantClient, models
        from embeddings import DENSE_SIZE
        self.m, self.client = models, QdrantClient(path="qdrant_docs_data")
        if not self.client.collection_exists("documents"):
            self.client.create_collection(
                "documents",
                vectors_config={"dense": models.VectorParams(
                    size=DENSE_SIZE, distance=models.Distance.COSINE)},
                sparse_vectors_config={"sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF)})

    def _where(self, **fields):
        return self.m.Filter(must=[
            self.m.FieldCondition(key=k, match=self.m.MatchValue(value=v))
            for k, v in fields.items()])

    def clear(self, space):
        self.client.delete("documents", points_selector=self.m.FilterSelector(
            filter=self._where(space=space)))

    def remove(self, space, file):
        self.client.delete("documents", points_selector=self.m.FilterSelector(
            filter=self._where(space=space, file=file)))

    def add(self, space, records):
        from embeddings import embed, keyword_vector
        points = []
        for r, dense in zip(records, embed([r["text"] for r in records])):
            indices, values = keyword_vector(r["text"])
            points.append(self.m.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{space}/{r['id']}")),
                vector={"dense": dense,
                        "sparse": self.m.SparseVector(indices=indices, values=values)},
                payload={"space": space, "file": r["file"], "parent": r["parent"],
                         "text": r["text"]}))
        self.client.upsert("documents", points=points)

    def search(self, space, question, top_k):
        from embeddings import embed_query, keyword_query
        m, where = self.m, self._where(space=space)
        indices, values = keyword_query(question)
        found = self.client.query_points(
            "documents", limit=top_k, query=m.FusionQuery(fusion=m.Fusion.RRF),
            prefetch=[
                m.Prefetch(query=embed_query(question), using="dense", limit=30, filter=where),
                m.Prefetch(query=m.SparseVector(indices=indices, values=values),
                           using="sparse", limit=30, filter=where)]).points
        return [{"parent": p.payload["parent"], "text": p.payload["text"], "score": p.score}
                for p in found]

    def close(self):
        self.client.close()


class Milvus:
    """On your computer, in milvus_docs.db. Works without faiss-cpu."""

    def __init__(self):
        import logging
        import pymilvus
        from embeddings import DENSE_SIZE
        logging.getLogger("pymilvus").setLevel(logging.CRITICAL)  # errors are still raised
        self.sdk, T = pymilvus, pymilvus.DataType
        self.client = pymilvus.MilvusClient("milvus_docs.db")
        if not self.client.has_collection("documents"):
            schema = self.client.create_schema(auto_id=False)
            schema.add_field("id", T.VARCHAR, is_primary=True, max_length=300)
            schema.add_field("space", T.VARCHAR, max_length=100)
            schema.add_field("file", T.VARCHAR, max_length=100)
            schema.add_field("parent", T.VARCHAR, max_length=200)
            schema.add_field("text", T.VARCHAR, max_length=65535, enable_analyzer=True)
            schema.add_field("dense", T.FLOAT_VECTOR, dim=DENSE_SIZE)
            schema.add_field("sparse", T.SPARSE_FLOAT_VECTOR)
            schema.add_function(pymilvus.Function(
                name="bm25", function_type=pymilvus.FunctionType.BM25,
                input_field_names=["text"], output_field_names=["sparse"]))
            index = self.client.prepare_index_params()
            index.add_index("dense", index_type="AUTOINDEX", metric_type="COSINE")
            index.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
            self.client.create_collection("documents", schema=schema, index_params=index,
                                          consistency_level="Strong")
        self.client.load_collection("documents")

    @staticmethod
    def _where(**fields):
        return " and ".join(f"{k} == {json.dumps(v, ensure_ascii=False)}"
                            for k, v in fields.items())

    def clear(self, space):
        self.client.delete("documents", filter=self._where(space=space))

    def remove(self, space, file):
        self.client.delete("documents", filter=self._where(space=space, file=file))

    def add(self, space, records):
        from embeddings import embed
        self.client.upsert("documents", [
            {"id": f"{space}/{r['id']}", "space": space, "file": r["file"],
             "parent": r["parent"], "text": r["text"], "dense": dense}
            for r, dense in zip(records, embed([r["text"] for r in records]))])

    def search(self, space, question, top_k):
        from embeddings import embed_query
        request, where = self.sdk.AnnSearchRequest, self._where(space=space)
        found = self.client.hybrid_search(
            "documents", limit=top_k, ranker=self.sdk.RRFRanker(60),
            output_fields=["text", "parent"],
            reqs=[request(data=[embed_query(question)], anns_field="dense", param={},
                          limit=30, expr=where),
                  request(data=[question], anns_field="sparse", param={},
                          limit=30, expr=where)])[0]
        return [{"parent": h["entity"]["parent"], "text": h["entity"]["text"],
                 "score": h["distance"]} for h in found]

    def close(self):
        self.client.close()


class Pgvector:
    """PostgreSQL on your computer, or your own with DATABASE_URL. Needs pgvector_rag.py."""

    def __init__(self):
        import pgvector_rag as pg
        from embeddings import DENSE_SIZE
        from pgvector.psycopg import register_vector
        self.pg, url = pg, os.environ.get("DATABASE_URL")
        self.db = pg.open_database(url) if url else pg.start_postgres()
        self.db.execute("SET client_min_messages = warning")
        self.db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.db)
        self.db.execute(f"""
            CREATE TABLE IF NOT EXISTS doc_chunks (
                space text, id text, file text, parent text, text text,
                embedding vector({DENSE_SIZE}),
                words tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
                PRIMARY KEY (space, id));
            CREATE INDEX IF NOT EXISTS doc_chunks_embedding ON doc_chunks
                USING hnsw (embedding vector_cosine_ops);
            CREATE INDEX IF NOT EXISTS doc_chunks_words ON doc_chunks USING gin (words);""")

    def clear(self, space):
        self.db.execute("DELETE FROM doc_chunks WHERE space = %s", (space,))

    def remove(self, space, file):
        self.db.execute("DELETE FROM doc_chunks WHERE space = %s AND file = %s", (space, file))

    def add(self, space, records):
        vectors = self.pg.embed([r["text"] for r in records])
        with self.db.transaction(), self.db.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO doc_chunks (space, id, file, parent, text, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                [(space, r["id"], r["file"], r["parent"], r["text"], v)
                 for r, v in zip(records, vectors)])

    def search(self, space, question, top_k):
        any_word = self.pg.ANY_WORD
        return self.db.execute(f"""
            WITH dense AS (
                SELECT id, row_number() OVER (ORDER BY distance) AS rank FROM (
                    SELECT id, embedding <=> %(vector)s AS distance FROM doc_chunks
                    WHERE space = %(space)s ORDER BY embedding <=> %(vector)s LIMIT 30) d
            ), keyword AS (
                SELECT id, row_number() OVER (ORDER BY score DESC, id) AS rank FROM (
                    SELECT id, ts_rank_cd(words, {any_word}) AS score FROM doc_chunks
                    WHERE space = %(space)s AND words @@ {any_word}
                    ORDER BY score DESC, id LIMIT 30) k
            ), merged AS (
                SELECT id, sum(1.0 / (60 + rank)) AS score
                FROM (SELECT * FROM dense UNION ALL SELECT * FROM keyword) both_lists
                GROUP BY id)
            SELECT parent, text, score::float FROM merged
            JOIN doc_chunks USING (id) WHERE space = %(space)s
            ORDER BY score DESC, id LIMIT %(top_k)s""",
            {"vector": self.pg.embed_query(question), "text": question,
             "space": space, "top_k": top_k}).fetchall()

    def close(self):
        self.db.close()
        self.pg.stop_postgres()


STORES = {"qdrant": Qdrant, "pinecone": Pinecone, "pgvector": Pgvector, "milvus": Milvus}
