"""Tests that need no API key and no internet. Run: python -m pytest test_rag.py"""
import json
import sqlite3

import pytest

import chunking
import document_rag as rag
import graph_rag
import rag_service
from document_readers import read_markdown

TABLE = "# Leave\n| Role | Days |\n|---|---|\n| Manager | 22 |\n| Director | 26 |\n"


@pytest.fixture(autouse=True)
def empty_folder(tmp_path, monkeypatch):
    """Each test works in its own folder, so your real data is never touched."""
    monkeypatch.chdir(tmp_path)


def test_chunks_stay_under_the_limit_and_lose_nothing():
    text = "First paragraph here.\n\nSecond one is a bit longer. It has two sentences."
    chunks = chunking.recursive_chunks(text, 30)
    assert all(len(c) <= 30 for c in chunks)
    assert "".join("".join(chunks).split()) == "".join(text.split())


def test_every_table_row_keeps_its_column_names():
    table = read_markdown(TABLE, "leave.md")[0]
    assert rag.row_sentences(table) == ["Leave. Role: Manager; Days: 22",
                                        "Leave. Role: Director; Days: 26"]


def test_sections_split_at_headings_clauses_and_tables():
    text = ("# Contract\n1. Fees\n1.1 Payment\nDue in 30 days.\n| Plan | Price |\n|---|---|\n"
            "| Basic | 10 |\n1.2 Either party may end this contract with ninety days written "
            "notice.\nSales were\n4.2 Million last year.\nSchedule A - Support\nOpen daily.")
    items = [(i.kind, i.title) for i in read_markdown(text, "contract.md")]
    assert items == [("text", "Contract > 1. Fees > 1.1 Payment"),
                     ("table", "Contract > 1. Fees > 1.1 Payment"),
                     ("text", "Contract > 1. Fees > 1.2"),
                     ("text", "Contract > Schedule A - Support")]


def test_numbered_steps_are_not_headings():
    items = read_markdown("How to start:\n1. Open the app\n2. Press Start", "help.md")
    assert len(items) == 1


def test_numbers_are_read_correctly():
    assert rag.to_number("₹1,200") == 1200
    assert rag.to_number("(300)") == -300
    assert rag.to_number("007") == "007"  # a code, not a number


@pytest.mark.parametrize("sql", ["DROP TABLE t1", "DELETE FROM t1", "UPDATE t1 SET Days = 0"])
def test_generated_sql_cannot_change_data(sql):
    db, _ = rag.to_database(read_markdown(TABLE, "leave.md"))
    with pytest.raises(sqlite3.DatabaseError):
        db.execute(sql)
    assert db.execute("SELECT sum(Days) FROM t1").fetchone() == (48,)


def test_users_read_only_the_files_they_are_allowed(tmp_path):
    docs = tmp_path / "docs"
    (docs / "hr").mkdir(parents=True)
    rules = docs / "permissions.json"
    library = rag.Library()
    for file, path in (("pay", docs / "hr/pay.md"), ("leave", docs / "leave.md")):
        library.db.execute("INSERT INTO indexed VALUES (?, ?, ?, ?, ?)",
                           ("qdrant", rag.space_for(docs), file, str(path), "x"))

    def readable(*groups):
        return sorted(rag_service.readable_files(library, "qdrant", docs, set(groups)))
    rules.write_text(json.dumps({"hr/*": ["hr"], "*": ["everyone"]}))
    assert readable("employee") == ["leave"]
    assert readable("hr") == ["leave", "pay"]
    rules.write_text("{}")  # no matching rule means hidden
    assert readable("hr") == []


def test_a_hidden_file_is_dropped_even_if_the_database_returns_it():
    class LeakyDatabase:
        def search(self, *args):
            return [{"parent": "secret-0", "text": "salary", "score": 1.0}]
    result = rag.answer(LeakyDatabase(), rag.Library(), "salary?", "space", ["public"])
    assert result["answer"] == rag.NOT_FOUND and not result["sources"]


def test_personal_data_is_masked_but_dates_are_not():
    assert rag.mask_pii("a@b.com, +91 98765 43210, 2026-04-01") == "[EMAIL], [PHONE], 2026-04-01"


def test_api_keys_are_checked_and_not_stored():
    key = rag_service.add_user("asha", ["employee"])
    assert rag_service.user_for_key(key) == "asha"
    assert rag_service.user_for_key("wrong") is None
    assert key not in rag_service.USERS_FILE.read_text()


def test_graph_finds_links_and_hides_private_ones(monkeypatch):
    monkeypatch.setattr(graph_rag, "OFFLINE", True)
    graph = graph_rag.build(graph_rag.DOCS)
    path = graph_rag.path_search(graph.view(["employee"]), "accesspolicy", "cloudnine")[0]
    assert len(path) == 3
    assert "f7" in graph.view(["audit"]) and "f7" not in graph.view(["employee"])


def test_generated_cypher_must_be_read_only():
    graph_rag.check_cypher("MATCH (n) RETURN n.name")
    with pytest.raises(ValueError):
        graph_rag.check_cypher("MATCH (n) DETACH DELETE n")
