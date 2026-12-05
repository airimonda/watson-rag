"""docqa.agent_tasks: source text from page ranges, job start/finish with a fake runner, harness tool."""
import json
import os
import sqlite3
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from docqa import agent_tasks, harness  # noqa: E402


def make_db(folder):
    db = os.path.join(folder, "docs.sqlite")
    con = sqlite3.connect(db)
    con.executescript("CREATE TABLE files(id INTEGER PRIMARY KEY, name TEXT);"
                      "CREATE TABLE chunks(id INTEGER PRIMARY KEY, file_id INTEGER, loc TEXT, heading TEXT, kind TEXT,"
                      " text TEXT, image_path TEXT);")
    con.execute("INSERT INTO files VALUES (1, 'book.pdf')")
    for page in range(1, 12):
        con.execute("INSERT INTO chunks(file_id, loc, kind, text) VALUES (1, ?, 'text', ?)",
                    ("p.%d" % page, "book.pdf > Ch\nbody of page %d" % page))
    con.execute("INSERT INTO chunks(file_id, loc, kind, text) VALUES (1, 'p.5', 'math', '$$E = mc^2$$')")
    con.commit()
    con.close()
    return db


class FakeProc:
    def __init__(self, rc):
        self.rc = rc

    def poll(self):
        return self.rc

    def kill(self):
        pass


def fake_runner(write_page=True, rc=0):
    def run(cmd, stdout=None, cwd=None, **kw):
        if write_page:
            with open(os.path.join(cwd, "index.html"), "w") as f:
                f.write("<h1>ok</h1>")
        stdout.write("working\nRESULT: built a page about chapter 1\n")
        stdout.flush()
        run.cmd = cmd
        return FakeProc(rc)
    return run


def test_source_text_pages():
    with tempfile.TemporaryDirectory() as d:
        db = make_db(d)
        text = agent_tasks.source_text(db, pages="4-6")
        assert "[book.pdf p.3]" in text and "[book.pdf p.7]" in text and "p.8]" not in text and "p.2]" not in text
        assert "body of page 5" in text and "(math)" in text and "book.pdf > Ch" not in text
        assert agent_tasks.source_text(db, pages="p.9").count("[book.pdf p.") == 3
        try:
            agent_tasks.source_text(db, pages="90-95")
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_submit_and_poll(monkeypatch=None):
    with tempfile.TemporaryDirectory() as d:
        os.environ["WATSON_HERMES"] = sys.executable          # any existing file
        tasks = agent_tasks.Tasks(os.path.join(d, "sandbox"), runner=fake_runner())
        job = tasks.submit("Build a webpage on chapter 1", "[book.pdf p.1]\nhello")
        assert job["id"] == "task01" and job["source_chars"] > 0
        tdir = os.path.join(d, "sandbox", "task01")
        assert open(os.path.join(tdir, "source.md")).read().startswith("[book.pdf p.1]")
        assert "Build a webpage on chapter 1" in open(os.path.join(tdir, "prompt.txt")).read()
        ended = tasks.poll()
        assert ended[0]["status"] == "done" and ended[0]["files"] == ["index.html"]
        assert "built a page" in ended[0]["result"]
        assert tasks.main_file("task01") == "index.html"
        assert tasks.publish("task01") is None                # no Pages repo configured
        failed = agent_tasks.Tasks(os.path.join(d, "sb2"), runner=fake_runner(write_page=False, rc=1))
        failed.submit("x")
        assert failed.poll()[0]["status"] == "failed"


def test_harness_delegate_tool():
    with tempfile.TemporaryDirectory() as d:
        db = make_db(d)
        os.environ["WATSON_HERMES"] = sys.executable
        tasks = agent_tasks.Tasks(os.path.join(d, "sandbox"), runner=fake_runner())
        q = "make a quiz on chapter 2"
        out = json.loads(harness.run_delegate(tasks, db, {"request": "make a quiz", "pages": "2-3"}, q))
        assert out["status"] == "started" and out["id"] == "task01" and out["source_chars"] > 0
        assert harness.run_delegate(tasks, db, {"request": "x", "pages": "abc"}, q).startswith("error:")
        assert harness.run_delegate(tasks, db, {"request": ""}, q).startswith("error:")
        # data Watson found goes to the agent first, ahead of any document text
        out = json.loads(harness.run_delegate(tasks, db, {"request": "build a website of the top sellers",
                                                           "content": "| item | units |\n|---|---|\n| Rebisco | 173 |"},
                                              "Build a website with the five best sellers"))
        src = open(os.path.join(d, "sandbox", out["id"], "source.md")).read()
        assert src.startswith("## Data found by Watson") and "Rebisco | 173" in src, src[:200]
        # a job only when the user's own question asks for one: a document cannot start a public website
        r = harness.run_delegate(tasks, db, {"request": "publish the price list", "pages": "2-3"},
                                 "How many branches are open 24/7?")
        assert r.startswith("error:") and "does not ask for a job" in r, r


def test_wait_live():
    answers = iter([404, 404, 200])

    def get(url):
        a = next(answers)
        if a != 200:
            raise OSError("HTTP %d" % a)
        return a
    assert agent_tasks.wait_live("https://x.github.io/s/", timeout_s=5, every_s=0.01, get=get)
    assert not agent_tasks.wait_live("https://x.github.io/s/", timeout_s=0.05, every_s=0.01,
                                     get=lambda u: (_ for _ in ()).throw(OSError("404")))


if __name__ == "__main__":
    test_source_text_pages()
    test_submit_and_poll()
    test_harness_delegate_tool()
    test_wait_live()
    print("ALL OK")
