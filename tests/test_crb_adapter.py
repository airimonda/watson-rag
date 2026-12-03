"""The crb adapter's guards and answer mapping, plus the answer-style switch in the harness.
No network, no model. Run: ./venv/bin/python tests/test_crb_adapter.py"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
os.environ.pop("WATSON_OFFICIAL_RUN", None)
os.environ.pop("WATSON_ANSWER_STYLE", None)

import crb_adapter  # noqa: E402
from docqa import embed, harness, llm as llm_mod, rerank, store  # noqa: E402


def test_benchmark_packs_refused():
    for pack in ("vidore_v3_hr", "vidore_v3_computer_science", "crag_task1"):
        try:
            crb_adapter.check_allowed(pack)
            raise AssertionError("benchmark pack %s was allowed" % pack)
        except PermissionError as e:
            assert "WATSON_OFFICIAL_RUN" in str(e)
        for call in (lambda: crb_adapter.do_retrieve(pack, "q", 10),
                     lambda: crb_adapter.do_ingest(pack, ROOT)):
            try:
                call()
                raise AssertionError("benchmark pack %s reached search/ingest" % pack)
            except PermissionError:
                pass
    crb_adapter.check_allowed("vidore_v3_pharmaceuticals")
    crb_adapter.check_allowed("crag_tune")
    crb_adapter.OFFICIAL_RUN = True
    try:
        crb_adapter.check_allowed("crag_task1")
    finally:
        crb_adapter.OFFICIAL_RUN = False
    print("ok benchmark packs refused unless WATSON_OFFICIAL_RUN=1")


def test_non_answers_become_idk():
    assert crb_adapter.is_non_answer(harness.REFUSAL_SENTENCE)
    for s in harness.FAILURE_SENTENCES:
        assert crb_adapter.is_non_answer(s) and crb_adapter.is_non_answer(" " + s + " ")
    assert not crb_adapter.is_non_answer("The fleet has 18 trucks.")
    assert not crb_adapter.is_non_answer("")
    print("ok refusal and failure replies map to I don't know")


def child(code, **env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("WATSON_", "CRB_"))}
    env.update(env_extra)
    return subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, 'bench'); " + code], cwd=ROOT, env=env,
                          capture_output=True, text=True)


def test_strict_index_in_adapter():
    assert store.STRICT is True
    # crb-1+<answer style>+<search>+k<prefetch>+<embedding model>+<rerank>[+vecall][+filefuse][+img][+chart]
    assert crb_adapter.VERSION == "crb-1+default+%s+k%d+%s+%s%s" % (
        (os.environ.get("WATSON_SEARCH") or "hybrid").lower(), harness.PREFETCH_K, embed.model_name(embed.resolve()),
        "llm%d" % rerank.CANDS if rerank.ENABLED else "off",
        ("+vecall" if store.default_vec_pool() is None else "") + ("+filefuse" if crb_adapter.FUSE == "file" else "")
        + ("+img" if crb_adapter.PAGE_IMAGES else "") + ("+chart" if crb_adapter.CHART_VISION else "")), crb_adapter.VERSION
    print("ok adapter runs search in strict mode and reports the answer style")


def test_version_reports_embed_model_and_rerank():
    out = child("import crb_adapter; print(crb_adapter.VERSION)").stdout.strip()
    assert re.fullmatch(r"crb-1\+default\+hybrid\+k8\+potion-base-8M\+off\+chart", out), out
    out = child("import crb_adapter; print(crb_adapter.VERSION)", WATSON_RERANK="llm", WATSON_RERANK_CANDS="20",
                WATSON_EMBED_MODEL="models/snowflake-arctic-embed-s", CRB_CHART_VISION="0").stdout.strip()
    assert out == "crb-1+default+hybrid+k8+snowflake-arctic-embed-s+llm20x400ret", out
    out = child("import crb_adapter; print(crb_adapter.VERSION)", WATSON_RERANK="llm", WATSON_VEC_POOL="all", CRB_FUSE="file",
                WATSON_RERANK_CANDS="30", WATSON_RERANK_CHARS="600", WATSON_RERANK_SCOPE="all",
                WATSON_EMBED_MODEL="models/snowflake-arctic-embed-s").stdout.strip()
    assert out == "crb-1+default+hybrid+k8+snowflake-arctic-embed-s+llm30x600+vecall+filefuse+chart", out
    print("ok version string carries the embedding model and the rerank")


class RerankFake:
    """Stands in for the shared LLM: answers the rerank prompt with the numbers of the pages named in `want`."""

    def __init__(self, want):
        self.want, self.calls = want, []

    async def complete(self, messages, plugins=None, max_tokens=700, effort=None):
        self.calls.append((messages, max_tokens, effort))
        listing = messages[1]["content"].split("PAGES:\n")[1].splitlines()
        picks = [l.split("]")[0][1:] for w in self.want for l in listing if w in l]
        return {"text": ", ".join(picks), "cost": 0.0004, "urls": [], "model": "fake"}


def test_do_retrieve_default_and_rerank():
    embed.set_embedder(None)
    saved = (crb_adapter.DATA, llm_mod._default, rerank.ENABLED, rerank.MODEL)
    rerank.MODEL = ""   # rerank on the default (fake) client instead of its own model
    try:
        with tempfile.TemporaryDirectory() as tmp:
            crb_adapter.DATA = type(saved[0])(tmp)
            conn = store.open_db(str(crb_adapter.db_of("pack")))
            for i, name in enumerate(["P__p1.md", "P__p2.md", "P__p3.md", "P__p4.md"], 1):
                conn.execute("INSERT INTO files(id, name, status) VALUES (?,?, 'ingested')", (i, name))
                store.add_chunk(conn, i, "", "", "text", "%s fee fee fee %d" % (name, i) if i < 4 else "%s fee" % name)
                store.add_chunk(conn, i, "", "", "text", "second chunk of %s about %s" % (name, "taxes" if i == 3 else "nothing"))
            conn.commit()
            conn.close()
            fake = RerankFake(["P__p4.md", "second chunk of P__p3.md"])
            llm_mod._default = fake
            plain = crb_adapter.do_retrieve("pack", "fee", 4)
            assert fake.calls == [] and plain[-1] == "P__p4", plain       # off by default: no LLM call
            rerank.ENABLED = True
            pages = crb_adapter.do_retrieve("pack", "fee", 3)
            assert pages == ["P__p4", "P__p3", "P__p1"], pages            # picks first (page text = all chunks), rest in search order
            (messages, max_tokens, effort), = fake.calls
            assert effort == "" and max_tokens == 1200 and "second chunk of P__p3.md" in messages[1]["content"]
    finally:
        crb_adapter.DATA, llm_mod._default, rerank.ENABLED, rerank.MODEL = saved
    print("ok /retrieve: no LLM by default, reranks whole pages when on")


def test_answer_style_switch():
    assert harness.ANSWER_STYLE == "default"
    assert harness.ANSWER_STYLES["default"] in harness.SYSTEM and "@@" not in harness.SYSTEM
    code = ("from docqa import harness as h; print(h.ANSWER_STYLES['complete_show'] in h.SYSTEM, "
            "h.ANSWER_STYLES['default'] in h.SYSTEM)")
    env = dict(os.environ, WATSON_ANSWER_STYLE="complete_show")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.stdout.split() == ["True", "False"], (out.stdout, out.stderr)
    env["WATSON_ANSWER_STYLE"] = "no-such-style"
    out = subprocess.run([sys.executable, "-c", "import docqa.harness"], cwd=ROOT, env=env,
                         capture_output=True, text=True)
    assert out.returncode != 0 and "WATSON_ANSWER_STYLE" in out.stderr
    print("ok answer style switch")


if __name__ == "__main__":
    test_benchmark_packs_refused()
    test_non_answers_become_idk()
    test_strict_index_in_adapter()
    test_version_reports_embed_model_and_rerank()
    test_do_retrieve_default_and_rerank()
    test_answer_style_switch()
    print("ALL OK")
