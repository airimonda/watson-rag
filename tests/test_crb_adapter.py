"""The crb adapter's guards and answer mapping, plus the answer-style switch in the harness.
No network, no model. Run: ./venv/bin/python tests/test_crb_adapter.py"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
os.environ.pop("WATSON_OFFICIAL_RUN", None)
os.environ.pop("WATSON_ANSWER_STYLE", None)

import crb_adapter  # noqa: E402
from docqa import harness, store  # noqa: E402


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


def test_strict_index_in_adapter():
    assert store.STRICT is True
    assert crb_adapter.VERSION == "crb-1+default+%s+k%d%s" % (
        (os.environ.get("WATSON_SEARCH") or "hybrid").lower(), harness.PREFETCH_K,
        "+img" if crb_adapter.PAGE_IMAGES else ""), crb_adapter.VERSION
    print("ok adapter runs search in strict mode and reports the answer style")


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
    test_answer_style_switch()
    print("ALL OK")
