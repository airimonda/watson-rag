"""Equations inside docx and html files, turned into LaTeX at ingest.

MarkItDown 0.1.9 (the docx/html reader) mishandles equations in two ways, measured with
tests/test_docqa_ingest.py::test_docx_equations:
  * Word's OMML is converted only when every equation carries Word's property elements; one
    equation without them (pandoc and python-docx write such files) makes its converter fail
    silently and ALL equations of the file vanish;
  * html <math> loses its structure ("a/b" becomes "ab"), and markdownify escapes underscores, so
    a converted "x_i" turns into "x\\_i", which is not a subscript.

So before MarkItDown sees the file, each equation is swapped for a plain token (letters and digits
only, which no converter touches); the equation itself is converted here, and the token is put back
afterwards as $...$ (inline) or $$...$$ (display).  Only common elements are handled: fractions,
sub/superscripts, radicals, n-ary sums and integrals, delimiters, functions, accents, matrices and
plain runs; anything else keeps its text.

    path, eqs = protect_docx(path, workdir)    # or protect_html(path, workdir)
    text = restore(markitdown(path), eqs)
"""
import os
import re
import tempfile
import zipfile
from xml.etree import ElementTree as ET

from docqa.spoken import MATH_SPAN

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
TOKEN = "WTSNMATH%dZ"
TOKEN_RE = re.compile(r"WTSNMATH(\d+)Z")

# ---------------------------------------------------------------- characters

LATEX_CHARS = {
    "α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ", "δ": r"\delta ", "ε": r"\epsilon ", "ϵ": r"\epsilon ",
    "ζ": r"\zeta ", "η": r"\eta ", "θ": r"\theta ", "ϑ": r"\vartheta ", "ι": r"\iota ", "κ": r"\kappa ",
    "λ": r"\lambda ", "μ": r"\mu ", "ν": r"\nu ", "ξ": r"\xi ", "π": r"\pi ", "ρ": r"\rho ", "σ": r"\sigma ",
    "ς": r"\varsigma ", "τ": r"\tau ", "υ": r"\upsilon ", "φ": r"\varphi ", "ϕ": r"\phi ", "χ": r"\chi ",
    "ψ": r"\psi ", "ω": r"\omega ", "Γ": r"\Gamma ", "Δ": r"\Delta ", "Θ": r"\Theta ", "Λ": r"\Lambda ",
    "Ξ": r"\Xi ", "Π": r"\Pi ", "Σ": r"\Sigma ", "Φ": r"\Phi ", "Ψ": r"\Psi ", "Ω": r"\Omega ",
    "∞": r"\infty ", "≤": r"\leq ", "≥": r"\geq ", "≠": r"\neq ", "≈": r"\approx ", "≡": r"\equiv ",
    "∼": r"\sim ", "∝": r"\propto ", "≪": r"\ll ", "≫": r"\gg ", "±": r"\pm ", "∓": r"\mp ", "×": r"\times ",
    "÷": r"\div ", "⋅": r"\cdot ", "·": r"\cdot ", "∙": r"\cdot ", "−": "-", "∂": r"\partial ", "∇": r"\nabla ",
    "∈": r"\in ", "∉": r"\notin ", "⊂": r"\subset ", "⊆": r"\subseteq ", "∪": r"\cup ", "∩": r"\cap ",
    "→": r"\to ", "←": r"\leftarrow ", "↔": r"\leftrightarrow ", "⇒": r"\Rightarrow ", "⇔": r"\Leftrightarrow ",
    "∀": r"\forall ", "∃": r"\exists ", "∅": r"\emptyset ", "∑": r"\sum ", "∏": r"\prod ", "∫": r"\int ",
    "∬": r"\iint ", "∭": r"\iiint ", "∮": r"\oint ", "√": r"\sqrt ", "∧": r"\wedge ", "∨": r"\vee ",
    "¬": r"\neg ", "…": r"\ldots ", "⋯": r"\cdots ", "°": r"^\circ ", "′": "'", "″": "''", "ℝ": r"\mathbb{R}",
    "ℕ": r"\mathbb{N}", "ℤ": r"\mathbb{Z}", "ℚ": r"\mathbb{Q}", "ℂ": r"\mathbb{C}", "∘": r"\circ ",
    "⊗": r"\otimes ", "⊕": r"\oplus ", "⟨": r"\langle ", "⟩": r"\rangle ", "‖": r"\| ", "ℓ": r"\ell ",
    "ℏ": r"\hbar ", "⋂": r"\bigcap ", "⋃": r"\bigcup ",
}
PLAIN_ESCAPE = {"{": r"\{", "}": r"\}", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$", "_": r"\_"}
NARY = {"∑": r"\sum", "∏": r"\prod", "∫": r"\int", "∬": r"\iint", "∭": r"\iiint", "∮": r"\oint",
        "⋃": r"\bigcup", "⋂": r"\bigcap"}
FUNC_NAMES = {"sin", "cos", "tan", "cot", "sec", "csc", "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan",
              "log", "ln", "exp", "max", "min", "sup", "inf", "lim", "det", "dim", "gcd", "ker", "arg"}
ACCENTS = {"̂": r"\hat", "^": r"\hat", "¯": r"\bar", "̄": r"\bar", "̃": r"\tilde", "~": r"\tilde",
           "→": r"\vec", "⃗": r"\vec", "˙": r"\dot", "̇": r"\dot", "¨": r"\ddot", "̈": r"\ddot"}


def latex_text(s):
    out = []
    for ch in s:
        if ch in LATEX_CHARS:
            out.append(LATEX_CHARS[ch])
        elif ch in PLAIN_ESCAPE:
            out.append(PLAIN_ESCAPE[ch])
        elif ch == " ":
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------- OMML -> LaTeX

def _local(el):
    return el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""


def _child(el, name):
    for c in el:
        if _local(c) == name:
            return c
    return None


def _val(el, name, default=None):
    """The m:val of the property element `name` inside el's m:*Pr, if any."""
    for pr in el:
        if _local(pr).endswith("Pr"):
            for p in pr:
                if _local(p) == name:
                    return p.get("{%s}val" % M_NS, p.get("val", default))
    return default


def _flag(el, name):
    v = _val(el, name)
    return v is not None and v not in ("0", "false", "off")


def _group(latex):
    return "{%s}" % latex.strip() if latex.strip() else "{}"


def _atom(latex):
    """A script base or argument: braces only when it is more than one symbol."""
    latex = latex.strip()
    return latex if re.fullmatch(r"[A-Za-z0-9]|\\[A-Za-z]+", latex) else _group(latex)


def omml_to_latex(el):
    """LaTeX for an OMML element (an m:oMath, or any element inside one).  Never raises."""
    try:
        return _omml(el).strip()
    except Exception:  # unknown shapes: keep whatever text the element holds
        return latex_text("".join(el.itertext())).strip()


def _kids(el, skip_pr=True):
    return "".join(_omml(c) for c in el if not (skip_pr and _local(c).endswith("Pr")))


def _arg(el, name):
    c = _child(el, name)
    return _kids(c).strip() if c is not None else ""


def _omml(el):
    t = _local(el)
    if t == "r":
        # plain (non-italic) text such as "sin" or units
        text = "".join(c.text or "" for c in el if _local(c) == "t")
        plain = _val(el, "sty") == "p" or _val(el, "nor") is not None
        if plain and len(text) > 1 and text.isalpha():
            return r"\mathrm{%s}" % text if text not in FUNC_NAMES else "\\%s " % text
        return latex_text(text)
    if t == "f":
        num, den = _arg(el, "num"), _arg(el, "den")
        kind = _val(el, "type", "bar")
        if kind in ("lin", "skw"):
            return "%s/%s" % (_group(num), _group(den))
        if kind == "noBar":
            return r"\binom%s%s" % (_group(num), _group(den))
        return r"\frac%s%s" % (_group(num), _group(den))
    if t == "sSup":
        return "%s^%s" % (_atom(_arg(el, "e")), _atom(_arg(el, "sup")))
    if t == "sSub":
        return "%s_%s" % (_atom(_arg(el, "e")), _atom(_arg(el, "sub")))
    if t == "sSubSup":
        return "%s_%s^%s" % (_atom(_arg(el, "e")), _atom(_arg(el, "sub")), _atom(_arg(el, "sup")))
    if t == "sPre":
        return "{}_%s^%s%s" % (_group(_arg(el, "sub")), _group(_arg(el, "sup")), _group(_arg(el, "e")))
    if t == "rad":
        body = _group(_arg(el, "e"))
        if _flag(el, "degHide"):
            return r"\sqrt%s" % body
        deg = _arg(el, "deg")
        return (r"\sqrt[%s]%s" % (deg, body)) if deg else r"\sqrt%s" % body
    if t == "nary":
        chr_ = _val(el, "chr", "∫")
        op = NARY.get(chr_, latex_text(chr_) if chr_ else r"\int")
        out = op
        if not _flag(el, "subHide") and _arg(el, "sub"):
            out += "_%s" % _atom(_arg(el, "sub"))
        if not _flag(el, "supHide") and _arg(el, "sup"):
            out += "^%s" % _atom(_arg(el, "sup"))
        return "%s %s" % (out, _arg(el, "e"))
    if t == "d":
        beg, end = _val(el, "begChr", "("), _val(el, "endChr", ")")
        sep = _val(el, "sepChr", "|")

        def delim(ch, left):
            if ch in ("", None):
                return "."
            return {"{": r"\{", "}": r"\}", "‖": r"\|", "⟨": r"\langle", "⟩": r"\rangle",
                    "⌊": r"\lfloor", "⌋": r"\rfloor", "⌈": r"\lceil", "⌉": r"\rceil"}.get(ch, ch)
        parts = [_kids(e).strip() for e in el if _local(e) == "e"]
        return r"\left%s %s \right%s" % (delim(beg, True), (" %s " % delim(sep, True)).join(parts), delim(end, False))
    if t == "func":
        name = _arg(el, "fName")
        name = name.replace("\\mathrm{", "").replace("}", "").strip()
        bare = re.sub(r"[\s\\]", "", name)
        body = _arg(el, "e")
        if bare in FUNC_NAMES:
            return "\\%s %s" % (bare, body)
        return r"\operatorname{%s} %s" % (name, body) if name else body
    if t == "acc":
        chr_ = _val(el, "chr", "̂")
        return "%s%s" % (ACCENTS.get(chr_, r"\hat"), _group(_arg(el, "e")))
    if t == "bar":
        cmd = r"\underline" if _val(el, "pos") == "bot" else r"\overline"
        return "%s%s" % (cmd, _group(_arg(el, "e")))
    if t == "limLow":
        base, lim = _arg(el, "e"), _arg(el, "lim")
        bare = re.sub(r"[\s\\]|mathrm|[{}]", "", base)
        if bare in FUNC_NAMES:
            return "\\%s_%s" % (bare, _group(lim))
        return r"\underset%s%s" % (_group(lim), _group(base))
    if t == "limUpp":
        return r"\overset%s%s" % (_group(_arg(el, "lim")), _group(_arg(el, "e")))
    if t == "groupChr":
        return _arg(el, "e")
    if t == "m":
        rows = []
        for mr in el:
            if _local(mr) == "mr":
                rows.append(" & ".join(_kids(e).strip() for e in mr if _local(e) == "e"))
        return r"\begin{matrix} %s \end{matrix}" % r" \\ ".join(rows)
    if t == "eqArr":
        rows = [_kids(e).strip() for e in el if _local(e) == "e"]
        return r"\begin{aligned} %s \end{aligned}" % r" \\ ".join(rows)
    if t in ("phant", "box", "borderBox"):
        return _arg(el, "e")
    # oMath, oMathPara, e, num, den, ... and anything unknown: the children in order
    return _kids(el)


# ---------------------------------------------------------------- MathML -> LaTeX

def mathml_to_latex(node):
    """LaTeX for a MathML element (a BeautifulSoup tag).  An x-tex annotation wins when present."""
    try:
        for a in node.find_all("annotation"):
            if "tex" in (a.get("encoding") or "").lower():
                return a.get_text().strip()
        return _mml(node).strip()
    except Exception:
        return latex_text(node.get_text(" ", strip=True))


def _mml_kids(node):
    return [c for c in node.children if getattr(c, "name", None)]


def _mml(node):
    if not getattr(node, "name", None):
        return latex_text(str(node).strip())
    t = node.name.split(":")[-1].lower()
    kids = _mml_kids(node)
    k = lambda i: _group(_mml(kids[i])) if i < len(kids) else "{}"
    a = lambda i: _atom(_mml(kids[i])) if i < len(kids) else "{}"
    if t in ("mi", "mn", "mo", "mtext", "ms"):
        text = node.get_text().strip()
        if t == "mi" and len(text) > 1 and text.isalpha():
            return "\\%s " % text if text in FUNC_NAMES else r"\mathrm{%s}" % text
        if t == "mo" and text in NARY:
            return NARY[text] + " "
        return latex_text(text)
    if t == "mfrac":
        return r"\frac%s%s" % (k(0), k(1))
    if t == "msup":
        return "%s^%s" % (a(0), a(1))
    if t == "msub":
        return "%s_%s" % (a(0), a(1))
    if t == "msubsup":
        return "%s_%s^%s" % (a(0), a(1), a(2))
    if t in ("munder", "munderover", "mover"):
        base = _mml(kids[0]).strip() if kids else ""
        if base in NARY.values() or base.strip() in NARY:
            base = NARY.get(base.strip(), base)
            if t == "munder":
                return "%s_%s" % (base, k(1))
            if t == "mover":
                return "%s^%s" % (base, k(1))
            return "%s_%s^%s" % (base, k(1), k(2))
        if t == "munder":
            return r"\underset%s%s" % (k(1), k(0))
        if t == "mover":
            acc = _mml(kids[1]).strip() if len(kids) > 1 else ""
            return ("%s%s" % (ACCENTS[acc], k(0))) if acc in ACCENTS else r"\overset%s%s" % (k(1), k(0))
        return r"\underset%s{\overset%s%s}" % (k(1), k(2), k(0))
    if t == "msqrt":
        return r"\sqrt%s" % _group("".join(_mml(c) for c in kids))
    if t == "mroot":
        return r"\sqrt[%s]%s" % (_mml(kids[1]).strip() if len(kids) > 1 else "", k(0))
    if t == "mfenced":
        beg, end = node.get("open", "("), node.get("close", ")")
        sep = (node.get("separators") or ",")[:1]
        return r"\left%s %s \right%s" % (beg, (" %s " % sep).join(_mml(c) for c in kids), end)
    if t == "mtable":
        rows = [" & ".join(_mml(c) for c in _mml_kids(r)) for r in kids]
        return r"\begin{matrix} %s \end{matrix}" % r" \\ ".join(rows)
    if t in ("annotation", "annotation-xml"):
        return ""
    return "".join(_mml(c) if getattr(c, "name", None) else latex_text(str(c).strip()) for c in node.children)


# ---------------------------------------------------------------- swap equations for tokens and back

class Equations:
    """The equations pulled out of one file: token number -> (latex, display)."""

    def __init__(self):
        self.items = []

    def add(self, latex, display):
        self.items.append((latex, display))
        return TOKEN % (len(self.items) - 1)


def restore(text, eqs):
    """Put the equations back where their tokens are, as $...$ or $$...$$."""
    def back(m):
        i = int(m.group(1))
        if i >= len(eqs.items):
            return m.group(0)
        latex, display = eqs.items[i]
        return "\n\n$$%s$$\n\n" % latex if display else "$%s$" % latex
    return unescape_math(TOKEN_RE.sub(back, text))


def unescape_math(text):
    """markdownify writes x_i as x\\_i; inside a $...$ formula that must be x_i again."""
    def fix(m):
        return m.group(0).replace("\\_", "_").replace("\\*", "*")
    return MATH_SPAN.sub(fix, text)


def _xmlns(root_tag):
    return " ".join('xmlns:%s="%s"' % kv for kv in re.findall(r'xmlns:(\w+)="([^"]+)"', root_tag))


def _protect_part(xml, eqs):
    """Replace every equation in one word/*.xml string.  Returns the new string."""
    root = re.search(r"<(?:\w+:)?document\b[^>]*>|<(?:\w+:)?(?:footnotes|endnotes)\b[^>]*>", xml)
    if not root or M_NS not in xml:
        return xml
    prefixes = dict((v, k) for k, v in re.findall(r'xmlns:(\w+)="([^"]+)"', root.group(0)))
    mp, wp = prefixes.get(M_NS), prefixes.get(W_NS, "w")
    if not mp:
        return xml
    decl = _xmlns(root.group(0))

    def convert(span, display):
        try:
            el = ET.fromstring("<root %s>%s</root>" % (decl, span))
            math = el[0]
            if _local(math) == "oMathPara":  # one paragraph can hold several equations
                parts = [omml_to_latex(c) for c in math if _local(c) == "oMath"]
                latex = r" \\ ".join(p for p in parts if p)
            else:
                latex = omml_to_latex(math)
        except ET.ParseError:
            latex = latex_text(" ".join(re.findall(r"<%s:t[^>]*>([^<]*)</%s:t>" % (mp, mp), span)))
        return "<%s:r><%s:t>%s</%s:t></%s:r>" % (wp, wp, eqs.add(latex, display), wp, wp) if latex else ""

    para = re.compile(r"<%s:oMathPara\b[^>]*>.*?</%s:oMathPara>" % (mp, mp), re.S)
    xml = para.sub(lambda m: convert(m.group(0), True), xml)
    one = re.compile(r"<%s:oMath\b[^>]*>.*?</%s:oMath>" % (mp, mp), re.S)
    return one.sub(lambda m: convert(m.group(0), False), xml)


def protect_docx(path, workdir):
    """Copy of the docx with every equation swapped for a token.  Returns (path, Equations);
    the original path and no equations when the file holds none."""
    eqs = Equations()
    with zipfile.ZipFile(path) as z:
        names = [n for n in ("word/document.xml", "word/footnotes.xml", "word/endnotes.xml") if n in z.namelist()]
        parts = {n: z.read(n).decode("utf-8", "replace") for n in names}
        if not any(M_NS in x for x in parts.values()):
            return path, eqs
        out = os.path.join(tempfile.mkdtemp(dir=workdir), os.path.basename(path))
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zo:
            zo.comment = z.comment
            for info in z.infolist():
                data = z.read(info.filename)
                if info.filename in parts:
                    data = _protect_part(parts[info.filename], eqs).encode("utf-8")
                zo.writestr(info.filename, data)
    return out, eqs


def protect_html(path, workdir):
    """Copy of the html with every <math>, KaTeX span and MathJax script swapped for a token."""
    from bs4 import BeautifulSoup

    raw = open(path, "rb").read()
    text = raw.decode("utf-8", "replace")
    if not re.search(r"<math\b|math/tex", text, re.I):
        return path, Equations()
    eqs = Equations()
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup.find_all(["span", "div"], class_=re.compile(r"\bkatex(-display)?\b")):
        if tag.parent is None:
            continue
        math = tag.find("math")
        if math is not None:
            display = math.get("display") == "block" or "katex-display" in (tag.get("class") or [])
            tag.replace_with(eqs.add(mathml_to_latex(math), display))
    for tag in soup.find_all("script", type=re.compile(r"math/tex")):
        tag.replace_with(eqs.add(tag.get_text().strip(), "mode=display" in (tag.get("type") or "")))
    for math in soup.find_all("math"):
        if math.parent is not None:
            math.replace_with(eqs.add(mathml_to_latex(math), math.get("display") == "block"))
    if not eqs.items:
        return path, eqs
    out = os.path.join(tempfile.mkdtemp(dir=workdir), os.path.basename(path))
    with open(out, "w", encoding="utf-8") as f:
        f.write(str(soup))
    return out, eqs
