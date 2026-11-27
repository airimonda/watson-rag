"""Turn leftover math in a SAY sentence into words, just before Piper reads it.

    to_spoken("The energy is $E = mc^2$.")   ->  "The energy is E equals mc squared."

The prompt tells the model to speak formulas in words, so this is only a safety net: LaTeX
(inside $...$, $$...$$, \\(...\\), \\[...\\], or bare commands such as \\frac), Unicode math
symbols, and ASCII operators that sit between numbers or variables.  Ordinary text is left alone:
dates, times, decimals, ranges like 2019-2020, hyphenated words, "Q3", "N/A", "and/or", prices.
"""
import re

GREEK = {
    "alpha": "alpha", "beta": "beta", "gamma": "gamma", "delta": "delta", "epsilon": "epsilon",
    "varepsilon": "epsilon", "zeta": "zeta", "eta": "eta", "theta": "theta", "vartheta": "theta",
    "iota": "iota", "kappa": "kappa", "lambda": "lambda", "mu": "mu", "nu": "nu", "xi": "xi",
    "pi": "pi", "varpi": "pi", "rho": "rho", "varrho": "rho", "sigma": "sigma", "varsigma": "sigma",
    "tau": "tau", "upsilon": "upsilon", "phi": "phi", "varphi": "phi", "chi": "chi", "psi": "psi",
    "omega": "omega",
}
UPPER_GREEK = ["Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega"]

# Unicode symbol -> words (spaces around are added by the caller where needed)
UNICODE_WORDS = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ϵ": "epsilon", "ζ": "zeta",
    "η": "eta", "θ": "theta", "ϑ": "theta", "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu",
    "µ": "micro", "ν": "nu", "ξ": "xi", "π": "pi", "ρ": "rho", "σ": "sigma", "ς": "sigma", "τ": "tau",
    "υ": "upsilon", "φ": "phi", "ϕ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega",
    "Γ": "capital gamma", "Δ": "capital delta", "Θ": "capital theta", "Λ": "capital lambda",
    "Ξ": "capital xi", "Π": "capital pi", "Σ": "capital sigma", "Φ": "capital phi", "Ψ": "capital psi",
    "Ω": "capital omega",
    "∞": "infinity", "≤": "is less than or equal to", "≥": "is greater than or equal to",
    "≠": "is not equal to", "≈": "is approximately equal to", "≃": "is approximately equal to",
    "≡": "is identical to", "∼": "is about", "∝": "is proportional to", "≪": "is much less than",
    "≫": "is much greater than", "±": "plus or minus", "∓": "minus or plus", "×": "times", "÷": "divided by",
    "−": "minus", "∂": "partial", "∇": "nabla", "∈": "is in", "∉": "is not in", "⊂": "is a subset of",
    "⊆": "is a subset of or equal to", "∪": "union", "∩": "intersection", "→": "to", "⇒": "implies",
    "⇔": "if and only if", "↔": "if and only if", "∀": "for all", "∃": "there exists", "∅": "the empty set",
    "∑": "the sum of", "∏": "the product of", "∫": "the integral of", "√": "the square root of",
    "∧": "and", "∨": "or", "¬": "not", "°": "degrees", "′": "prime", "″": "double prime",
}
SUPERSCRIPT = {"²": "squared", "³": "cubed", "⁻¹": "to the minus 1", "¹": "to the 1", "⁰": "to the 0",
               "⁴": "to the 4", "⁵": "to the 5", "⁶": "to the 6", "⁷": "to the 7", "⁸": "to the 8",
               "⁹": "to the 9", "ⁿ": "to the n"}
SUBSCRIPT = dict(zip("₀₁₂₃₄₅₆₇₈₉", "0123456789"))

FUNCTIONS = {"sin": "sine", "cos": "cosine", "tan": "tangent", "cot": "cotangent", "sec": "secant",
             "csc": "cosecant", "sinh": "hyperbolic sine", "cosh": "hyperbolic cosine",
             "tanh": "hyperbolic tangent", "arcsin": "arc sine", "arccos": "arc cosine",
             "arctan": "arc tangent", "log": "log", "ln": "natural log", "exp": "exp", "max": "max",
             "min": "min", "sup": "sup", "inf": "inf", "det": "determinant", "dim": "dimension",
             "gcd": "gcd", "deg": "degree", "ker": "kernel", "Pr": "probability", "arg": "arg"}

RELATIONS = {
    "leq": "is less than or equal to", "le": "is less than or equal to",
    "geq": "is greater than or equal to", "ge": "is greater than or equal to",
    "neq": "is not equal to", "ne": "is not equal to", "approx": "is approximately equal to",
    "equiv": "is identical to", "sim": "is about", "simeq": "is approximately equal to",
    "propto": "is proportional to", "ll": "is much less than", "gg": "is much greater than",
    "in": "is in", "notin": "is not in", "subset": "is a subset of", "subseteq": "is a subset of or equal to",
    "to": "goes to", "rightarrow": "goes to", "leftarrow": "comes from", "Rightarrow": "implies",
    "implies": "implies", "iff": "if and only if", "Leftrightarrow": "if and only if", "mapsto": "maps to",
    "forall": "for all", "exists": "there exists", "land": "and", "lor": "or", "neg": "not",
    "perp": "is perpendicular to", "parallel": "is parallel to", "cong": "is congruent to",
}
SIMPLE = {
    "times": "times", "cdot": "times", "ast": "times", "div": "divided by", "pm": "plus or minus",
    "mp": "minus or plus", "infty": "infinity", "partial": "partial", "nabla": "nabla",
    "cup": "union", "cap": "intersection", "emptyset": "the empty set", "varnothing": "the empty set",
    "ldots": "dot dot dot", "dots": "dot dot dot", "cdots": "dot dot dot", "circ": "degrees",
    "prime": "prime", "hbar": "h bar", "ell": "l", "Re": "real part", "Im": "imaginary part",
    "angle": "angle", "triangle": "triangle", "degree": "degrees", "top": "transpose",
    "dagger": "dagger", "star": "star", "bullet": "bullet", "oplus": "circle plus", "otimes": "tensor",
}
ACCENT_AFTER = {"hat": "hat", "widehat": "hat", "bar": "bar", "overline": "bar", "tilde": "tilde",
                "widetilde": "tilde", "dot": "dot", "ddot": "double dot", "underline": "underline"}
ACCENT_BEFORE = {"vec": "vector", "overrightarrow": "vector"}
TRANSPARENT = {"mathrm", "mathbf", "mathit", "mathbb", "mathcal", "mathfrak", "mathsf", "mathtt",
               "boldsymbol", "bm", "operatorname", "text", "textbf", "textit", "textrm", "mbox",
               "displaystyle", "textstyle", "scriptstyle", "left", "right", "big", "Big", "bigg",
               "Bigg", "bigl", "bigr", "limits", "nolimits", "mathop", "mathopen", "mathclose"}
SPACES = {",", ";", ":", "!", " ", "quad", "qquad", "enspace", "hspace", "phantom", "nonumber", "tag",
          "label"}
BIG_OPS = {"sum": "the sum", "prod": "the product", "int": "the integral", "oint": "the contour integral",
           "iint": "the double integral", "iiint": "the triple integral", "bigcup": "the union",
           "bigcap": "the intersection", "lim": "the limit", "limsup": "the limit superior",
           "liminf": "the limit inferior"}
ORDINAL_ROOT = {"2": "square", "3": "cube"}


def _ordinal(n):
    return {"1": "first", "2": "second", "3": "third"}.get(n, n + "th")


# ---------------------------------------------------------------- LaTeX -> words

class _Latex:
    """A small recursive reader over one LaTeX string.  It never raises: anything it does not
    know is passed through as plain text."""

    def __init__(self, s):
        self.s = s
        self.n = len(s)

    # --- reading helpers
    def skip_space(self, i):
        while i < self.n and self.s[i] in " \t\n":
            i += 1
        return i

    def arg(self, i):
        """One argument starting at i: {...} (balanced) or a single token.  Returns (text, next_i)."""
        i = self.skip_space(i)
        if i >= self.n:
            return "", i
        if self.s[i] == "{":
            depth, j = 1, i + 1
            while j < self.n and depth:
                c = self.s[j]
                if c == "\\":
                    j += 1
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                j += 1
            return self.s[i + 1:j - 1 if depth == 0 else j], j
        if self.s[i] == "\\":
            m = re.compile(r"\\([A-Za-z]+|.)").match(self.s, i)
            return m.group(0), m.end()
        return self.s[i], i + 1

    def optional(self, i):
        """[...] right after a command (as in \\sqrt[3]{x}).  Returns (text or None, next_i)."""
        j = self.skip_space(i)
        if j < self.n and self.s[j] == "[":
            k = self.s.find("]", j)
            if k > 0:
                return self.s[j + 1:k], k + 1
        return None, i

    def scripts(self, i):
        """Read any ^x / _y that follow position i (either order).  Returns (sub, sup, next_i)."""
        sub = sup = None
        while True:
            j = self.skip_space(i)
            if j < self.n and self.s[j] == "_" and sub is None:
                sub, i = self.arg(j + 1)
            elif j < self.n and self.s[j] == "^" and sup is None:
                sup, i = self.arg(j + 1)
            else:
                return sub, sup, i

    # --- the renderer
    def words(self, s=None):
        if s is not None:
            return _Latex(s).words()
        out = []
        i = 0
        s = self.s
        while i < self.n:
            c = s[i]
            if c == "\\":
                i = self.command(i, out)
            elif c == "^":
                arg, i = self.arg(i + 1)
                out.append(self.power(arg))
            elif c == "_":
                arg, i = self.arg(i + 1)
                out.append(self.subscript(arg))
            elif c in "{}":
                i += 1
            elif c == "&":
                out.append(" ")
                i += 1
            elif c == "~":
                out.append(" ")
                i += 1
            elif c == "=":
                out.append(" equals ")
                i += 1
            elif c == "+":
                out.append(" plus ")
                i += 1
            elif c == "-" or c == "−":
                out.append(" minus ")
                i += 1
            elif c == "<":
                out.append(" less than ")
                i += 1
            elif c == ">":
                out.append(" greater than ")
                i += 1
            elif c == "/":
                out.append(" over ")
                i += 1
            elif c == "*":
                out.append(" times ")
                i += 1
            elif c == "!":
                out.append(" factorial ")
                i += 1
            elif c == "'":
                out.append(" prime ")
                i += 1
            elif c == "%":
                out.append(" percent ")
                i += 1
            elif c == "|":
                j = s.find("|", i + 1)
                if j > i + 1:
                    out.append(" the absolute value of %s " % self.words(s[i + 1:j]))
                    i = j + 1
                else:
                    out.append(" bar ")
                    i += 1
            elif c in UNICODE_WORDS or c in SUPERSCRIPT or c in SUBSCRIPT:
                out.append(" %s " % (UNICODE_WORDS.get(c) or SUPERSCRIPT.get(c) or SUBSCRIPT[c]))
                i += 1
            else:
                out.append(c)
                i += 1
        return tidy("".join(out))

    def power(self, arg):
        raw = arg.strip()
        a = self.words(raw).strip()
        if raw == "2":
            return " squared "
        if raw == "3":
            return " cubed "
        if raw in ("\\circ", "∘"):
            return " degrees "
        if raw in ("'", "\\prime", "′"):
            return " prime "
        if raw in ("T", "\\top", "\\intercal"):
            return " transpose "
        if raw == "*":
            return " star "
        if not a:
            return " "
        if " " not in a:
            return " to the %s " % a
        return " to the power of %s " % a

    def subscript(self, arg):
        a = self.words(arg).strip()
        if not a:
            return " "
        if re.fullmatch(r"[A-Za-z0-9 ,]+", a) and len(a.split()) <= 3:
            return " %s " % a
        return " sub %s " % a

    def quantity(self, text):
        """Words for an operand; compound ones are announced so the reader knows where they end."""
        w = self.words(text).strip()
        return w if (" " not in w) else "the quantity " + w

    def command(self, i, out):
        s = self.s
        m = re.compile(r"\\([A-Za-z]+)\*?").match(s, i)
        if not m:  # \, \; \! \\ \{ \| and friends
            ch = s[i + 1] if i + 1 < self.n else ""
            if ch == "\\":
                out.append(", ")
            elif ch in ",;:! ":
                out.append(" ")
            elif ch in "{}":
                pass
            elif ch == "|":
                out.append(" norm ")
            elif ch in "%$&#_":
                out.append(ch)
            else:
                out.append(" ")
            return i + 2
        name, j = m.group(1), m.end()
        if name in GREEK:
            out.append(" %s " % GREEK[name])
        elif name in UPPER_GREEK:
            out.append(" capital %s " % name.lower())
        elif name in ("frac", "dfrac", "tfrac"):
            a, j = self.arg(j)
            b, j = self.arg(j)
            na, nb = self.words(a).strip(), self.words(b).strip()
            if " " in na or " " in nb:
                out.append(" the fraction %s over %s " % (na, nb))
            else:
                out.append(" %s over %s " % (na, nb))
        elif name == "binom":
            a, j = self.arg(j)
            b, j = self.arg(j)
            out.append(" %s choose %s " % (self.words(a).strip(), self.words(b).strip()))
        elif name == "sqrt":
            deg, j = self.optional(j)
            a, j = self.arg(j)
            if deg is None:
                kind = "square"
            else:
                d = self.words(deg).strip()
                kind = ORDINAL_ROOT.get(d) or "%s" % _ordinal(d)
            out.append(" the %s root of %s " % (kind, self.quantity(a)))
        elif name in BIG_OPS:
            sub, sup, j = self.scripts(j)
            lead = BIG_OPS[name]
            if name == "lim":
                lim = self.words(sub).strip() if sub else ""
                out.append(" the limit as %s of " % lim if lim else " the limit of ")
            elif sub is not None and sup is not None:
                out.append(" %s from %s to %s of " % (lead, self.words(sub).strip(), self.words(sup).strip()))
            elif sub is not None:
                sw = self.words(sub).strip()
                out.append(" %s over %s of " % (lead, sw))
            else:
                out.append(" %s of " % lead)
        elif name in FUNCTIONS:
            out.append(" %s " % FUNCTIONS[name])
            sub, sup, j = self.scripts(j)
            if sub is not None:
                out.append(self.subscript(sub))
            if sup is not None:
                out.append(self.power(sup))
        elif name in ACCENT_AFTER or name in ACCENT_BEFORE:
            a, j = self.arg(j)
            w = self.words(a).strip()
            if name in ACCENT_BEFORE:
                out.append(" %s %s " % (ACCENT_BEFORE[name], w))
            else:
                out.append(" %s %s " % (w, ACCENT_AFTER[name]))
        elif name in ("begin", "end"):
            _, j = self.arg(j)
            if name == "begin" and j < self.n and s[j] == "{":  # column spec such as {cc}
                pass
        elif name in RELATIONS:
            out.append(" %s " % RELATIONS[name])
        elif name in SIMPLE:
            out.append(" %s " % SIMPLE[name])
        elif name in ("lvert", "rvert"):
            out.append(" absolute value " if name == "lvert" else " ")
        elif name in ("lVert", "rVert", "Vert"):
            out.append(" norm ")
        elif name in ("langle", "rangle"):
            out.append(" ")
        elif name in ("lfloor", "lceil"):
            out.append(" the floor of " if name == "lfloor" else " the ceiling of ")
        elif name in ("rfloor", "rceil"):
            out.append(" ")
        elif name in ("overset", "underset", "stackrel"):
            a, j = self.arg(j)
            b, j = self.arg(j)
            out.append(" %s " % self.words(b).strip())
        elif name in SPACES:
            if name in ("tag", "label"):
                _, j = self.arg(j)
            else:
                out.append(" ")
        elif name in TRANSPARENT:
            if name in ("left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr"):
                # the delimiter that follows is read as an ordinary character; \left. is nothing
                if j < self.n and s[j] == ".":
                    j += 1
            elif name in ("displaystyle", "textstyle", "scriptstyle", "limits", "nolimits"):
                pass
            else:
                a, j = self.arg(j)
                out.append(" %s " % (a if name in ("text", "textbf", "textit", "textrm", "mbox") else self.words(a)))
        else:
            out.append(" %s " % name)  # unknown command: say its name rather than the backslash
        return j


def tidy(text):
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text


def latex_to_words(latex):
    """Words for one LaTeX formula (without its $ delimiters)."""
    return _Latex(latex).words()


# ---------------------------------------------------------------- finding math in text

# $$...$$, \[...\], \(...\) and $...$ (pandoc's rule for single $: the opening $ is followed by a
# non-space, the closing $ follows a non-space and is not followed by a digit, so prices are safe)
MATH_SPAN = re.compile(
    r"\$\$(.+?)\$\$"
    r"|\\\[(.+?)\\\]"
    r"|\\\((.+?)\\\)"
    r"|(?<![\\$\w])\$(?=[^\s$])((?:[^$\\]|\\.)+?)(?<=\S)\$(?!\d)",
    re.S)
_BARE_LATEX = re.compile(r"\\[A-Za-z]+")

_NUM = r"\d+(?:\.\d+)?"
_NOT_FRACTIONS = {"w/o", "c/o", "b/w", "s/w", "h/w", "i/o", "a/c", "n/a", "r/w", "p/s"}


def _unicode_words(text):
    text = re.sub("⁻¹|[²³¹⁰⁴-⁹ⁿ]", lambda m: " " + SUPERSCRIPT[m.group(0)] + " ", text)
    text = re.sub("[₀-₉]+", lambda m: " " + "".join(SUBSCRIPT[c] for c in m.group(0)) + " ", text)
    text = re.sub(r"(\d)\s*°\s*([CF])\b",
                  lambda m: "%s degrees %s" % (m.group(1), "Celsius" if m.group(2) == "C" else "Fahrenheit"), text)
    text = re.sub(r"(?<=\d)\s*[·⋅]\s*(?=\d|[a-zA-Z]\b)", " times ", text)
    return "".join(" %s " % UNICODE_WORDS[ch] if ch in UNICODE_WORDS else ch for ch in text)


def _ascii_words(text):
    # a sign right after = ( or a comma:  x = -5
    text = re.sub(r"(?<=[=(,]) ?-(?=\d|[a-z]\b)", " minus ", text)
    # exponents:  x^2, x^n, x^{n+1}, 10^6
    text = re.sub(r"(?<=[\w)\]])\^(?:\{([^{}]*)\}|(-?\w+))",
                  lambda m: _Latex("").power(m.group(1) if m.group(1) is not None else m.group(2)), text)
    # comparisons and equality between operands, spaced or not ("->" and "<tag>" are left alone)
    after = r"\s*(?=[\w(\-−])"
    before = r"(?<=[\w)%])\s*"
    text = re.sub(before + r"(?:<=|≤)" + after, " is less than or equal to ", text)
    text = re.sub(before + r"(?:>=|≥)" + after, " is greater than or equal to ", text)
    text = re.sub(before + r"!=" + after, " is not equal to ", text)
    text = re.sub(before + r"==?" + after, " equals ", text)
    text = re.sub(before + r"<" + after, " is less than ", text)
    text = re.sub(before + r">" + after, " is greater than ", text)
    text = re.sub(r"(?<=\d)\s*%", " percent", text)
    # plus: x+y or x + y, never "A+ student" or "C++"
    text = re.sub(r"(?<=[\w)\]])\+(?=[\w(])", " plus ", text)
    text = re.sub(r"(?<=[\w)\]])\s+\+\s+(?=[\w(])", " plus ", text)
    # minus: a spaced hyphen between numbers, single letters or brackets; x-y between lowercase letters
    text = re.sub(r"(?:(?<![\w.])%s|(?<![\w])[A-Za-z]|[)\]]) [-] (?:%s(?![\w.])|[A-Za-z](?![\w])|\()" % (_NUM, _NUM),
                  lambda m: m.group(0).replace(" - ", " minus "), text)
    text = re.sub(r"(?<![\w-])([a-z])-([a-z])(?![\w-])", r"\1 minus \2", text)
    # subscripts on a single letter:  x_i, x_{12}   (snake_case names stay as they are)
    text = re.sub(r"(?<![\w])([A-Za-z])_(?:\{([^{}]*)\}|(\w))",
                  lambda m: "%s %s" % (m.group(1), m.group(2) if m.group(2) is not None else m.group(3)), text)
    # times
    text = re.sub(r"(?<=[\w)\]]) ?\* ?(?=[\w(])", " times ", text)
    # a/b between numbers or variables, but only where it reads as a fraction
    ctx = bool(re.search(r"\b(equals|plus|minus|times|is less|is greater)\b", text))

    def frac(m):
        pair = (m.group(1) + "/" + m.group(2)).lower()
        if pair in _NOT_FRACTIONS:
            return m.group(0)
        if ctx or re.search(r"[a-z]", pair):
            return "%s over %s" % (m.group(1), m.group(2))
        return m.group(0)
    text = re.sub(r"(?<![\w/.])(%s|[a-z])\s*/\s*(%s|[a-z])(?![\w/.])" % (_NUM, _NUM), frac, text)
    return text


def to_spoken(text):
    """Return text with any math written out as words.  Plain sentences come back unchanged."""
    if not text:
        return text
    if not re.search(r"[\\$^=+<>%*/\-_]|[^\x00-\x7f]", text):
        return text   # nothing here could be math
    if "$" in text or "\\(" in text or "\\[" in text:
        def sub(m):
            body = next(g for g in m.groups() if g is not None)
            return " " + latex_to_words(body) + " "
        text = MATH_SPAN.sub(sub, text)
    if _BARE_LATEX.search(text):
        text = latex_to_words(text)
    text = _unicode_words(text)
    text = _ascii_words(text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([,.;:!?])", r"\1", text)
