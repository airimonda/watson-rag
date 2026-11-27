"""docqa.spoken: the safety net that turns leftover math in a SAY sentence into words before Piper.
Run: ./venv/bin/python tests/test_docqa_spoken.py"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from docqa.spoken import to_spoken
from docqa.speak import Speaker


def eq(src, want):
    got = to_spoken(src)
    assert got == want, "\n  src : %r\n  got : %r\n  want: %r" % (src, got, want)


def test_latex_in_dollars():
    eq("The energy is $E = mc^2$.", "The energy is E equals mc squared.")
    eq("It is $\\frac{a}{b}$ overall.", "It is a over b overall.")
    eq("Use $x^n$, $x^2$, $x^3$ and $e^{-x}$.", "Use x to the n, x squared, x cubed and e to the power of minus x.")
    eq("Sum $\\sum_i x_i$.", "Sum the sum over i of x i.")
    eq("The total is $\\sum_{i=1}^{n} x_i$.", "The total is the sum from i equals 1 to n of x i.")
    eq("$$\\int_0^1 f(x)\\,dx = \\frac{1}{2}$$", "the integral from 0 to 1 of f(x) dx equals 1 over 2")
    eq("\\(\\sqrt{x+1}\\) and \\(\\sqrt[3]{8}\\)", "the square root of the quantity x plus 1 and the cube root of 8")
    eq("$\\alpha \\leq \\beta$ and $\\gamma \\geq 0$ and $a \\neq b$ and $a \\approx b$",
       "alpha is less than or equal to beta and gamma is greater than or equal to 0 and a is not equal to b "
       "and a is approximately equal to b")
    eq("$a \\times b$, $a \\cdot b$, $\\pm 1$, $\\infty$", "a times b, a times b, plus or minus 1, infinity")
    eq("$\\mathbb{R}^n$ and $\\mathbf{x}_i$ and $\\hat{y}$", "R to the n and x i and y hat")
    eq("$\\lim_{x \\to 0} \\frac{\\sin x}{x} = 1$", "the limit as x goes to 0 of the fraction sine x over x equals 1")
    eq("$|x| \\leq 1$", "the absolute value of x is less than or equal to 1")
    eq("$\\binom{n}{k}$", "n choose k")
    print("ok latex in dollars")


def test_bare_latex_and_unicode():
    eq("\\frac{a+b}{c}", "the fraction a plus b over c")
    eq("\\Delta x \\to 0", "capital delta x goes to 0")
    eq("E ≈ 5 ± 2", "E is approximately equal to 5 plus or minus 2")
    eq("π r² ≈ 3.14", "pi r squared is approximately equal to 3.14")
    eq("α ≤ β and x ≥ 0", "alpha is less than or equal to beta and x is greater than or equal to 0")
    eq("√x and t ∈ S", "the square root of x and t is in S")
    eq("25°C and 90°", "25 degrees Celsius and 90 degrees")
    print("ok bare latex and unicode")


def test_ascii_operators():
    eq("x = 5 and y=7", "x equals 5 and y equals 7")
    eq("2 + 3 = 5", "2 plus 3 equals 5")
    eq("x^2 + y^2 = r^2", "x squared plus y squared equals r squared")
    eq("10^6 people", "10 to the 6 people")
    eq("a/b and x / y", "a over b and x over y")
    eq("5 - 3 = 2", "5 minus 3 equals 2")
    eq("x - y", "x minus y")
    eq("x = -5.", "x equals minus 5.")
    eq("a < b and c > d", "a is less than b and c is greater than d")
    eq("a <= b, c>=d, e != f", "a is less than or equal to b, c is greater than or equal to d, e is not equal to f")
    eq("growth of 50% and 3.5%", "growth of 50 percent and 3.5 percent")
    eq("5 * 3", "5 times 3")
    eq("x_1 and x_{12}", "x 1 and x 12")
    eq("f(x) = 2x + 1", "f(x) equals 2x plus 1")
    print("ok ascii operators")


def test_ordinary_text_is_untouched():
    for s in [
        "Hello world.",
        "On 12/05/2024 at 10:30 the Q3 result was 3.14 for 2019-2020.",
        "COVID-19, well-known, e-mail, the x-axis and a T-shirt.",
        "A+ students and C++ and C# code.",
        "and/or, N/A, I/O, km/h, w/o, 24/7 and 1/2 cup.",
        "Cost is $5 and $10 each.", "It costs $5-$10.", "Revenue - Q3 was up.",
        "Dr. Smith's 3rd visit: pages 4-7.", "A -> B", "snake_case_name stays.",
        "Revenue was $1,200.50 in Q3 2025 (up 4.5 points).",
    ]:
        eq(s, s)
    print("ok ordinary text untouched")


def test_never_raises_on_junk():
    for s in ["$", "$$", "\\frac{", "\\frac{a}", "^", "_{", "x^{", "\\sqrt[", "{{}}", "$\\begin{matrix} a & b \\\\ c & d \\end{matrix}$",
              "\\unknowncommand{x}", "", "   "]:
        to_spoken(s)
    print("ok junk does not raise")


def test_speaker_speaks_words_but_reports_the_text():
    spoken, events = [], []

    def synth(text):
        spoken.append(text)
        return 22050, b"\0\0"
    sp = Speaker(synth=synth, play=lambda rate, pcm: None, on_event=events.append)
    sp.say("The energy is $E = mc^2$.")
    t0 = time.time()
    while sp.busy and time.time() - t0 < 5:
        time.sleep(0.01)
    assert spoken == ["The energy is E equals mc squared."], spoken
    assert any(e["state"] == "start" and e["text"] == "The energy is $E = mc^2$." for e in events)
    print("ok speaker normalises before synthesis")


if __name__ == "__main__":
    test_latex_in_dollars()
    test_bare_latex_and_unicode()
    test_ascii_operators()
    test_ordinary_text_is_untouched()
    test_never_raises_on_junk()
    test_speaker_speaks_words_but_reports_the_text()
    print("ALL OK")
