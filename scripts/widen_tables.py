"""Format manuscript LaTeX tables in final_paper/ to uniform column width and \\small font."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "final_paper"
WIDTH = r"0.93\linewidth"
FILES = [
    "frozen/" + n
    for n in (
        "results_test.tex",
        "qualitative.tex",
        "order.tex",
        "errors.tex",
        "transitions.tex",
        "challenge.tex",
        "judge.tex",
        "subsets.tex",
        "challenge_sensitivity.tex",
        "state_errors.tex",
        "per_seed.tex",
        "contrasts.tex",
        "weight_sensitivity.tex",
    )
] + ["sections/ab_results.tex", "sections/appendix.tex"]
SHRINK = {"frozen/subsets.tex", "frozen/contrasts.tex", "frozen/transitions.tex"}


def widen(text, shrink=False):
    text = text.replace(r"\scriptsize", r"\small")
    if shrink:
        text = re.sub(
            r"\\begin\{tabular\}\{([^{}]*)\}",
            lambda m: r"\resizebox{" + WIDTH + r"}{!}{\begin{tabular}{" + m[1] + "}",
            text,
        )
        return text.replace(r"\end{tabular}", r"\end{tabular}}")
    text = re.sub(
        r"\\begin\{tabular\}\{([^{}]*)\}",
        lambda m: r"\begin{tabular*}{" + WIDTH + r"}{@{\extracolsep{\fill}}" + m[1] + "}",
        text,
    )
    return text.replace(r"\end{tabular}", r"\end{tabular*}")


def main():
    for name in FILES:
        path = PAPER / name
        if not path.is_file():
            continue
        text = path.read_text()
        if r"\begin{tabular*}" in text or r"\resizebox{" + WIDTH in text:
            continue
        new = widen(text, name in SHRINK)
        if new != text:
            path.write_text(new)


if __name__ == "__main__":
    main()
