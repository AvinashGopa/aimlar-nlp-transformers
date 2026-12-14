"""Small helpers shared by the NLP-course graphical abstracts (on top of ga_common)."""
import json
import html as _html
from ga_common import *


def js_data(name):
    """window.X = {...}; data files written by the precompute scripts (docs/assets/<name>.js)."""
    s = (ROOT / "docs" / "assets" / f"{name}.js").read_text(encoding="utf-8")
    i = s.index("{")
    j = s.rstrip().rstrip(";").rindex("}") + 1
    return json.loads(s[i:j])


def e(x):
    return _html.escape(str(x))


def n(x):
    """Thousands separator for ints (or numeric strings)."""
    return f"{int(str(x).replace(',', '')):,}"


def num(x):
    return float(str(x).replace(",", ""))


def fw(px, frac=0.75):
    """Figure width in inches so that matplotlib points render at about 1/frac CSS px each in a box px wide."""
    return px * frac / 72


# CSS shared by the NLP graphics (adds to ga_common.BASE_CSS)
NLP_CSS = f"""
.q {{ font-size: 15.5px; line-height: 1.38; margin-bottom: 6px; }}
.cap {{ font-size: 14px; line-height: 1.36; margin-top: 3px; }}
h4 {{ font-size: 15px; color: {INK}; margin: 7px 0 2px; }}
.note {{ margin-top: 7px; padding: 6px 10px; background: #FBF6E6; border-left: 4px solid {GOLD}; font-size: 14px; line-height: 1.36; }}
.also {{ margin-top: 8px; padding: 7px 11px; background: #F4F6F5; font-size: 14px; line-height: 1.42; }}
.take {{ border-color: {GREEN}; border-width: 1.6px; }}
.take p {{ font-size: 16px; line-height: 1.45; }}
.kv td {{ font-size: 14.3px; padding: 3.5px 0; border-bottom: 1px solid #E8ECEA; vertical-align: top; line-height: 1.3; }}
.kv td:first-child {{ color: {GREY}; padding-right: 8px; }}
.kv td:last-child {{ font-weight: 700; text-align: right; white-space: nowrap; }}
.mono {{ font-family: Menlo, "SF Mono", Consolas, monospace; }}
.f {{ font-family: "Times New Roman", Times, serif; font-style: italic; font-size: 17px; }}
.formula {{ font-size: 15px; padding: 5px 9px; background: #F4F6F5; margin: 5px 0; line-height: 1.35; }}
.arrow {{ display: flex; align-items: center; justify-content: center; }}
"""
