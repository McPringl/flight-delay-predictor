"""
Write the license notices for everything bundled in the Windows app into one file.

build_exe.bat runs this with the build environment's Python:
    python collect_licenses.py <output file>

Most packages include their license text. For those that don't, the text is kept in
the licenses/ folder as <package>.txt or <package>-<anything>.txt. The build stops
if a package has no text at all, so a new package can't be shipped without its notice.
"""

import re
import sys
from importlib.metadata import distributions
from pathlib import Path

EXTRA_DIR = Path(__file__).parent / "licenses"
NOT_BUNDLED = {"pip"}                       # installed in the build environment, not used by the app
NOT_PYTHON_PACKAGES = ["webview2"]          # Microsoft's window component, shipped inside pywebview
LICENSE_NAME = re.compile(r"licen[cs]e|copying|notice|authors", re.IGNORECASE)

INTRO = """THIRD-PARTY NOTICES

Flight delay chat includes the software and data listed below.
Each item stays under its own license.

DATA
- Flight records: US Bureau of Transportation Statistics, https://www.transtats.bts.gov/
- Weather data by Open-Meteo.com, https://open-meteo.com/, under CC BY 4.0
  (https://creativecommons.org/licenses/by/4.0/). Averaged by airport, month and hour.
- Airport coordinates: OpenFlights, https://openflights.org/data.html, under the Open Database
  License (https://opendatacommons.org/licenses/odbl/1-0/). Contains the airports used by this app.
"""


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").strip()


def extra_texts(name: str) -> list[str]:
    return [read(p) for p in sorted(EXTRA_DIR.glob("*.txt")) if re.fullmatch(re.escape(name) + r"(-.*)?", p.stem)]


def package_texts(dist) -> list[str]:
    paths = [f for f in dist.files or []
             if f.suffix not in (".py", ".pyc", ".pyi")
             and (LICENSE_NAME.search(f.name) or "licenses" in f.parts)]
    return [read(Path(f.locate())) for f in paths]


def main(output: Path) -> None:
    items = {f"Python {sys.version.split()[0]}": [read(Path(sys.base_prefix) / "LICENSE.txt")]}
    for dist in sorted(distributions(), key=lambda d: d.name.lower()):
        if dist.name.lower() not in NOT_BUNDLED:
            items[f"{dist.name} {dist.version}"] = package_texts(dist) + extra_texts(dist.name.lower())
    for name in NOT_PYTHON_PACKAGES:
        items[name] = extra_texts(name)

    missing = [name for name, texts in items.items() if not any(texts)]
    if missing:
        sys.exit(f"No license text for: {', '.join(missing)}. Add it to {EXTRA_DIR}.")

    sections = [INTRO, "SOFTWARE\n" + "\n".join(f"- {name}" for name in items)]
    for name, texts in items.items():
        sections.append("=" * 80 + f"\n{name}\n" + "=" * 80 + "\n\n" + "\n\n".join(dict.fromkeys(texts)))
    output.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"Wrote notices for {len(items)} items to {output}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
