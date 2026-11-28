"""Download public arXiv reference PDFs for local research use, not redistribution."""
from pathlib import Path
from urllib.request import Request, urlopen
import shutil
import sys

PAPERS = {
    "2106.04537": "2021-can-you-learn-an-algorithm",
    "2202.05826": "2022-extrapolation-without-overthinking",
    "2506.21734": "2025-hrm",
    "2510.04871": "2025-trm",
    "2609.26487": "2026-when-recursive-models-finish-computing",
    "2609.39967": "2026-what-limits-recursive-reasoning",
    "2611.23677": "2026-simpler-trm",
}

def is_pdf(path):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return stream.read(5) == b"%PDF-"

def main():
    directory = Path(__file__).resolve().parents[1] / "papers"
    directory.mkdir(exist_ok=True)
    failed = []
    for identifier, name in PAPERS.items():
        path = directory / f"{name}.pdf"
        temporary = path.with_suffix(".pdf.part")
        if is_pdf(path):
            print(f"Already present: {path.name}")
            continue
        try:
            request = Request(f"https://arxiv.org/pdf/{identifier}", headers={"User-Agent": "AcademicReferenceDownloader/1.0"})
            with urlopen(request, timeout=90) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if not is_pdf(temporary):
                raise ValueError("Response is not a PDF")
            temporary.replace(path)
            print(f"Downloaded: {path.name}")
        except Exception as error:
            temporary.unlink(missing_ok=True)
            failed.append(identifier)
            print(f"Failed {identifier}: {error}", file=sys.stderr)
    return int(bool(failed))

if __name__ == "__main__":
    sys.exit(main())
