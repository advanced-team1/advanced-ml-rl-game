"""Archive the committed project with a reviewed report or as a draft for rehearsal."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--report", type=Path, help="reviewed final report (PDF or Word)")
    mode.add_argument("--draft", action="store_true", help="build a rehearsal archive while the report is pending")
    parser.add_argument("--out", type=Path, help="output ZIP path")
    args = parser.parse_args()

    report = args.report
    if report is not None and (not report.is_file() or report.suffix.lower() not in {".pdf", ".docx"}):
        parser.error("--report must point to a PDF or DOCX file")
    if report is not None and report.stat().st_size == 0:
        parser.error("--report must contain a reviewed report")

    name = "haunted-house-submission-draft.zip" if args.draft else "haunted-house-submission.zip"
    output = (args.out or ROOT / "dist" / name).resolve()
    if output.exists():
        parser.error(f"{output} already exists. Choose another --out path.")

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = {
        "project": "Haunted House Escape",
        "source_commit": revision,
        "status": "draft_pending_report" if args.draft else "includes_report",
        "report": None,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        archive_path = Path(directory) / name
        subprocess.run(
            ["git", "archive", "--format=zip", "-o", str(archive_path), revision],
            cwd=ROOT, check=True,
        )
        with ZipFile(archive_path, "a", compression=ZIP_DEFLATED) as archive:
            if report is not None:
                data = report.read_bytes()
                files = set(archive.namelist())
                target = "report/Haunted House Escape - Final Report" + report.suffix.lower()
                resolved_report = report.resolve()
                if resolved_report.is_relative_to(ROOT):
                    relative = resolved_report.relative_to(ROOT).as_posix()
                    if relative in files:
                        target = relative
                if target in files:
                    if archive.read(target) != data:
                        parser.error(f"{target} differs from the committed report. Commit the reviewed version first.")
                else:
                    archive.writestr(target, data)
                manifest["report"] = {"path": target, "sha256": hashlib.sha256(data).hexdigest()}
            archive.writestr("submission_manifest.json", json.dumps(manifest, indent=2) + "\n")
        archive_path.rename(output)
    print(f"{output} ({manifest['status']})")


if __name__ == "__main__":
    main()
