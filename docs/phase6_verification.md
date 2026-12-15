# Phase 6 verification record

## Phase 6 preparation

| Scope | Evidence |
| --- | --- |
| Source verified | Clean Windows clone of Phase 6 commit 1297022, built from main at 78ee716. |
| Setup and map check | A fresh Python 3.12 virtual environment installed the pinned requirements. The documented check validated manor-v1 (9 by 7), the 80-step cap, and the configured seed pools. |
| Automated tests | 105 tests and 33 subtests passed, including the default REINFORCE replay on seed 301. |
| Draft package | ZIP integrity, required files, manifest revision and all 270 outcomes checked. Local environments, caches and generated runs were excluded. |
| Report input path | The [Phase 5 report](../report/README.md) is committed with the release and is the PDF input to the packager. The archive manifest carries its path and SHA-256. |
| Held-out evidence exported | Nine final run records matched the policy hashes and seed release in the freeze. The CSV contains 270 episode outcomes. |
| Presentation file | Ten editable slides with speaker notes, rendered successfully by PowerPoint. |
| Live presentation | Member 6 records the room rehearsal and team sign-off. |
| Course submission | Member 6 records the final reviewed report, source commit and receipt after upload. |

## Integrated release candidate

- The Phase 5 report and robustness supplement are both included. The presentation adds an optional eleventh slide on the robustness experiment. The final report is the package's primary PDF and the bonus is a separate supplement.
- The integrated worktree passed the manor-v1 config check and the full suite with 108 tests and 33 subtests. Tracked Markdown files were checked for broken relative links.
- The release procedure starts from a clean clone of main. Validate the archive after it is built and preserve the source revision in the submission manifest.
