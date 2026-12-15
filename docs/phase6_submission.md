# Phase 6 presentation and submission

Member 6 leads the release and coordinates the presentation. Member 2 verifies the committed project from a fresh clone, records the test results, and checks the final archive. Member 4 hands over the reviewed Phase 5 report.

| Deliverable | Evidence | Status |
| --- | --- | --- |
| Source code and run instructions | [README](../README.md) and [verification record](phase6_verification.md) | Ready for the final report handoff |
| Game visualization and demo | [Controls, captured replay and screenshots](phase4_demo.md) | Ready |
| Final written report | [Phase 5 outline](../report/README.md) | Awaiting the reviewed report |
| Contribution log | [Evidence by member](../report/contribution_log.md) | Evidence collected. Each member confirms their final entry before submission. |
| Presentation and individual questions | [PowerPoint](../presentation/haunted_house_escape.pptx) and [rehearsal guide](../presentation/rehearsal.md) | Materials ready. The live team rehearsal is pending. |

## Release verification

1. Confirm the final repository revision and run the [Windows setup and verification commands](../README.md#setup-and-verification) in a clean clone.
2. Open manual play and replay REINFORCE on seed 301. The documented replay escapes in 16 moves with +94 return. Keep the [recorded Q-learning replay](../artifacts/phase4/q-learning-replay.gif) available if the live demo is interrupted.
3. Review the [held-out results](../experiments/results/final/results.md) and [episode evidence](../experiments/results/final/episode_outcomes.csv). Use the [experiment branch index](https://github.com/advanced-team1/advanced-ml-rl-game/blob/docs/reinforce-experiment-index/report/reinforce_experiments.md) for development experiments cited in the report.
4. Check the presentation and contribution table against the actual contributors. Confirm the team size and deadline with the instructor. The handout names five members and prints 12 December 2025. The internal project plan has six members and a December 2026 schedule.

## Build the archive

Build from the commit that the team intends to submit. The command includes committed files and records the source revision in the package manifest.

```powershell
py -3.12 scripts/package_submission.py --draft
```

The draft is for verification and rehearsal while Phase 5 is in progress. When the reviewed report arrives, use its actual path.

```powershell
py -3.12 scripts/package_submission.py --report "C:\path\to\Haunted House Escape - Final Report.pdf"
```

The final command writes `dist/haunted-house-submission.zip`. The manifest records the report path and SHA-256. Open the archive and check the report, source code, run instructions, demo evidence, and contribution log before upload.

## Record submission

| Item | Record to capture |
| --- | --- |
| Final report | Reviewed file and date of Member 4's handoff |
| Final source | Commit from the submission manifest |
| Presentation | Presenter names and rehearsal sign-off |
| Course submission | Confirmed team size, official deadline, designated channel, upload time and receipt |
