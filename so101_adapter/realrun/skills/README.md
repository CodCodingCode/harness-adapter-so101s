# SO-101 real-robot skill library

What has been learned about THIS robot (two SO-101 arms with Fin-Ray grippers, an overhead camera and two wrist
cameras, no depth camera) lives here as notes. The system prompt only describes the robot and its functions. How to
do things well lives here, the way ASPIRE keeps it in `.claude/skills/iterative-debugging/skills/`.

Every `.md` file in this folder except this README is put into every ASPIRE and CaP-X run's prompt as the skill
library. `proposed/` is not.

## How an entry gets here

```
run writes proposals   ->   the user reviews   ->   promoted into a topic file here
(proposed/<run>.md)          (approve / edit / reject)
```

- After every ASPIRE program run, the run's model writes notes from that run only into `proposed/<run folder>.md`,
  each as trigger, what to do, and evidence (what happened in that run). Nothing in `proposed/` reaches a later run.
- After every run that the independent check (`runs/real/<run>/verify.json`, tools/verify.py) does not pass, a
  second Claude that did not run it reviews the log and writes `proposed/<run folder>.review.md`: what happened,
  the root cause, and changes per skill file with evidence (realrun/review.py; `SO101_REVIEW=0` turns it off).
  Same rule: nothing there reaches a run until promoted.
- An entry moves into a topic file only with the user's OK.
- Every entry carries its evidence and a status:
  - **confirmed**: a live run that used it succeeded. Name the run folder(s) under `runs/real/`.
  - **unconfirmed**: from a model measurement or written by hand; not yet seen to work on the real arms.
- When a run contradicts an entry, change or delete it and name the run.
- No limits and no "give up" rules. An entry says what worked; the robot's own checks say what is impossible
  (a refused move says why).
- Beside any reach or clearance figure, say what the gripper held (ASPIRE's rule).
