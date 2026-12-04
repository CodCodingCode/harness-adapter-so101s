# Reach and approach

## Far objects: tilt the hand
- **Trigger:** the object is more than ~0.30 m (horizontally) from the nearer arm's shoulder axis. The shoulder axes
  are at left (-0.116, -0.181) and right (+0.116, -0.181).
- **Do:** grasp with the hand tilted (pitch_deg 75, else 60, else 45), and keep that pitch for the hover, the descent
  and the lift. move_tool also tilts by itself when straight down cannot reach, and says which pitch it used.
- **Evidence:** arm model with the Fin-Ray jaws open, 2026-12-03; not a real run. Reach near the table is ~0.31 m at
  pitch 90, ~0.35 at 75, ~0.38 at 60 and ~0.40 at 45. For a cube 0.32 m out (left arm, jaws open), the tool point
  goes down to 1.5 cm at pitch 75, 2.0 at 60 and 2.5 at 45.
- **Status:** unconfirmed on the real arms. Runs 20261203-160435 and 20261203-160911 gave up on that cube because of
  a wrong prompt rule ("beyond ~0.27 m: out of reach"), now removed.

## Hovering high
- **Trigger:** a hover or carry height above ~9 cm.
- **Do:** tilt the hand. With the fingers straight down the tool point reached at most ~9-10 cm above the table.
- **Evidence:** arm model with the Fin-Ray jaws, 2026-12-02; not a real run.
- **Status:** unconfirmed.
