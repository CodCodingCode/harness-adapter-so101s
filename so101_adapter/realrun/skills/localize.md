# Finding where things are

## Overhead positions are about 1 cm off; wrist cameras are closer
- **Do:** find the object with the overhead camera, then measure it again with the wrist camera after hovering above
  it (refine() for coloured objects, or locate(..., camera="<arm>_wrist")) before a precise grasp.
- **Evidence:** written by hand on 2026-12-01: overhead within ~1 cm, biased toward the camera; wrist within a few
  mm. Not measured again since the Fin-Ray swap.
- **Status:** unconfirmed.

## Projection height
- **Do:** project an object's pixel at about half its height (height_m in pixel_to_3d / locate) to get its centre.
- **Evidence:** geometry of the projection; there is no depth camera.
- **Status:** unconfirmed.
