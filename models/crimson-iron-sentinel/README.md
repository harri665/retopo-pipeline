# Crimson Iron Sentinel

Mechanical quadruped (iron plates, bronze joints, crimson leaf-like back armor and ribbon tail).
Source: Meshy AI, 2026-11-29. References in `reference/crimson-iron-sentinel/` (front, side, back).

| File | Tris | Verts | UVs | Material / maps |
|---|---|---|---|---|
| `highpoly.glb` | 659,344 | 387,429 | yes (auto, fragmented) | base color 2048² (on high-poly UVs) |
| `lowpoly.glb` | 3,192 | 2,920 | yes, + tangents | normal map 2048² only, no base color |

Both are glTF Y-up, ~0.48 (X) x 0.74 (Y) x 1.90 (Z) units, aligned to each other, single mesh, no rig or animation.

## Still to do
- Bake base color from high poly onto low-poly UVs (only the normal map was baked).
- Check the low-poly topology at the joints (legs, neck, tail root) before rigging.
- Rig and skin (four legs, neck/head, tail chain).
