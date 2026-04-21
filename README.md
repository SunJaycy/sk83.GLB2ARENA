# GLB 2 ARENA

Converts GLB/glTF models into Skate 3 game-ready mesh files for either Xbox 360 or PS3.

- **Xbox 360 mode** → writes `.rx2`
- **PS3 mode** → writes `.psg`

On launch a **Choose Platform** dialog appears with Xbox and PS3 buttons. Pick one and the matching converter window opens. Xbox mode uses green accents; PS3 mode uses light blue. Only the chosen format is produced per session — re-open the tool to switch.

---

## Features

### Shared (both modes)
- Accepts `.glb` (self-contained) or `.gltf` + `.bin` input.
- Auto-detects the companion `.bin` from the glTF buffer URI when you pick a `.gltf`.
- Requires a **donor template file** (`.rx2` for Xbox, `.psg` for PS3) whose skeleton, palette, and container headers are reused and patched.
- Configurable **Vertex Scale** (default `256.0`) applied to XYZ on the way out.
- Handles static meshes and skinned meshes (bones, weights, blend indices).
- Recomputes/packs normals, tangents, and binormals to match the donor's vertex descriptor.
- Remaps GLB bone names to the donor skeleton (normalized: alphanumeric-only, case-insensitive) and rebuilds the bone palette per submesh.
- Patches vertex buffer size, index buffer size, index count, and palette count in place so the output drops straight into the game container.
- In-app log window (stdout/stderr redirected) plus a progress indicator during conversion.

### Xbox (RX2) specifics
- Parses Xbox 360 `VertexDescriptor` elements (16-byte, `D3DDECLUSAGE` semantics).
- Decodes packed Xbox 360 GPU `VertexFormat` constants (e.g. `SHORT4N`, `DEC3N`, `UBYTE4N`, `FLOAT16_*`) and remaps to the PSG-compatible internal type IDs used by the shared packer.
- Handles Xbox-specific quirks:
  - XYZ packed as 4 shorts (donor W preserved per-vertex).
  - Reversed blend index/weight byte order vs PS3.
  - Binormal as `cross(tangent, normal)` (vs PSG's `cross(normal, tangent)`).
- Rewrites the `OptiMesh` block: bone palette (u16 BE array at +0x70), num indices (+0x6C), and palette count (+0x48) within the +0x88 morph-table limit.

### PS3 (PSG) specifics
- Parses the PSG dictionary, resource base, carrier (skeleton), and `OptiMesh` palette block.
- Uses the PSG 8-byte `VertexDescriptor` element layout and native PSG vertex type IDs directly (no Xbox remap needed).
- Patches base-resource vertex/index pointers via dictionary entries (size at block+8, count at block+8 respectively).

---

## Running the EXE

`dist/GLB 2 ARENA.exe` is a standalone onefile build (~57 MB). Double-click to launch. First launch is slower while PyInstaller extracts to a temp dir. The app icon (`icon.ico`) shows on the window and in the Windows taskbar (separate AppUserModelID so it does not group under python).

### Typical workflow
1. Launch → pick **Xbox** or **PS3**.
2. Browse to your `.glb` (or `.gltf` + `.bin`).
3. Browse to a donor `.rx2` / `.psg` template from the game.
4. Set output path and vertex scale.
5. Click **Convert**. Watch the log window for progress and warnings.

---

## Running from source

```
pip install PyQt6 pygltflib numpy
python GLB2ARENA.py
```

Files in this directory:
- `GLB2ARENA.py` — platform-picker launcher (entry point).
- `GLBtoRX2-v1.0.py` — Xbox 360 / RX2 converter module.
- `GLBGLTFtoPSG-v1.4.py` — PS3 / PSG converter module.
- `xbox.png`, `ps3.png` — platform button art.
- `icon.ico` — app/taskbar icon.

The launcher loads only the chosen converter (via `importlib`) so the unused module never initializes.

---

## Rebuilding the EXE

```
python -m PyInstaller --noconfirm --clean --onefile --windowed ^
  --name "GLB 2 ARENA" --icon icon.ico ^
  --add-data "icon.ico;." --add-data "xbox.png;." --add-data "ps3.png;." ^
  --add-data "GLBtoRX2-v1.0.py;." --add-data "GLBGLTFtoPSG-v1.4.py;." ^
  --collect-all numpy --collect-all pygltflib ^
  GLB2ARENA.py
```

`numpy` and `pygltflib` must be collected explicitly because the converter scripts are bundled as data files — PyInstaller's static analyzer does not see their imports. The launcher also imports both at module load to ensure they end up in the archive.

---

## Credits

Based on **GLBGLTFtoPSG-v1.4** by SunJay and Dumbad; enhanced by GavinSkateMan and Tuukkas. Xbox/RX2 port and unified launcher build on the same foundation.
