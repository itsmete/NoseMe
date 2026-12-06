"""The head as files: head.glb, head.obj, head.mtl and texture.png (docs/ML_INTERFACE.md section 3).

FLAME has 5023 vertices, the template's UV map has 5118: a vertex on a UV seam appears once per UV island.
Every file here holds the 5118 *split* vertices in the order of the template's ``vt`` lines, so a vertex
index in ``tools.json`` or ``landmarks.json`` is an index into this list. Split copies of one FLAME vertex
have the same position and the same normal, so the surface never cracks and the seams do not show.

Units: the model is given in millimeters (the product's unit); both files are written in meters (glTF rule).
Texture rows: the OBJ's ``vt`` has v pointing up, glTF's ``TEXCOORD_0`` has v pointing down like the PNG
rows, so the GLB stores ``1 - v``. Normals come from the FLAME mesh before the split.

The GLB's material may also have a normal map (``texture.skin_normals``): the skin's pores and fine lines as
relief, a second PNG inside the GLB only. The OBJ, the MTL and ``texture.png`` stay without it.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygltflib as gl
import trimesh
from PIL import Image as PILImage

from noseme_ml.doctor import assets_dir

LINEAR, MIPMAPPED, CLAMP_TO_EDGE = 9729, 9987, 33071  # 9987: LINEAR_MIPMAP_LINEAR
MATERIAL = "texture"  # names the MTL material; the PNG is ``texture.png``


@dataclass(frozen=True)
class UVMesh:
    """The FLAME template cut open along its UV seams."""

    faces: np.ndarray  # (F, 3) indices of split vertices
    uv: np.ndarray  # (N, 2) texture coordinates as in the OBJ (v up)
    source: np.ndarray  # (N,) the FLAME vertex each split vertex is a copy of

    @property
    def n_vertices(self) -> int:
        return len(self.source)

    def split(self, per_vertex: np.ndarray) -> np.ndarray:
        """Per-FLAME-vertex values (V, ...) as per-split-vertex values (N, ...)."""
        return per_vertex[self.source]

    @property
    def flame_faces(self) -> np.ndarray:
        return self.source[self.faces]

    def first_copy(self, n_flame: int) -> np.ndarray:
        """(V,) the lowest split index of every FLAME vertex: the index to name it by in the JSON files."""
        flame, first = np.unique(self.source, return_index=True)
        if len(flame) != n_flame or flame[-1] != n_flame - 1:
            raise ValueError("a FLAME vertex is in no face of the UV template")
        return first


def load_uv_mesh(path: str | Path | None = None) -> UVMesh:
    """Read ``head_template.obj``: one split vertex per ``vt`` line, each used with a single FLAME vertex."""
    path = Path(path) if path else assets_dir() / "flame" / "head_template.obj"
    uv, corners = [], []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if parts[:1] == ["vt"]:
                uv.append([float(x) for x in parts[1:3]])
            elif parts[:1] == ["f"]:
                pairs = [tuple(int(i) - 1 for i in tok.split("/")[:2]) for tok in parts[1:]]
                corners += [[pairs[0], pairs[k], pairs[k + 1]] for k in range(1, len(pairs) - 1)]
    corner = np.asarray(corners, dtype=np.int64)  # (F, 3, 2): FLAME vertex, uv index
    source = np.full(len(uv), -1, dtype=np.int64)
    source[corner[..., 1]] = corner[..., 0]
    if (source[corner[..., 1]] != corner[..., 0]).any() or (source < 0).any():
        raise ValueError(f"{path}: a vt line is not used by exactly one vertex, so it cannot be split")
    return UVMesh(corner[..., 1], np.asarray(uv, dtype=np.float64), source)


def vertex_normals(flame_vertices: np.ndarray, mesh: UVMesh) -> np.ndarray:
    """Unit normals (N, 3) of the split vertices, computed on the welded FLAME mesh."""
    normals = trimesh.Trimesh(flame_vertices, mesh.flame_faces, process=False).vertex_normals
    return mesh.split(normals)


def encode_png(rgb: np.ndarray) -> bytes:
    """PNG bytes of an (H, W, 3) uint8 image."""
    out = io.BytesIO()
    PILImage.fromarray(rgb).save(out, format="PNG", compress_level=1)  # 2048 px: 0.15 s, not 0.65 s at 6
    return out.getvalue()


def glb_bytes(
    positions_m: np.ndarray,
    normals: np.ndarray,
    uv: np.ndarray,
    faces: np.ndarray,
    png: bytes,
    normal_png: bytes | None = None,
):
    """One mesh, one primitive (POSITION, NORMAL, TEXCOORD_0, indices) and one textured material. With
    ``normal_png``, the material has it as its ``normalTexture`` (glTF 2.0: +Y up the image) at scale 1;
    the mesh has no TANGENT attribute: the viewer derives the tangents."""
    blob, views, accessors = bytearray(), [], []

    def view(data: bytes, target: int | None = None) -> int:
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append(gl.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(data), target=target))
        blob.extend(data)
        return len(views) - 1

    def accessor(array: np.ndarray, dtype: str, target: int, bounds: bool = False) -> None:
        data = np.ascontiguousarray(array, dtype=dtype)
        kind = gl.SCALAR if data.ndim == 1 else {2: gl.VEC2, 3: gl.VEC3}[data.shape[1]]
        extra = {"min": data.min(0).tolist(), "max": data.max(0).tolist()} if bounds else {}
        component = gl.FLOAT if dtype == "<f4" else gl.UNSIGNED_INT
        accessors.append(
            gl.Accessor(
                bufferView=view(data.tobytes(), target),
                componentType=component,
                count=len(data),
                type=kind,
                **extra,
            )
        )

    accessor(positions_m, "<f4", gl.ARRAY_BUFFER, bounds=True)
    accessor(normals, "<f4", gl.ARRAY_BUFFER)
    accessor(uv * [1.0, -1.0] + [0.0, 1.0], "<f4", gl.ARRAY_BUFFER)
    accessor(faces.reshape(-1), "<u4", gl.ELEMENT_ARRAY_BUFFER)
    images = [gl.Image(bufferView=view(png), mimeType="image/png")]
    samplers = [gl.Sampler(magFilter=LINEAR, minFilter=LINEAR, wrapS=CLAMP_TO_EDGE, wrapT=CLAMP_TO_EDGE)]
    relief = {}
    if normal_png is not None:
        images.append(gl.Image(bufferView=view(normal_png), mimeType="image/png"))
        # Mipmapped: from further off the pores average out to a flat surface instead of glittering.
        samplers.append(
            gl.Sampler(magFilter=LINEAR, minFilter=MIPMAPPED, wrapS=CLAMP_TO_EDGE, wrapT=CLAMP_TO_EDGE)
        )
        relief = {"normalTexture": gl.NormalMaterialTexture(index=1, scale=1.0)}
    gltf = gl.GLTF2(
        asset=gl.Asset(version="2.0", generator="NoseMe noseme_ml.export"),
        scene=0,
        scenes=[gl.Scene(nodes=[0])],
        nodes=[gl.Node(mesh=0, name="head")],
        meshes=[
            gl.Mesh(
                primitives=[
                    gl.Primitive(
                        attributes=gl.Attributes(POSITION=0, NORMAL=1, TEXCOORD_0=2), indices=3, material=0
                    )
                ]
            )
        ],
        materials=[
            gl.Material(
                name=MATERIAL,
                pbrMetallicRoughness=gl.PbrMetallicRoughness(
                    baseColorTexture=gl.TextureInfo(index=0), metallicFactor=0.0, roughnessFactor=0.85
                ),
                **relief,
            )
        ],
        textures=[gl.Texture(sampler=i, source=i) for i in range(len(images))],
        samplers=samplers,
        images=images,
        accessors=accessors,
        bufferViews=views,
        buffers=[gl.Buffer(byteLength=len(blob))],
    )
    gltf.set_binary_blob(bytes(blob))
    return b"".join(gltf.save_to_bytes())


def obj_text(positions_m: np.ndarray, normals: np.ndarray, uv: np.ndarray, faces: np.ndarray) -> str:
    """OBJ with ``v``, ``vt`` and ``vn`` in the same order, so a face corner is ``i/i/i``."""
    lines = ["mtllib head.mtl", f"usemtl {MATERIAL}"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in positions_m]
    lines += [f"vt {u:.6f} {v:.6f}" for u, v in uv]
    lines += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in normals]
    lines += ["f " + " ".join(f"{i}/{i}/{i}" for i in (a + 1, b + 1, c + 1)) for a, b, c in faces]
    return "\n".join(lines) + "\n"


MTL_TEXT = f"newmtl {MATERIAL}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd texture.png\n"


def write_mesh_files(
    out_dir: Path,
    mesh: UVMesh,
    vertices_mm: np.ndarray,
    texture_rgb: np.ndarray,
    shell: tuple | None = None,
    normal_rgb: np.ndarray | None = None,
) -> None:
    """Write the four mesh files for FLAME vertices in millimeters. ``shell``, if given, is the mesh to
    write instead: (positions mm, normals, uv, faces) whose first vertices are the template's split
    vertices in order, with more after them (``texture.relief``). ``normal_rgb``, if given, is the skin's
    normal map (``texture.skin_normals``), for the GLB only."""
    vertices_m = np.asarray(vertices_mm, dtype=np.float64) / 1000.0
    split, normals, uv, faces = mesh.split(vertices_m), vertex_normals(vertices_m, mesh), mesh.uv, mesh.faces
    if shell is not None:
        split, normals, uv, faces = np.asarray(shell[0], dtype=np.float64) / 1000.0, *shell[1:]
    png = encode_png(texture_rgb)
    normal_png = encode_png(normal_rgb) if normal_rgb is not None else None
    (out_dir / "head.glb").write_bytes(glb_bytes(split, normals, uv, faces, png, normal_png))
    (out_dir / "head.obj").write_text(obj_text(split, normals, uv, faces), "utf-8")
    (out_dir / "head.mtl").write_text(MTL_TEXT, "utf-8")
    (out_dir / "texture.png").write_bytes(png)
