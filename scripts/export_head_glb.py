# Build the CC0 synthetic demo head as one GLB, and optionally its still (hero.png), for the web design drafts
# and the API's demo folder (DECISIONS row 27; docs/LICENSES.md).
#
# An invented adult (MakeHuman's CC0 base mesh and targets, through MPFB) with its own CC0 skin texture,
# eyes, brows, lashes and short hair. Only the head and neck are kept. The nose changes are morph targets
# made from MakeHuman's CC0 nose targets (humpDown, humpUp, tipUp, tipForward), so the drafts can show
# "before" and "after" on the same head. No real person anywhere and no FLAME data. The output stays out
# of Git and the web bundle; the API may serve it at run time later (row 27). The drafts read it from
# outputs/design/cc0_head.glb (gitignored).
#
# Setup, all from the official sources in docs/LICENSES.md (check the sha256 where it is published):
#   - Blender 4.5 LTS for Linux (download.blender.org), unpacked anywhere.
#   - MPFB 2.0.18 (extensions.blender.org), installed into a separate Blender user folder, so nothing
#     touches your own:
#       export BLENDER_USER_RESOURCES=/path/to/blender-user
#       blender -b --factory-startup --command extension install-file -r user_default \
#         -e add-on-mpfb-v2.0.18.zip
#   - makehuman_system_assets_cc0.zip (files.makehumancommunity.org), unpacked to <assets dir>. Link its
#     skins, eyes, eyebrows, eyelashes and hair folders into
#     $BLENDER_USER_RESOURCES/extensions/.user/user_default/mpfb/data/.
#
# Run (low priority; about a minute on the CPU, no GPU needed):
#   BLENDER_USER_RESOURCES=/path/to/blender-user nice -n 19 blender -b --factory-startup \
#     --python scripts/export_head_glb.py -- <assets dir> outputs/design/cc0_head.glb
# With a folder instead of a .glb path it writes head.glb and hero.png there, the two files the API serves
# from its demo folder (GET /api/v1/demo/{name}, docs/API.md 3.7). The still adds a few minutes on the CPU:
#     --python scripts/export_head_glb.py -- <assets dir> "$NOSEME_DATA_DIR/demo"
# docs/API.md 3.7: each file is written under a temp name and renamed when complete, so the API never serves
# half a file; fill the demo folder only once the web reads the head by its morph targets (row 27).
# It prints how far each morph moves the nose at 1.0 (mm); web/design/drafts/head3d.js (loadHeroGLB)
# maps the tool values onto the morphs with those numbers.
import os
import sys

import addon_utils
import bmesh
import bpy
import numpy as np

ASSETS, OUT = sys.argv[sys.argv.index("--") + 1 :][:2]
DEMO_DIR = None if OUT.lower().endswith(".glb") else OUT  # a folder: head.glb and hero.png
if DEMO_DIR:
    os.makedirs(DEMO_DIR, exist_ok=True)
    OUT = os.path.join(DEMO_DIR, "head.glb")


def temp_name(path, ext):
    """.head.tmp.glb next to head.glb: the file is written there, then renamed in one step."""
    folder, name = os.path.split(path)
    return os.path.join(folder, "." + os.path.splitext(name)[0] + ".tmp" + ext)


TMP = temp_name(OUT, ".glb")
addon_utils.enable("bl_ext.user_default.mpfb", default_set=True)
# The add-on must be enabled before its modules can be imported.
from bl_ext.user_default.mpfb.services.humanservice import HumanService  # noqa: E402
from bl_ext.user_default.mpfb.services.locationservice import LocationService  # noqa: E402
from bl_ext.user_default.mpfb.services.targetservice import TargetService  # noqa: E402


def A(p):
    return os.path.join(ASSETS, p)


macro = {
    "gender": 1.0,
    "age": 0.5,
    "muscle": 0.5,
    "weight": 0.5,
    "proportions": 0.5,
    "height": 0.5,
    "cupsize": 0.5,
    "firmness": 0.5,
    "race": {"asian": 0.1, "caucasian": 0.8, "african": 0.1},
}
h = HumanService.create_human(macro_detail_dict=macro)
TargetService.bake_targets(h)
HumanService.set_character_skin(
    A("skins/young_caucasian_male/young_caucasian_male.mhmat"), h, skin_type="GAMEENGINE"
)
kw = dict(
    subdiv_levels=0,
    material_type="MAKESKIN",
    set_up_rigging=False,
    interpolate_weights=False,
    import_subrig=False,
    import_weights=False,
)
parts = []
for path, kind in [
    ("eyes/high-poly/high-poly.mhclo", "Eyes"),
    ("eyebrows/eyebrow001/eyebrow001.mhclo", "Eyebrows"),
    ("eyelashes/eyelashes01/eyelashes01.mhclo", "Eyelashes"),
    ("hair/short02/short02.mhclo", "Hair"),
]:
    o = HumanService.add_mhclo_asset(A(path), h, asset_type=kind, **kw)
    if o:
        o.name = kind.lower()
        parts.append(o)
print("PARTS", [p.name for p in parts])

# Nose morphs from MakeHuman's own targets (CC0). Names are what the drafts use.
tdir = os.path.join(LocationService.get_mpfb_data("targets"), "nose")
h.shape_key_add(name="Basis", from_mix=False)
for name, file in [
    ("humpDown", "nose-hump-decr"),
    ("humpUp", "nose-hump-incr"),
    ("tipUp", "nose-point-up"),
    ("tipForward", "nose-trans-forward"),
]:
    TargetService.load_target(h, os.path.join(tdir, file + ".target.gz"), weight=0.0, name=name)
print("KEYS", [k.name for k in h.data.shape_keys.key_blocks])

# Keep the head and neck: drop the helpers and everything below the collar.
bpy.context.view_layer.objects.active = h
for m in list(h.modifiers):
    h.modifiers.remove(m)
body = h.vertex_groups["body"].index
vg_eye = h.vertex_groups["helper-l-eye"].index
eye_z = np.mean([v.co.z for v in h.data.vertices if any(g.group == vg_eye for g in v.groups)])
cut = eye_z - 0.215  # about 21 cm under the eyes: the neck and the top of the collar
bm = bmesh.new()
bm.from_mesh(h.data)
dl = bm.verts.layers.deform.active
gone = [v for v in bm.verts if body not in v[dl] or v.co.z < cut]
bmesh.ops.delete(bm, geom=gone, context="VERTS")
bm.to_mesh(h.data)
bm.free()
h.name = "head"

# Report how far each morph moves the nose at 1.0, in mm, to map the drafts' millimetres onto them.
base = np.array([v.co[:] for v in h.data.shape_keys.key_blocks["Basis"].data])
for k in h.data.shape_keys.key_blocks[1:]:
    d = np.linalg.norm(np.array([v.co[:] for v in k.data]) - base, axis=1)
    print("MORPH", k.name, "max mm", round(float(d.max() * 1000), 2))

for o in bpy.data.objects:
    o.select_set(False)
for o in [h] + parts:
    o.select_set(True)
bpy.ops.export_scene.gltf(
    filepath=TMP,
    use_selection=True,
    export_format="GLB",
    export_morph=True,
    export_morph_normal=True,
    export_apply=False,
    export_skins=False,
    export_animations=False,
    export_image_format="AUTO",
    export_yup=True,
    export_extras=False,
)
os.replace(TMP, OUT)  # whole, or not there
print("EXPORTED", OUT, os.path.getsize(OUT))


def render_hero(path):
    """The still for a browser without WebGL: the same head from the home page's three-quarter view, on a
    transparent background, 800 x 1000. Framed from the hair to the neck, which fades out softly below the
    chin like the web stills, so the cut never shows."""
    import math

    HumanService.set_character_skin(
        A("skins/young_caucasian_male/young_caucasian_male.mhmat"), h, skin_type="ENHANCED_SSS"
    )
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 64
    sc.cycles.use_denoising = True
    sc.cycles.transparent_max_bounces = 16  # hair cards stack
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 8  # leave the rest of the CPU free
    sc.render.resolution_x, sc.render.resolution_y = 800, 1000
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "AgX"
    target = bpy.data.objects.new("target", None)
    target.location = (-0.012, -0.03, eye_z - 0.02)  # a little toward the face, so the nose has room
    sc.collection.objects.link(target)

    def aim(o):
        c = o.constraints.new("TRACK_TO")
        c.target = target
        c.track_axis = "TRACK_NEGATIVE_Z"
        c.up_axis = "UP_Y"

    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.lens = 85
    yaw = math.radians(32)  # the face turned to the viewer's left, as on the home page (it looks along -y)
    cam.location = (math.sin(yaw) * 1.05, -math.cos(yaw) * 1.05, eye_z - 0.01)
    aim(cam)
    for name, (x, y, z), power, size in [
        ("key", (0.6, -0.75, 0.55), 32, 0.9),  # high and frontal: cheekbone, brow, the shade under the nose
        ("fill", (-0.8, -0.7, 0.05), 6, 1.4),
        ("rim", (-0.55, 0.8, 0.35), 20, 0.6),
    ]:
        light = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
        light.data.energy, light.data.size = power, size
        light.location = (x, y, eye_z + z)
        sc.collection.objects.link(light)
        aim(light)
    sc.world = bpy.data.worlds.new("world")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.12
    tmp = temp_name(path, ".png")
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    # The neck runs out softly: alpha falls from 64 % to 86 % of the height (the rows run bottom to top).
    img = bpy.data.images.load(tmp)
    w, hh = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(hh, w, 4)
    rows = 1 - (np.arange(hh) + 0.5) / hh  # 0 at the top
    px[:, :, 3] *= np.clip((0.86 - rows) / (0.86 - 0.64), 0, 1)[:, None]
    img.pixels[:] = px.ravel()
    img.filepath_raw, img.file_format = tmp, "PNG"
    img.save()
    os.replace(tmp, path)  # the faded still only, never the first save
    print("RENDERED", path, os.path.getsize(path))


if DEMO_DIR:
    render_hero(os.path.join(DEMO_DIR, "hero.png"))
