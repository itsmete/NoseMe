# Build the CC0 synthetic demo head as one GLB for the web design drafts
# (DECISIONS row 27; docs/LICENSES.md).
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
# It prints how far each morph moves the nose at 1.0 (mm); web/design/drafts/head3d.js (loadHeroGLB)
# maps the tool values onto the morphs with those numbers.
import os
import sys

import addon_utils
import bmesh
import bpy
import numpy as np

ASSETS, OUT = sys.argv[sys.argv.index("--") + 1 :][:2]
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
    filepath=OUT,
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
print("EXPORTED", OUT, os.path.getsize(OUT))
