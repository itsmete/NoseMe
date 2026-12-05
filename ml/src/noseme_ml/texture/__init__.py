"""The head's texture from the person's own photos (#9).

``texels`` maps every texel of the fixed FLAME UV layout to a point on the head (numpy only, built once at
warmup). ``bake.TextureBaker`` (torch) projects each photo onto those points and blends them.
"""

from noseme_ml.texture.texels import TEXTURE_SIZE, TexelMap, build_texel_map

__all__ = ["TEXTURE_SIZE", "TexelMap", "build_texel_map"]
