#!/usr/bin/env bash
# Re-fetch the third-party JavaScript used by the web viewer (openlixel/web/vendor/).
# The files are committed so publishing works offline (compute nodes have no internet);
# run this only to upgrade them. Licences: three.js MIT, Spark MIT, 3DTilesRenderer Apache-2.0.
set -euo pipefail
THREE=0.180.0
SPARK=2.4.0
TILES=0.5.4
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/openlixel/web/vendor"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
get() { mkdir -p "$TMP/$1"; curl -sfL "$2" | tar xz -C "$TMP/$1"; }
get three "https://registry.npmjs.org/three/-/three-$THREE.tgz"
get spark "https://registry.npmjs.org/@sparkjsdev/spark/-/spark-$SPARK.tgz"
get tiles "https://registry.npmjs.org/3d-tiles-renderer/-/3d-tiles-renderer-$TILES.tgz"
rm -rf "$OUT"; mkdir -p "$OUT/three/addons" "$OUT/spark" "$OUT/3d-tiles-renderer"
cp "$TMP/three/package/build/three.module.min.js" "$TMP/three/package/build/three.core.min.js" "$OUT/three/"
# three.module.min.js imports ./three.core.min.js
cp "$TMP/three/package/LICENSE" "$OUT/three/"
# addons we import + everything they import (relative paths)
python3 - "$TMP/three/package/examples/jsm" "$OUT/three/addons" \
  controls/OrbitControls.js loaders/GLTFLoader.js utils/BufferGeometryUtils.js postprocessing/Pass.js <<'EOF'
import os, re, shutil, sys
src, dst, todo = sys.argv[1], sys.argv[2], list(sys.argv[3:])
seen = set()
while todo:
    f = os.path.normpath(todo.pop())
    if f in seen: continue
    seen.add(f)
    os.makedirs(os.path.dirname(os.path.join(dst, f)), exist_ok=True)
    shutil.copy(os.path.join(src, f), os.path.join(dst, f))
    for m in re.findall(r"""(?:from|import)\s*['"](\.{1,2}/[^'"]+)['"]""", open(os.path.join(src, f)).read()):
        todo.append(os.path.join(os.path.dirname(f), m))
print(f"three addons: {len(seen)} files")
EOF
cp "$TMP/spark/package/dist/spark.module.min.js" "$TMP/spark/package/LICENSE" "$OUT/spark/"
cp "$TMP/tiles/package/build/"*.js "$TMP/tiles/package/LICENSE" "$OUT/3d-tiles-renderer/"
rm -f "$OUT/3d-tiles-renderer/"*babylon* "$OUT/3d-tiles-renderer/"*playcanvas* "$OUT/3d-tiles-renderer/"*r3f*
printf 'three %s\nspark %s\n3d-tiles-renderer %s\n' "$THREE" "$SPARK" "$TILES" > "$OUT/VERSIONS"
du -sh "$OUT"
