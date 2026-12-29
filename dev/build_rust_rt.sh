#!/bin/sh
# Build the Rust bytecode-VM extension (brian2._rustrt) and place the .so
# inside the brian2 package directory, next to the sources it extends.
# The editable Brian2 install resolves the brian2 package from the source
# tree, so a plain `maturin develop` into site-packages would not be found.
set -eu
cd "$(dirname "$0")/.."
PY=.venv/bin/python
TMPD=$(mktemp -d)
trap 'rm -rf "$TMPD"' EXIT
# No -C target-cpu=native: release wheels must be portable. The
# extension detects CPU features at runtime (AVX2/AVX-512 in the
# emitter) and Cranelift JITs for the host dynamically, so the flag
# only speeds the Rust columnar glue. For a local-only build where
# that matters, pass RUSTFLAGS="-C target-cpu=native" explicitly.
RUSTFLAGS="${RUSTFLAGS:-}" \
    "$PY" -m maturin build --manifest-path rust/Cargo.toml \
    --interpreter "$PY" --release --out "$TMPD/dist"
"$PY" - "$TMPD" <<'EOF'
import glob, os, shutil, sys, zipfile

tmpd = sys.argv[1]
wheels = glob.glob(os.path.join(tmpd, "dist", "*.whl"))
assert len(wheels) == 1, wheels
dest = os.path.join("brian2")
copied = []
with zipfile.ZipFile(wheels[0]) as zf:
    for name in zf.namelist():
        if name.endswith(".so") and "_rustrt" in os.path.basename(name):
            target = os.path.join(dest, os.path.basename(name))
            with zf.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            copied.append(target)
assert copied, "no _rustrt .so found in wheel"
print("installed", ", ".join(copied))
EOF
