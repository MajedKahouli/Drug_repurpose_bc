"""Check the public source release byte-for-byte; no data or modelling."""
from pathlib import Path
import hashlib
root = Path(__file__).resolve().parent
bad = []
for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    digest, rel = line.split("  ", 1)
    p = root / rel
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        bad.append(rel)
if bad:
    raise SystemExit("CHECK FAILED: " + ", ".join(bad))
print("PASS: public source file digests match; no raw-data rerun.")
