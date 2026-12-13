#!/usr/bin/env python3
"""Post-push proof: registry manifest digest == sha256(body), config digest ==
local image id, both tags resolve to one manifest. Credentials read from the
git-crypt password file, never printed. Stdlib only."""

import base64
import hashlib
import json
import ssl
import urllib.request
from pathlib import Path

import certifi

CTX = ssl.create_default_context(cafile=certifi.where())

REG = "y3992984.c1.gra9.container-registry.ovh.net"
REPO = "brio/vllm-gfx90a"
TAGS = ["v0.31.1rc0-05ebd35c43-justai121", "seam-merged-final-05ebd35c43"]
LOCAL_ID = "3ab990a521675e576d950fd149fe0cb90b5733c6e8f2050e891758f0aa87b02d"
PW = Path.home() / "Programing/Pro/aragorn/helmfile/secrets/ovh-registry-password.txt"

auth = base64.b64encode(f"robot$aragorn:{PW.read_text().strip()}".encode()).decode()
out = []
digests = set()
for tag in TAGS:
    req = urllib.request.Request(
        f"https://{REG}/v2/{REPO}/manifests/{tag}",
        headers={
            "Authorization": f"Basic {auth}",
            "Accept": "application/vnd.docker.distribution.manifest.v2+json",
        },
    )
    with urllib.request.urlopen(req, timeout=60, context=CTX) as r:
        body = r.read()
        hdr_digest = r.headers.get("Docker-Content-Digest")
    body_digest = "sha256:" + hashlib.sha256(body).hexdigest()
    manifest = json.loads(body)
    cfg = manifest["config"]["digest"]
    nlayers = len(manifest["layers"])
    total = sum(l["size"] for l in manifest["layers"])
    assert hdr_digest == body_digest, f"{tag}: header {hdr_digest} != body {body_digest}"
    assert cfg == "sha256:" + LOCAL_ID, f"{tag}: config {cfg} != local id"
    digests.add(body_digest)
    out.append(f"tag {tag}")
    out.append(f"  manifest digest (registry, and sha256 of the body): {body_digest}")
    out.append(f"  config digest (= local image id):                  {cfg}")
    out.append(f"  layers/total bytes:                                {nlayers} {total}")
assert len(digests) == 1, f"tags resolve to different manifests: {digests}"
d = digests.pop()
out.append(f"OK: every tag resolves to {d}, and that manifest is this image")
out.append(TAGS[0])
text = "\n".join(out) + "\n"
print(text)
dest = Path(__file__).resolve().parent / "registry-digest-05ebd35c43.txt"
dest.write_text(text)