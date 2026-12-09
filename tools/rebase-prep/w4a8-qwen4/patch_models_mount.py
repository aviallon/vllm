"""HARNESS ADJUSTMENT (labelled): add a read-only /srv/models hostPath mount to
a rendered gpu-test session manifest.

The stock job-template.yaml has no model mount (kernel sessions used synthetic
weights); a checkpoint-loading session must see /srv/models. Same labelled
adjustment the BF16 session (qwen4-bf1-1) used. Inserts one volume + one
volumeMount into the `session` container only.

Usage: patch_models_mount.py < rendered.yaml > patched.yaml
"""

import sys

import yaml

doc = list(yaml.safe_load_all(sys.stdin))
for obj in doc:
    if obj and obj.get("kind") == "Job":
        pod = obj["spec"]["template"]["spec"]
        pod["volumes"].append(
            {"name": "models", "hostPath": {"path": "/srv/models", "type": "Directory"}}
        )
        for c in pod["containers"]:
            if c["name"] == "session":
                c["volumeMounts"].append(
                    {"name": "models", "mountPath": "/srv/models", "readOnly": True}
                )
print(yaml.safe_dump_all(doc, sort_keys=False), end="")
