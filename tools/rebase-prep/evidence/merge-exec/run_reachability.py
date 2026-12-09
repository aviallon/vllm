import urllib.request, pathlib, sys, json, ssl
import certifi
root = pathlib.Path("/home/aviallon/Programing/Pro/vllm-meta/vllm-rebase-prep")
cfg = root/"tools/rebase-prep/evidence/merge-exec/qwen4-35b-config.json"
url = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/config.json"
req = urllib.request.Request(url, headers={"User-Agent":"rebase-prep-reachability"})
ctx = ssl.create_default_context(cafile=certifi.where())
data = urllib.request.urlopen(req, timeout=60, context=ctx).read()
cfg.write_bytes(data)
d = json.loads(data)
print("saved config:", cfg, "model_type=", d["model_type"], "arch=", d["architectures"])
# Run the reachability tool against the post-merge tree
sys.argv = ["qwen4_moe_reachability.py", str(root), str(cfg)]
import importlib.util
spec = importlib.util.spec_from_file_location("reach", root/"tools/rebase-prep/qwen4_moe_reachability.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
rc = mod.main()
print("reachability rc=", rc)