#!/usr/bin/env bash
# Déposer / retirer des sessions de test GPU (queue Kueue `gpu-test`).
#
# UNE SESSION = un Job batch/v1 one-shot (bench kernels, bras A/B, comptages),
# rendu depuis le manifeste modèle scripts/gpu-test-session/job-template.yaml et
# appliqué par `kubectl apply -f -`. La ClusterQueue `gpu-test` (quota 2 GPU,
# StrictFIFO) l'admet quand les GPU sont libres et SÉRIALISE les runs — plus
# d'arbitrage manuel entre workers.
#
#   submit <session.toml>   rend + kubectl apply + état de la queue
#   done <nom>              kubectl delete job + retire le fichier de session
#   rm <nom>                alias de done
#   render <session.toml>   affiche le manifeste rendu (sans l'appliquer)
#   status                  queue + workloads + claims
#   logs <nom>              session.log du run (sur le node)
#   fetch <nom> [dest]      copie les résultats hors du node
#
# ⛔ EXCEPTION EXPLICITE à la règle « pas de kubectl apply ad-hoc » de
# l'AGENTS.md, autorisée par l'opérateur le 2026-10-20 : les jobs de test
# one-shot sont appliqués en kubectl apply direct. Le release Helm par session
# était overkill. Ce qui est durable reste helmfile (la queue = release
# `gpu-test-queue`). L'exception s'arrête AUX sessions de test : rien d'autre
# ne s'applique à la main.
#
# Garde-fous : le manifeste est dans le repo (job-template.yaml), le rendu est
# déterministe (python3 stdlib, aucune dépendance), la contrainte « N GPU sur
# le MÊME NUMA, n'importe lequel » est exprimée DANS le ResourceClaimTemplate
# (DRA `matchAttribute: gpu.amd.com/numaNode` — le DeviceClass gpu.amd.com-test
# couvre les 8 cartes, c'est le claim qui contraint), et `done` nettoie le Job
# ET le ResourceClaimTemplate (les résultats restent sur le node).
#
# Fichiers de session : un TOML par run dans gpu-test-sessions/
# (schéma dans le README de ce répertoire) — le nom du fichier = le nom de la
# session (unique, jamais réutilisé). `done` archive la spec dans
# gpu-test-sessions/done/ (piste d'audit locale, hors git : les specs
# jetables ne méritent pas un commit).
# LOCAL COPY of aragorn/scripts/gpu-test-session.sh, adapted for the W4A8 E2E:
#   * SESSIONS_DIR/TEMPLATE live next to this copy (the shared repo is not
#     edited: it carries other people's in-flight work);
#   * KUBECONFIG comes from the environment (the caller picks 16443 or 6443);
#   * NEW `host_mounts` session key: an E2E that SERVES a model needs the
#     node's model store, and the shared renderer has no way to mount a host
#     path, so every session pod is blind to /srv/models. A list of
#     {path, mount_path, read_only} entries becomes hostPath volumes.
#   * ftp/fetch default under this directory, not the shared repo.
# Everything else (DRA claim template, Kueue queue name, clock-lock sidecar,
# results hostPath) is the shared renderer, unchanged.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$HERE"
SESSIONS_DIR="${SESSIONS_DIR:-$HERE/sessions}"
TEMPLATE="$HERE/job-template.yaml"
NODE_RESULTS="/srv/gpu-test-sessions"
NS="microbench"
: "${KUBECONFIG:?set KUBECONFIG (aragorn 16443 or 6443)}"
ARAGORN="${ARAGORN_HOST:-aragorn}"

usage() { sed -n '2,32p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

# render <session.toml> -> manifeste sur stdout (substitution python3 stdlib)
render() {
  python3 - "$1" "$TEMPLATE" <<'PYEOF'
import json
import re
import sys
import tomllib

spec_path, tpl_path = sys.argv[1], sys.argv[2]

def die(msg):
    sys.exit(f"gpu-test-session: {msg}")

# nom de session = nom du fichier sans extension (DNS-1123)
import os
session = os.path.basename(spec_path)
session = session.rsplit(".", 1)[0] if "." in session else session
if not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", session):
    die(f"nom de session '{session}' non DNS-1123 (minuscules, chiffres, '-')")

with open(spec_path, "rb") as f:
    try:
        s = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        die(f"TOML invalide dans {spec_path}: {e}")

script = s.get("script")
if not script or not script.strip():
    die("'script' est requis (le corps bash du run)")

# défauts (documentés dans le README du répertoire de dépôt)
DEFAULT_IMAGE = (
    "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:"
    "0.31.1rc0-justai15-rocr-moe-bm16@sha256:97f885f892e2c6477705e8e668867073f"
    "9200bfe8ab34925973f7994a8d15e7d"
)
gpus = int(s.get("gpus", 1))
if gpus < 1:
    die("'gpus' doit être >= 1")
image = str(s.get("image", DEFAULT_IMAGE))
cpu = str(s.get("cpu", "8"))
memory = str(s.get("memory", "32Gi"))
ttl = int(s.get("ttl_seconds_after_finished", 0))
lock = bool(s.get("lock_clocks", True))
results = bool(s.get("results", True))
owner = str(s.get("owner", "unknown"))
env = s.get("env", {})
prio = s.get("priority_class_name")
deadline = s.get("active_deadline_seconds")
# /dev/shm : le défaut du runtime est 64 MiB, ce qui fait échouer tout ce qui
# écrit une grosse table partagée (pattern Engram) ou tout ce que ROCm passe
# comme handle IPC sous /dev/shm. Un emptyDir `medium: Memory` compte contre la
# limite mémoire du pod, donc il ne coûte rien tant qu'il n'est pas rempli.
shm = str(s.get("shm_size", ""))
# host_mounts: [{path, mount_path, read_only?}] -> hostPath volumes. For the
# served-model E2E: /srv/models is on the node and no session pod sees it.
host_mounts = list(s.get("host_mounts", []))
for m in host_mounts:
    if not (m.get("path") and m.get("mount_path")):
        die("host_mounts entries need both path and mount_path")
    if not str(m["path"]).startswith("/") or not str(m["mount_path"]).startswith("/"):
        die("host_mounts paths must be absolute")
# numa: épingler le claim DRA sur UN NUMA explicite (0 ou 1). Sans cette clé,
# le claim ne dit que « les N cartes sur le MÊME NUMA, lequel qu'il soit » — le
# scheduler est libre, et deux sessions peuvent se retrouver sur la même hive
# sans que rien ne le dise. Avec elle, le run est isolé par construction :
# deux jobs sur deux NUMA différentes ne partagent ni L3 ni contrôleur mémoire.
#
# Pourquoi un `deviceSelector` CEL et non la DeviceClass épinglée
# `gpu.amd.com-numa1` (qui existe) : Kueue compte les devices à travers
# `resources.deviceClassMappings`, qui ne mappe QUE `gpu.amd.com-test`
# (helmfile/values/kueue.yaml). Nommer une autre classe rend le workload
# inadmissible (« DeviceClass … is not mapped in DRA configuration »). Le
# sélecteur CEL est le mécanisme DRA natif pour épingler une valeur
# d'attribut, et Kueue ne voit que `count` — il ne s'en aperçoit pas.
numa = s.get("numa", None)
numa_pin = ""
if numa is not None:
    if int(numa) not in (0, 1):
        die("'numa' doit être 0 ou 1")
    numa_pin = (
        "            selectors:\n"
        "              - cel:\n"
        "                  expression: \"device.attributes['gpu.amd.com']."
        f"numaNode == {int(numa)}\"\n"
    )

# Capacités à AJOUTER au conteneur de session (ex. IPC_LOCK pour départager
# RLIMIT_MEMLOCK d'une vraie limite du runtime — sans elle, l'expérience ne
# discrimine rien). Le set par défaut du runtime ne contient pas IPC_LOCK.
caps = [str(c) for c in s.get("capabilities_add", [])]

job = f"gpu-test-{session}"

# YAML: valeurs scalaires dans des scalaires double-quotés -> échappement JSON
# (sous-ensemble commun YAML/JSON).
esc = lambda v: json.dumps(str(v))[1:-1]

def block(lines, indent):
    if not lines:
        return ""
    pad = " " * indent
    return "".join(pad + l + "\n" for l in lines)

# --- corps du conteneur : préambule observable + script de la session -----
preamble = [
    "set -uo pipefail",
    "mkdir -p /work",
]
if results:
    preamble += [
        "mkdir -p /results",
        "exec > >(tee /results/session.log) 2>&1",
    ]
preamble += [
    f'echo "=== gpu-test-session/{job} start $(date -u +%FT%TZ) ==="',
    f'echo "session={job} gpus={gpus} host=$(hostname)"',
    'echo "granted BDFs (DRA claim, exclusive to this pod):"',
    'for r in /dev/dri/renderD*; do',
    '  printf \'  %s\\n\' "$(basename "$(readlink -f "/sys/class/drm/$(basename "$r")/device")")"',
    "done | sort -u",
]
if lock:
    preamble += [
        "# Poignée de main avec le sidecar clock-lock (pattern moe-tune) :",
        "# publier les cartes que DRA a accordées à CE conteneur, attendre l'ack",
        "# du lock, et laisser le sidecar restaurer AUTO à la sortie.",
        'for r in /dev/dri/renderD*; do basename "$(readlink -f /sys/class/drm/$(basename "$r")/device)"; done | sort -u > /sync/bdfs',
        'echo "granted BDFs for clock lock: $(tr \'\\n\' \' \' < /sync/bdfs)"',
        "trap 'touch /sync/done' EXIT",
        "for i in $(seq 1 60); do [ -f /sync/locked ] && break; sleep 2; done",
        '[ -f /sync/locked ] || { echo "FATAL: clock lock sidecar never acked"; exit 1; }',
        'echo "clock lock acked: $(cat /sync/locked)"',
    ]
trailer = [
    "rc=$?",
    f'echo "=== gpu-test-session/{job} end $(date -u +%FT%TZ) rc=$rc ==="',
    "sleep 1",
    "exit $rc",
]
body = "\n".join(preamble) + "\n" + script.rstrip("\n") + "\n" + "\n".join(trailer)

# --- fragments conditionnels --------------------------------------------
optional_job = block([f"activeDeadlineSeconds: {int(deadline)}"], 2) if deadline else ""
optional_pod = block([f"priorityClassName: {prio}"], 6) if prio else ""
env_lines = []
for k, v in env.items():
    env_lines += [f"- name: {k}", f'  value: "{esc(v)}"']
shm_mount = block(["- name: dshm", "  mountPath: /dev/shm"], 12) if shm else ""
shm_volume = block(
    ["- name: dshm", "  emptyDir:", "    medium: Memory",
     f"    sizeLimit: {shm}"], 8) if shm else ""
cap_lines = []
if caps:
    cap_lines = ["capabilities:", "  add:"] + [f"    - {esc(c)}" for c in caps]
results_mount = block(
    ["- name: results", "  mountPath: /results"], 12) if results else ""
results_volume = block(
    ["- name: results", "  hostPath:",
     f"    path: /srv/gpu-test-sessions/{job}", "    type: DirectoryOrCreate"],
    8) if results else ""
sync_mount = block(["- name: sync", "  mountPath: /sync"], 12) if lock else ""
sync_volume = block(["- name: sync", "  emptyDir: {}"], 8) if lock else ""
hm_mount_lines, hm_volume_lines = [], []
for i, m in enumerate(host_mounts):
    vname = f"host-{i}"
    hm_mount_lines += [f"- name: {vname}", f"  mountPath: {esc(m['mount_path'])}"]
    if m.get("read_only", True):
        hm_mount_lines.append("  readOnly: true")
    hm_volume_lines += [f"- name: {vname}", "  hostPath:",
                        f"    path: {esc(m['path'])}", "    type: Directory"]
hm_mount = block(hm_mount_lines, 12)
hm_volume = block(hm_volume_lines, 8)

sidecar = ""
if lock:
    sidecar = block([
        "# Sidecar clock-lock (priviliégié, voit les 8 cartes) : il ne verrouille",
        "# QUE les BDF publiés par le conteneur principal (= le grant DRA), restaure",
        "# AUTO à la fin du run et à sa propre terminaison. Pattern moe-tune, tel",
        "# quel : sans horloge stable, les timings kernel sont du bruit.",
        "- name: clock-lock",
        f'  image: "{esc(image)}"',
        "  imagePullPolicy: IfNotPresent",
        "  securityContext:",
        "    privileged: true",
        "    runAsUser: 0",
        '  command: ["/bin/bash", "-c"]',
        "  args:",
        "    - |",
        "      set -uo pipefail",
        "      for i in $(seq 1 120); do [ -s /sync/bdfs ] && break; sleep 1; done",
        '      [ -s /sync/bdfs ] || { echo "no BDFs published"; exit 1; }',
        "      GPUS=$(python3 -c 'import json,subprocess",
        "      want={l.strip().lower() for l in open(\"/sync/bdfs\") if l.strip()}",
        "      print(\" \".join(str(g[\"gpu\"]) for g in json.loads(subprocess.check_output([\"amd-smi\",\"list\",\"--json\"])) if g[\"bdf\"].lower() in want))')",
        "      N=$(wc -l < /sync/bdfs)",
        '      [ "$(echo $GPUS | wc -w)" = "$N" ] || { echo "FATAL: BDF->index mismatch ($GPUS vs $N)"; exit 1; }',
        "      restore() { for g in $GPUS; do amd-smi set -g $g -l AUTO >/dev/null 2>&1; done; echo \"restored AUTO on amd-smi idx: $GPUS\"; }",
        "      trap restore EXIT TERM INT",
        "      for g in $GPUS; do amd-smi set -g $g -l STABLE_PEAK >/dev/null || exit 1; done",
        "      for g in $GPUS; do echo \"idx $g: $(amd-smi metric -g $g --clock | grep -m1 -A2 GFX_0 | tr -s ' \\n' ' ')\"; done",
        '      echo "$GPUS" > /sync/locked',
        "      while [ ! -f /sync/done ]; do sleep 5; done",
        "  resources:",
        "    requests: {cpu: 50m, memory: 128Mi}",
        "    limits: {cpu: 500m, memory: 512Mi}",
        "  volumeMounts:",
        "    - name: sync",
        "      mountPath: /sync",
    ], 8)

tpl = open(tpl_path, encoding="utf-8").read()
out = (tpl
    .replace("__SESSION_BODY__", block(body.splitlines(), 14))
    .replace("__OPTIONAL_JOB_FIELDS__", optional_job)
    .replace("__OPTIONAL_POD_FIELDS__", optional_pod)
    .replace("__ENV_VARS__", block(env_lines, 12))
    .replace("__EXTRA_CONTAINERS__", sidecar)
    .replace("__RESULTS_MOUNT__", results_mount)
    .replace("__CAPS__", block(cap_lines, 12))
    .replace("__SHM_MOUNT__", shm_mount)
    .replace("__SHM_VOLUME__", shm_volume)
    .replace("__RESULTS_VOLUME__", results_volume)
    .replace("__SYNC_MOUNT__", sync_mount)
    .replace("__SYNC_VOLUME__", sync_volume)
    .replace("__HOST_MOUNTS__", hm_mount)
    .replace("__HOST_VOLUMES__", hm_volume)
    .replace("__NAME__", job)
    .replace("__SESSION__", esc(session))
    .replace("__OWNER__", esc(owner))
    .replace("__IMAGE__", esc(image))
    .replace("__GPUS__", str(gpus))
    .replace("__NUMA_PIN__", numa_pin)
    .replace("__CPU__", esc(cpu))
    .replace("__MEMORY__", esc(memory))
    .replace("__TTL__", str(ttl))
)
left = re.findall(r"__[A-Z_]+__", out)
if left:
    die(f"placeholders non remplacés : {sorted(set(left))}")
print(out, end="")
PYEOF
}

status() {
  echo "== ClusterQueue gpu-test =="
  kubectl get clusterqueue gpu-test -o wide 2>/dev/null || "(queue absente)"
  echo; echo "== Workloads =="
  kubectl get workloads.kueue.x-k8s.io -n "$NS" 2>/dev/null | grep -E 'NAME|job-gpu-test' || true
  echo; echo "== Session jobs =="
  kubectl get jobs -n "$NS" -l app.kubernetes.io/name=gpu-test-session 2>/dev/null || true
  echo; echo "== Session claims (DRA) =="
  kubectl get resourceclaims -A 2>/dev/null | grep -E 'NAMESPACE|gpu-test' || true
  echo; echo "== Session claim templates (DRA) =="
  kubectl get resourceclaimtemplates -n "$NS" 2>/dev/null || true
}

case "${1:-}" in
  submit)
    [ -n "${2:-}" ] || usage 1
    src="$2"; [ -f "$src" ] || { echo "fichier de session introuvable: $src" >&2; exit 1; }
    name="$(basename "$src")"; name="${name%.*}"
    echo "$name" | grep -Eq '^[a-z0-9]([-a-z0-9]*[a-z0-9])?$' \
      || { echo "nom de session '$name' non DNS-1123" >&2; exit 1; }
    dst="$SESSIONS_DIR/$name.toml"
    [ -e "$dst" ] && { echo "$dst existe déjà — un nom de session s'utilise une fois." >&2; exit 1; }
    kubectl -n "$NS" get job "gpu-test-$name" >/dev/null 2>&1 \
      && { echo "le job gpu-test-$name existe déjà — nom de session déjà utilisé." >&2; exit 1; }
    cp "$src" "$dst"
    echo "+ déposé $dst"
    echo "+ kubectl apply -f - (job gpu-test-$name)"
    render "$dst" | kubectl apply -n "$NS" -f -
    status
    ;;
  done|rm)
    [ -n "${2:-}" ] || usage 1
    name="$(basename "$2")"; name="${name%.*}"
    kubectl -n "$NS" delete job "gpu-test-$name" --ignore-not-found
    # le ResourceClaimTemplate est un objet distinct : le Job (et les claims
    # auto-créés) partent avec le TTL, mais pas le template.
    kubectl -n "$NS" delete resourceclaimtemplate "gpu-test-$name" --ignore-not-found
    if [ -e "$SESSIONS_DIR/$name.toml" ]; then
      mkdir -p "$SESSIONS_DIR/done"
      stamp="$(date -u +%Y%m%dT%H%M%SZ)"
      mv "$SESSIONS_DIR/$name.toml" "$SESSIONS_DIR/done/$name-$stamp.toml"
      echo "+ session $name archivée: gpu-test-sessions/done/$name-$stamp.toml"
    fi
    echo "+ résultats conservés sur le node: $NODE_RESULTS/gpu-test-$name/"
    ;;
  render)
    [ -n "${2:-}" ] || usage 1
    render "$2"
    ;;
  status)
    status
    ;;
  logs)
    [ -n "${2:-}" ] || usage 1
    ssh "$ARAGORN" "cat '$NODE_RESULTS/gpu-test-$(basename "$2")/session.log'"
    ;;
  fetch)
    [ -n "${2:-}" ] || usage 1
    name="$(basename "$2")"; name="${name%.*}"
    dest="${3:-$REPO/research/gpu-test-sessions/$name}"
    mkdir -p "$dest"
    scp -r "$ARAGORN:$NODE_RESULTS/gpu-test-$name/." "$dest/"
    echo "+ résultats dans $dest"
    ;;
  -h|--help|help|"")
    usage 0
    ;;
  *)
    echo "commande inconnue: $1" >&2; usage 1
    ;;
esac
