#!/usr/bin/env python3
# Host comparison harness: official upstream PyTorch Kimodo (CPU) vs kimodo.cpp-plus
# C++ GGUF backend on the same fixed text embedding and initial noise.
# See docs/OFFICIAL_TORCH_CPU_COMPARISON.md. Paths below are for the local
# /root/work/kimodo-plus test host (upstream-src checkout, v1.2 safetensors and
# converted GGUF, build/agent-conflict/kmd-generate).
import sys, types, json, time, subprocess, os
from pathlib import Path
import numpy as np
import torch
if not hasattr(torch.compiler, 'is_compiling'):
    torch.compiler.is_compiling = lambda: False

# Stub heavy LLM2Vec-only deps (not used; we pass text_feat directly).
for name, attrs in {
    "peft": ["PeftModel"],
    "transformers": ["AutoConfig","AutoModel","AutoTokenizer","GemmaConfig","LlamaConfig","MistralConfig","PretrainedConfig","Qwen2Config"],
}.items():
    m = types.ModuleType(name)
    for a in attrs:
        setattr(m, a, type(a, (object,), {}))
    sys.modules[name] = m

ROOT = Path("/root/work/kimodo-plus/outputs/torch_compare")
UP = Path("/root/work/kimodo-plus/upstream-src")
sys.path.insert(0, str(UP))
from omegaconf import OmegaConf
from kimodo.model.loading import instantiate_from_dict
from kimodo.motion_rep.feature_utils import length_to_mask

FRAMES = 30
STEPS = 10
DIM = 369
EMB_SRC = Path("/root/work/kimodo-plus/repo/tests/integration/data/multiprompt_embedding.f32")
EMB = ROOT / "embedding.f32"
NOISE = ROOT / "noise.f32"
if not EMB.exists(): EMB.write_bytes(EMB_SRC.read_bytes())
if not NOISE.exists():
    g = torch.Generator().manual_seed(20261226)
    noise = torch.randn(1, FRAMES, DIM, generator=g, dtype=torch.float32)
    noise.numpy().astype("<f4").tofile(NOISE)
else:
    noise = torch.from_numpy(np.fromfile(NOISE, dtype="<f4").reshape(1, FRAMES, DIM))
noise = torch.from_numpy(np.fromfile(NOISE, dtype="<f4").reshape(1, FRAMES, DIM))
emb = torch.from_numpy(np.fromfile(EMB, dtype="<f4").reshape(1, 1, 4096))
print("emb stats", float(emb.mean()), float(emb.std()), "noise stats", float(noise.mean()), float(noise.std()))

# 1) C++ run
cppout = ROOT / "cpp"
subprocess.run(["rm", "-rf", str(cppout)])
(cppout / "features").mkdir(parents=True, exist_ok=True)
(cppout / "decoded").mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env.update(KIMODO_BACKEND="cpu", KIMODO_THREADS="4", KIMODO_TEXT_LAYER_CHUNK="4", KIMODO_TEXT_RESIDENT_LIMIT_MIB="512")
cmd = [
    "/root/work/kimodo-plus/repo/build/agent-conflict/kmd-generate",
    "/root/work/kimodo-data/models/kimodo-soma-rp-v1.2-f32.gguf", "-",
    "--embedding", str(EMB), "--noise-file", str(NOISE),
    "--frames", str(FRAMES), "--steps", str(STEPS), "--seed", "42",
    "--cfg-type", "separated", "--cfg-weight", "2.0,2.0",
    "--features-out", str(cppout / "features"), "--out", str(cppout / "decoded"), "--progress", "off",
]
t0 = time.time()
r = subprocess.run(cmd, cwd="/root/work/kimodo-plus/repo", env=env, capture_output=True, text=True)
print("cpp exit", r.returncode, "wall", time.time()-t0)
print("cpp stdout:", r.stdout[-500:])
print("cpp stderr:", r.stderr[-500:])
if r.returncode != 0: sys.exit(1)

# 2) Official PyTorch CPU
mdir = Path("/root/work/kimodo-data/models/kimodo-soma-rp-v1.2")
cfg = OmegaConf.load(mdir / "config.yaml")
mcfg = OmegaConf.to_container(OmegaConf.merge(cfg, {"checkpoint_dir": str(mdir)}), resolve=True)
mcfg.pop("checkpoint_dir", None)
mcfg["text_encoder"] = None
torch.set_num_threads(4)
t0 = time.time()
model = instantiate_from_dict(mcfg, overrides={"device": "cpu"})
model.eval()
print("model loaded in", time.time()-t0, flush=True)

pad_mask = length_to_mask(torch.tensor([FRAMES]))  # [1,T] bool
text_feat = emb
text_pad_mask = torch.ones((1, 1), dtype=torch.bool)
first_heading = torch.tensor([0.0])
num_steps_t = torch.tensor([STEPS])
use_timesteps = model.diffusion.space_timesteps(num_steps_t[0])[0]
model.diffusion.calc_diffusion_vars(use_timesteps)
cur = noise.clone()
t0 = time.time()
with torch.inference_mode():
    for i in list(range(STEPS))[::-1]:
        t = torch.tensor([i]*cur.size(0))
        cur = model.denoising_step(cur, pad_mask, text_feat, text_pad_mask, t, first_heading,
                                   None, None, num_steps_t, [2.0, 2.0], guide_masks=None, cfg_type=None)
print("official inference wall", time.time()-t0, flush=True)
# cur is normalized features (same convention as _generate); single-path calls inverse(is_normalized=True)
raw = model.motion_rep.unnormalize(cur)[0]  # [T,D] unnormalized features
raw_np = raw.detach().cpu().numpy().astype("<f4")
raw_np.tofile(ROOT / "official_features_raw.f32")
with torch.inference_mode():
    out = model.motion_rep.inverse(cur, is_normalized=True, return_numpy=False)
    # Save decoded fields
    np.savez(ROOT / "official_motion.npz", **{k: (v.detach().cpu().numpy() if hasattr(v,"detach") else np.asarray(v)) for k,v in out.items()})
print("saved official features/motion")

# 3) Compare features
cpp = np.fromfile(cppout / "features/features.f32", dtype="<f4").reshape(FRAMES, DIM).astype(np.float64)
off = raw_np.reshape(FRAMES, DIM).astype(np.float64)
diff = np.abs(cpp - off)
for name, sl in (("all", slice(0, DIM)), ("root[0:5]", slice(0, 5)), ("body[5:]", slice(5, DIM))):
    a = cpp[:, sl].ravel(); b = off[:, sl].ravel(); d = diff[:, sl].ravel()
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    cos = float(np.dot(a, b) / denom) if denom > 0 else float("nan")
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    print(f"FEAT {name:10s}: max={d.max():.6g} mean={d.mean():.6g} rms={np.sqrt((d*d).mean()):.6g} cos={cos:.10f} corr={corr:.10f}")
# per-frame cosine (all dims)
pf = []
for f in range(FRAMES):
    a=cpp[f]; b=off[f]; pf.append(float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)))
print("per-frame cos min/mean/max:", min(pf), sum(pf)/len(pf), max(pf))

# 4) Compare decoded root / rotations
root_cpp = np.fromfile(cppout / "decoded/root_positions.f32", dtype="<f4").reshape(FRAMES, 3).astype(np.float64)
root_off = np.asarray(out["root_positions"], dtype=np.float64).reshape(FRAMES, 3)
dr = np.abs(root_cpp - root_off)
print(f"ROOT: max={dr.max():.6g} mean={dr.mean():.6g} rms={np.sqrt((dr*dr).mean()):.6g}")

q_cpp = np.fromfile(cppout / "decoded/local_rotations_xyzw.f32", dtype="<f4").reshape(FRAMES, 30, 4).astype(np.float64)
def qxyzw_to_mat(q):
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    n=x*x+y*y+z*z+w*w; s=2.0/np.maximum(n,1e-12)
    xx,yy,zz=x*x*s,y*y*s,z*z*s; xy,xz,yz=x*y*s,x*z*s,y*z*s; wx,wy,wz=w*x*s,w*y*s,w*z*s
    R=np.empty(q.shape[:-1]+(3,3))
    R[...,0,0]=1-(yy+zz); R[...,0,1]=xy-wz; R[...,0,2]=xz+wy
    R[...,1,0]=xy+wz; R[...,1,1]=1-(xx+zz); R[...,1,2]=yz-wx
    R[...,2,0]=xz-wy; R[...,2,1]=yz+wx; R[...,2,2]=1-(xx+yy)
    return R
Rcpp = qxyzw_to_mat(q_cpp)
Roff = np.asarray(out["local_rot_mats"], dtype=np.float64)
print("rot shapes", Rcpp.shape, Roff.shape)
# geodesic angle
tr = np.einsum('...ij,...ij->...', Rcpp, Roff)
ang = np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))
print(f"ROT geodesic deg: max={ang.max():.6g} mean={ang.mean():.6g} p95={np.percentile(ang,95):.6g}")
summary = dict(
  frames=FRAMES, steps=STEPS,
  feat_all=dict(max=float(diff.max()), mean=float(diff.mean()), rms=float(np.sqrt((diff*diff).mean()))),
  root=dict(max=float(dr.max()), mean=float(dr.mean()), rms=float(np.sqrt((dr*dr).mean()))),
  rot_deg=dict(max=float(ang.max()), mean=float(ang.mean()), p95=float(np.percentile(ang,95))),
)
(ROOT / "summary.json").write_text(json.dumps(summary, indent=1))
