"""Throughput benchmark: tokens/s and MFU-ish numbers per shape (synthetic data, compiled)."""
import sys, time, json, os, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Model, count_params
from optimizer import build_optimizer
from fleet import SHAPES, make_spec
out = {}
ARCH = {"activation": "gelu", "norm_type": "layernorm", "rope": False, "tied_embeddings": True} if os.environ.get("SL") else None
for shape in sys.argv[1].split(","):
    for opt in sys.argv[2].split(","):
        s = make_spec("bench", shape, opt=opt, arch=ARCH, seq_len=int(os.environ.get("SEQ", 2048)))
        m = Model(dict(s["model"], max_seq_len=s["data"]["seq_len"])).cuda()
        def lf(xx):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = m(xx[:, :-1])
            return F.cross_entropy(lg.float().view(-1, lg.shape[-1]), xx[:, 1:].reshape(-1))
        f = torch.compile(lf)
        o = build_optimizer(m, s["optimizer"]); mb = int(sys.argv[3]) if len(sys.argv) > 3 else 64
        S = s["data"]["seq_len"]; x = torch.randint(0, 50000, (mb, S + 1), device="cuda")
        def step():
            f(x).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step(); o.zero_grad(set_to_none=True)
        t=time.time(); step(); step(); torch.cuda.synchronize(); tc=time.time()-t
        t = time.time(); n = 10
        for _ in range(n): step()
        torch.cuda.synchronize(); dt = (time.time() - t) / n
        tps = mb * S / dt; N = count_params(m)
        r = dict(params=N, nonemb=count_params(m, True), tok_s=tps, step_s=dt, compile_s=tc,
                 tflops=6 * N * tps / 1e12, mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        out[f"{shape}/{opt}"] = r; print(shape, opt, json.dumps({k: round(v, 3) for k, v in r.items()}), flush=True)
        del m, f, o; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
json.dump(out, open(os.path.join(os.environ.get("MK_EXEC_OUT", "/tmp"), "bench.json"), "w"), indent=1)
