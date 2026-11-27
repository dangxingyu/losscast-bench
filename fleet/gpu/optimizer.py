"""LossCast-Bench GPU fleet optimizers and LR schedules (pure PyTorch).

build_optimizer(model, opt_cfg) -> CustomOptimizer over the parameter groups below.
Parameter groups (exact):
  * "matrix": 2-D weights inside transformer blocks (q/k/v/o, gate/up/down)
  * "embed":  token embedding, learned position embedding, untied lm_head
  * "scalar": norm gains / biases (never weight-decayed)
Weight decay (decoupled, multiplied by the scheduled lr: p -= lr * wd * p) applies
to "matrix" and "embed". Every group follows the same LR schedule multiplier.

Optimizers (`name`):
  adamw    : AdamW, bias-corrected, eps inside the sqrt-denominator sum.
  nadamw   : Adam with Nesterov momentum (Dozat 2016 form, no momentum-decay
             schedule) + decoupled wd.
  cautious : AdamW whose update is masked where sign(update) != sign(grad), rescaled
             by 1/mean(mask) (Liang et al. 2024).
  lion     : u = sign(b1*m + (1-b1)*g); m <- b2*m + (1-b2)*g (Chen et al. 2023).
  mars     : MARS-AdamW (Yuan et al. 2024): c = g + gamma*b1/(1-b1)*(g - g_prev),
             c clipped to unit L2 norm per tensor, then AdamW on c. gamma=extra.mars_gamma (0.025).
  muon     : "matrix" group: Nesterov momentum (extra.muon_momentum, 0.95), 5-step
             Newton-Schulz orthogonalisation (coeffs 3.4445,-4.7750,2.0315), update
             scaled by 0.2*sqrt(max(fan_out, fan_in)) (Moonlight RMS matching) so the
             same peak lr is AdamW-comparable; other groups use AdamW with lr
             extra.adam_lr (default: lr) and the same betas.
  signum   : m <- b1*m + (1-b1)*g; p -= lr*sign(m) (Bernstein et al. 2018) + decoupled wd.
  ademamix : AdEMAMix (Pagliardini et al. 2024): fast EMA m1 (beta1), slow EMA m2 (extra.beta3, default
             0.999), v (beta2); u = (m1/bc1 + alpha_t*m2) / (sqrt(v/bc2)+eps); alpha_t and beta3_t warmed up
             linearly / log-linearly over extra.t_warmup steps (default total_steps) from 0 / beta1.
  adafactor: Adafactor-style: factored second moment for 2-D tensors (row/col EMAs with beta2, full v for
             1-D), u = g/sqrt(v_hat), u clipped to RMS <= 1, then first moment (beta1) on u, decoupled wd.
  sfadamw  : Schedule-Free AdamW (Defazio et al. 2024): z-sequence Adam step, x = running average with
             weights lr_max(t)^2, parameters hold y = (1-beta1) z + beta1 x during training and are
             swapped to x for evaluation (eval_params/train_params). Use with lr_schedule "constant".
LR schedules (`lr_multiplier(step, sched)`): linear warmup from 0 over warmup_steps, then
  cosine : cosine from 1 to final_lr_ratio at total_steps
  linear : linear from 1 to final_lr_ratio
  wsd    : constant 1, then linear decay to final_lr_ratio over the last cooldown_steps
  wsd_sqrt: as wsd but the cooldown follows f + (1-f)(1 - sqrt(p)), p = cooldown progress
  constant
`python optimizer.py` runs a 200-step sanity check.
"""
import math

import torch


def lr_multiplier(step, sched):
    W = int(sched.get("warmup_steps", 0))
    T = int(sched["total_steps"])
    f = float(sched.get("final_lr_ratio", 0.0))
    kind = sched["lr_schedule"]
    if W > 0 and step < W:
        return (step + 1) / W
    if kind == "constant":
        return 1.0
    if kind == "cosine":
        p = min(1.0, (step - W) / max(1, T - W))
        return f + (1 - f) * 0.5 * (1 + math.cos(math.pi * p))
    if kind == "linear":
        p = min(1.0, (step - W) / max(1, T - W))
        return 1 - (1 - f) * p
    if kind in ("wsd", "wsd_sqrt"):
        C = int(sched.get("cooldown_steps", 0))
        if step < T - C:
            return 1.0
        p = min(1.0, (step - (T - C)) / max(1, C))
        if kind == "wsd_sqrt":  # 1 - sqrt cooldown (Hagele et al. 2024)
            return f + (1 - f) * (1 - math.sqrt(p))
        return 1 - (1 - f) * p
    raise ValueError(kind)


def param_groups(model):
    groups = {"matrix": [], "embed": [], "scalar": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2:
            groups["scalar"].append(p)
        elif name.startswith("embed") or name.startswith("pos_embed") or name.startswith("lm_head"):
            groups["embed"].append(p)
        else:
            groups["matrix"].append(p)
    return groups


@torch.no_grad()
def newton_schulz5(G, steps=5, eps=1e-7):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transpose = X.size(0) > X.size(1)
    if transpose:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transpose:
        X = X.T
    return X


class CustomOptimizer(torch.optim.Optimizer):
    def __init__(self, params, lr, name="adamw", weight_decay=0.0, beta1=0.9, beta2=0.95,
                 eps=1e-8, extra=None):
        extra = dict(extra or {})
        defaults = dict(lr=lr, base_lr=lr, weight_decay=weight_decay, beta1=beta1, beta2=beta2,
                        eps=eps, kind=name)
        super().__init__(params, defaults)
        self.name = name
        self.extra = extra

    def set_lr_multiplier(self, mult):
        for g in self.param_groups:
            g["lr"] = g["base_lr"] * mult

    @torch.no_grad()
    def step(self, closure=None, step_idx: int = 0):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            kind = g["kind"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                getattr(self, "_" + kind)(p, p.grad, g, self.state[p])
        return loss

    # --- update rules -------------------------------------------------------------
    def _decay(self, p, g):
        if g["weight_decay"] and g.get("decay", True):
            p.mul_(1 - g["lr"] * g["weight_decay"])

    def _adam_moments(self, grad, g, st):
        if "m" not in st:
            st["t"] = 0
            st["m"] = torch.zeros_like(grad, dtype=torch.float32)
            st["v"] = torch.zeros_like(grad, dtype=torch.float32)
        st["t"] += 1
        gr = grad.float()
        st["m"].lerp_(gr, 1 - g["beta1"])
        st["v"].mul_(g["beta2"]).addcmul_(gr, gr, value=1 - g["beta2"])
        bc1 = 1 - g["beta1"] ** st["t"]
        bc2 = 1 - g["beta2"] ** st["t"]
        denom = (st["v"] / bc2).sqrt_().add_(g["eps"])
        return gr, st["m"], bc1, denom

    def _adamw(self, p, grad, g, st):
        _, m, bc1, denom = self._adam_moments(grad, g, st)
        self._decay(p, g)
        p.add_((m / bc1 / denom).to(p.dtype), alpha=-g["lr"])

    def _nadamw(self, p, grad, g, st):
        gr, m, bc1, denom = self._adam_moments(grad, g, st)
        t = st["t"]
        b1 = g["beta1"]
        mhat = b1 * m / (1 - b1 ** (t + 1)) + (1 - b1) * gr / bc1
        self._decay(p, g)
        p.add_((mhat / denom).to(p.dtype), alpha=-g["lr"])

    def _cautious(self, p, grad, g, st):
        gr, m, bc1, denom = self._adam_moments(grad, g, st)
        u = m / bc1 / denom
        mask = (u * gr > 0).to(u.dtype)
        u = u * mask / mask.mean().clamp_(min=1e-3)
        self._decay(p, g)
        p.add_(u.to(p.dtype), alpha=-g["lr"])

    def _lion(self, p, grad, g, st):
        if "m" not in st:
            st["m"] = torch.zeros_like(grad, dtype=torch.float32)
        gr = grad.float()
        u = (st["m"] * g["beta1"] + gr * (1 - g["beta1"])).sign_()
        self._decay(p, g)
        p.add_(u.to(p.dtype), alpha=-g["lr"])
        st["m"].lerp_(gr, 1 - g["beta2"])

    def _mars(self, p, grad, g, st):
        gamma = float(self.extra.get("mars_gamma", 0.025))
        gr = grad.float()
        prev = st.get("g_prev")
        c = gr if prev is None else gr + gamma * g["beta1"] / (1 - g["beta1"]) * (gr - prev)
        c = c / c.norm().clamp(min=1.0)  # = c / n if n > 1 else c (exact), without a host sync
        st["g_prev"] = gr.clone()
        _, m, bc1, denom = self._adam_moments(c, g, st)
        self._decay(p, g)
        p.add_((m / bc1 / denom).to(p.dtype), alpha=-g["lr"])

    def _muon(self, p, grad, g, st):
        mom = float(self.extra.get("muon_momentum", 0.95))
        if "buf" not in st:
            st["buf"] = torch.zeros_like(grad, dtype=torch.float32)
        buf = st["buf"]
        gr = grad.float()
        buf.mul_(mom).add_(gr)
        u = gr.add(buf, alpha=mom)  # Nesterov
        o = newton_schulz5(u).float()
        scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
        self._decay(p, g)
        p.add_(o.to(p.dtype), alpha=-g["lr"] * scale)


def _signum(self, p, grad, g, st):
    if "m" not in st:
        st["m"] = torch.zeros_like(grad, dtype=torch.float32)
    st["m"].lerp_(grad.float(), 1 - g["beta1"])
    self._decay(p, g)
    p.add_(st["m"].sign().to(p.dtype), alpha=-g["lr"])


def _ademamix(self, p, grad, g, st):
    b1, b2 = g["beta1"], g["beta2"]
    b3 = float(self.extra.get("beta3", 0.999))
    alpha = float(self.extra.get("alpha", 5.0))
    tw = int(self.extra.get("t_warmup", 1))
    if "m1" not in st:
        st["t"] = 0
        st["m1"] = torch.zeros_like(grad, dtype=torch.float32)
        st["m2"] = torch.zeros_like(grad, dtype=torch.float32)
        st["v"] = torch.zeros_like(grad, dtype=torch.float32)
    st["t"] += 1
    t = st["t"]
    a_t = alpha * min(1.0, t / tw)
    fr = min(1.0, t / tw)
    b3_t = min(b3, math.exp(math.log(b1) * math.log(b3) / ((1 - fr) * math.log(b3) + fr * math.log(b1))))
    gr = grad.float()
    st["m1"].lerp_(gr, 1 - b1)
    st["m2"].lerp_(gr, 1 - b3_t)
    st["v"].mul_(b2).addcmul_(gr, gr, value=1 - b2)
    denom = (st["v"] / (1 - b2 ** t)).sqrt_().add_(g["eps"])
    u = (st["m1"] / (1 - b1 ** t) + a_t * st["m2"]) / denom
    self._decay(p, g)
    p.add_(u.to(p.dtype), alpha=-g["lr"])


def _adafactor(self, p, grad, g, st):
    b1, b2, eps = g["beta1"], g["beta2"], 1e-30
    gr = grad.float()
    if "t" not in st:
        st["t"] = 0
        st["m"] = torch.zeros_like(gr)
        if gr.ndim == 2:
            st["r"] = torch.zeros(gr.shape[0], device=gr.device)
            st["c"] = torch.zeros(gr.shape[1], device=gr.device)
        else:
            st["v"] = torch.zeros_like(gr)
    st["t"] += 1
    bc2 = 1 - b2 ** st["t"]
    g2 = gr * gr + eps
    if gr.ndim == 2:
        st["r"].mul_(b2).add_(g2.mean(1), alpha=1 - b2)
        st["c"].mul_(b2).add_(g2.mean(0), alpha=1 - b2)
        v = torch.outer(st["r"], st["c"]) / st["r"].mean().clamp_(min=eps) / bc2
    else:
        st["v"].mul_(b2).add_(g2, alpha=1 - b2)
        v = st["v"] / bc2
    u = gr / v.sqrt().add_(1e-8)
    u.div_((u.pow(2).mean().sqrt() / 1.0).clamp_(min=1.0))
    st["m"].lerp_(u, 1 - b1)
    self._decay(p, g)
    p.add_(st["m"].to(p.dtype), alpha=-g["lr"])


def _sfadamw(self, p, grad, g, st):
    b1, b2 = g["beta1"], g["beta2"]
    if "z" not in st:
        st["t"] = 0
        st["z"] = p.detach().float().clone()
        st["x"] = p.detach().float().clone()
        st["v"] = torch.zeros_like(st["z"])
        st["wsum"] = 0.0
        st["lr_max"] = 0.0
    st["t"] += 1
    gr = grad.float()
    st["v"].mul_(b2).addcmul_(gr, gr, value=1 - b2)
    denom = (st["v"] / (1 - b2 ** st["t"])).sqrt_().add_(g["eps"])
    y = p.detach().float()
    upd = gr / denom
    if g["weight_decay"]:
        upd.add_(y, alpha=g["weight_decay"])
    lr = g["lr"]
    st["lr_max"] = max(st["lr_max"], lr)
    w = st["lr_max"] ** 2
    st["wsum"] += w
    c = w / st["wsum"] if st["wsum"] > 0 else 0.0
    st["z"].add_(upd, alpha=-lr)
    st["x"].lerp_(st["z"], c)
    p.copy_(((1 - b1) * st["z"] + b1 * st["x"]).to(p.dtype))


for _f in (_signum, _ademamix, _adafactor, _sfadamw):
    setattr(CustomOptimizer, _f.__name__, _f)


@torch.no_grad()
def eval_params(opt):
    """Schedule-Free: swap parameters to the averaged sequence x for evaluation (no-op otherwise)."""
    for grp in opt.param_groups:
        if grp["kind"] == "sfadamw":
            for p in grp["params"]:
                st = opt.state.get(p, {})
                if "x" in st:
                    st["y_saved"] = p.detach().clone()
                    p.copy_(st["x"].to(p.dtype))


@torch.no_grad()
def train_params(opt):
    for grp in opt.param_groups:
        if grp["kind"] == "sfadamw":
            for p in grp["params"]:
                st = opt.state.get(p, {})
                if "y_saved" in st:
                    p.copy_(st.pop("y_saved"))


def build_optimizer(model, opt):
    name = opt["name"]
    extra = dict(opt.get("extra") or {})
    groups = param_groups(model)
    common = dict(beta1=opt.get("beta1", 0.9), beta2=opt.get("beta2", 0.95), eps=opt.get("eps", 1e-8))
    lr, wd = float(opt["lr"]), float(opt.get("weight_decay", 0.0))
    pg = []
    if name == "muon":
        alr = float(extra.get("adam_lr", lr))
        pg.append(dict(params=groups["matrix"], kind="muon", lr=lr, base_lr=lr, weight_decay=wd))
        pg.append(dict(params=groups["embed"], kind="adamw", lr=alr, base_lr=alr, weight_decay=wd))
        pg.append(dict(params=groups["scalar"], kind="adamw", lr=alr, base_lr=alr, weight_decay=0.0))
    else:
        pg.append(dict(params=groups["matrix"] + groups["embed"], kind=name, lr=lr, base_lr=lr, weight_decay=wd))
        pg.append(dict(params=groups["scalar"], kind=name, lr=lr, base_lr=lr, weight_decay=0.0))
    pg = [x for x in pg if x["params"]]
    return CustomOptimizer(pg, lr=lr, name=name, weight_decay=wd, extra=extra, **common)


OPTIMIZER_DEFAULTS = {"name": "adamw", "lr": 3e-3, "weight_decay": 0.1, "beta1": 0.9, "beta2": 0.95,
                      "eps": 1e-8, "grad_clip": 1.0, "extra": {}}

if __name__ == "__main__":
    torch.manual_seed(0)
    for name in ["adamw", "nadamw", "cautious", "lion", "mars", "muon", "signum", "ademamix", "adafactor", "sfadamw"]:
        net = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
        cfg = dict(OPTIMIZER_DEFAULTS, name=name, lr=3e-4 if name in ("lion", "signum") else 3e-3,
                   extra={"t_warmup": 200} if name == "ademamix" else {})
        net.named_parameters_orig = net.named_parameters
        o = build_optimizer(net, cfg)
        X = torch.randn(256, 16)
        Y = X[:, :1] * 2 - X[:, 1:2]
        l0 = None
        for s in range(200):
            loss = ((net(X) - Y) ** 2).mean()
            l0 = l0 if l0 is not None else loss.item()
            o.zero_grad()
            loss.backward()
            o.step(step_idx=s)
        eval_params(o)
        loss = ((net(X) - Y) ** 2).mean()
        train_params(o)
        assert math.isfinite(loss.item()) and loss.item() < l0, (name, l0, loss.item())
        print(name, "ok", round(l0, 4), "->", round(loss.item(), 4))
