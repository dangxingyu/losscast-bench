"""Text of the project page. Static prose lives here; numbers and result paragraphs come from page_data.json."""
from __future__ import annotations


def paras(items, P):
    """items: list of {"en":..., "zh":...} or str."""
    out = []
    for it in items or []:
        if isinstance(it, str):
            out.append(P(it))
        else:
            out.append(P(it["en"], it.get("zh")))
    return "\n".join(out)


def page_body(data, figs, stats, T, P, fmt, table) -> str:
    runs, pts, dup = stats["runs"], stats["pts"], stats["dup"]
    counter = [0]

    def FIG():
        counter[0] += 1
        return f'<b>{T(f"Figure {counter[0]}.", f"图 {counter[0]}。")}</b> '

    upd = data.get("updated", "")
    h = []
    h.append('<header class="col">')
    h.append(f'<h1>{T("LossCast-Bench: predicting a pretraining loss curve from its recipe", "LossCast-Bench：从训练配方预测预训练损失曲线")}</h1>')
    h.append(P("Given the full recipe of a language-model pretraining run (architecture, optimizer, data, schedule, "
               "as JSON and source code), predict the evaluation loss at every checkpoint before the run exists. "
               "Version 1 adds a hidden test of new runs trained with two seeds, a scorer that weights every run "
               "equally, NCPL run by us on the same configs, a track for LLM agents, and a data fleet.",
               "给定一次语言模型预训练的完整配方（结构、优化器、数据、学习率计划，以 JSON 和源代码给出），在训练开始之前"
               "预测每个检查点的验证损失。第 1 版加入：由我们新训练、每个配置两个种子的隐藏测试集；每次运行等权的评分；"
               "由我们在同一批配置上运行的 NCPL；面向 LLM 智能体的赛道；以及一个数据车队。", "dek"))
    h.append(f'<div class="byline">{T("Updated", "更新于")} {upd} · '
             '<a href="https://github.com/dangxingyu/losscast-bench">GitHub</a> · '
             '<a href="https://github.com/dangxingyu/losscast-bench/blob/master/spec/EVAL_SPEC.md">EVAL_SPEC</a> · '
             '<a href="https://github.com/dangxingyu/losscast-bench/blob/master/spec/LLM_TRACK.md">LLM_TRACK</a></div>')
    h.append("</header>")

    # ---------------- TL;DR
    h.append('<section class="col"><div class="tldr">')
    h.append(f'<h2>{T("Summary", "摘要")}</h2>')
    h.append(paras(data.get("tldr"), P) or P("Results are being collected.", "结果正在收集中。"))
    h.append("</div></section>")

    # ---------------- Task
    h.append('<section class="col">')
    h.append(f'<h2>{T("What a predictor is asked to do", "预测器要做什么")}</h2>')
    h.append(P("A run is described by <code>config.json</code> (model shape, optimizer and its hyper-parameters, "
               "tokenizer, data and eval set, batch, sequence length, schedule, eval steps) and, where available, the "
               "<code>model.py</code> and <code>optimizer.py</code> that ran (the 5,086 runs converted from NCPL's "
               "logs have none; nanochat and the new fleet runs do). The predictor returns one loss value "
               "per eval step. The figure shows what the targets look like: at fixed size and tokens, the optimizer "
               "and the learning rate move the whole curve, and the final cooldown bends it.",
               "每次运行由 <code>config.json</code>（模型形状、优化器及其超参数、分词器、数据与验证集、批大小、序列长度、"
               "学习率计划、评估步）描述；有代码的运行还附带实际运行的 <code>model.py</code> 和 <code>optimizer.py</code>（从 NCPL 日志转换来的 5,086 个运行没有代码，nanochat 和新车队运行有）。"
               "预测器为每个评估步给出一个损失值。下图是目标曲线的样子：在相同规模和 token 数下，优化器和学习率会移动整条曲线，"
               "末段的退火会让曲线弯折。"))
    h.append("</section>")
    h.append(f'<div class="wide"><figure>{figs["task"]}<figcaption>' + FIG()
             + T("Validation runs from the three public sources. Left: Marin 1.2B models trained on 24B tokens with "
                 "four optimizers (eval loss on C4-en). Middle: StepLaw 908M models at batch 64 x 2048 tokens with four "
                 "peak learning rates (training loss). Right: nanochat d24 runs with four matrix learning rates. "
                 + ("Dashed lines: predictions of the best train-only baseline. " if data.get("fig1_preds") else "")
                 + "The three panels are on different loss scales because they use different tokenizers and eval sets.",
                 "三个公开来源的验证集运行。左：Marin 12 亿参数模型、240 亿 token、四种优化器（C4-en 验证损失）。"
                 "中：StepLaw 9.08 亿参数模型、批大小 64×2048 token、四个峰值学习率（训练损失）。右：nanochat d24、四个矩阵学习率。"
                 + ("虚线：只用训练集做模型选择的最佳基线的预测。" if data.get("fig1_preds") else "")
                 + "三个面板的损失尺度不同，因为分词器和验证集不同。")
             + "</figcaption></figure></div>")

    # ---------------- Val results
    h.append('<section class="col">')
    h.append(f'<h2>{T("Validation results with train-only model selection", "只用训练集做模型选择的验证集结果")}</h2>')
    h.append(P("The public validation split keeps NCPL's out-of-distribution rule: the 1,109 Marin and StepLaw runs "
               "above 430M parameters, while training runs are all at or below 430M. Every prediction there is a scale "
               "extrapolation. In v0 we chose models and blend weights on this split and then reported on it, so the "
               "v0 comparison with NCPL was not clean. Below, every baseline is retrained with all choices made on an "
               "internal split of the training data, and NCPL's released checkpoint is run by us on the same runs.",
               "公开验证集沿用 NCPL 的分布外划分：1,109 个 4.3 亿参数以上的 Marin 与 StepLaw 运行，而训练集全部不超过 4.3 亿参数，"
               "因此每个预测都是规模外推。v0 在这个划分上选择模型和融合权重，再在同一划分上报告结果，所以 v0 与 NCPL 的比较并不干净。"
               "下面每个基线都只在训练集的内部划分上做全部选择后重新训练，NCPL 发布的检查点也由我们在同一批运行上运行。"))
    h.append(paras(data.get("val_paras"), P))
    h.append("</section>")
    if figs["val"]:
        h.append(f'<div class="wide"><figure>{figs["val"]}<figcaption>' + FIG()
                 + T(data.get("val_caption", {}).get("en", ""), data.get("val_caption", {}).get("zh"))
                 + "</figcaption></figure></div>")
    if data.get("val_table"):
        vt = data["val_table"]
        h.append('<section class="col">' + table(vt["head"], vt["rows"], set(vt.get("num_cols", []))))
        h.append(P(vt.get("note", ""), vt.get("note_zh"), "note") + "</section>")

    # ---------------- Hidden test
    h.append('<section class="col">')
    h.append(f'<h2>{T("How the hidden test is built", "隐藏测试集如何构建")}</h2>')
    h.append(P("The hidden test consists of runs that we train ourselves and never publish. Public data cannot serve "
               "as a test: anyone can download it, and a frontier language model may have read it during "
               "pretraining. Test runs are grouped into families. A family is one training pipeline (code, data, "
               "tokenizer, eval set) and one space of recipes. Each family also has public calibration runs from the "
               "same pipeline, so that a predictor can learn the family's loss level; the hidden runs lie beyond them "
               "along one axis.",
               "隐藏测试集由我们自己训练、从不公开的运行组成。公开数据不能当测试集：任何人都能下载，前沿语言模型也可能在预训练中读到过。"
               "测试运行按族（family）分组。一个族是一条训练流水线（代码、数据、分词器、验证集）加一个配方空间。"
               "每个族还有来自同一流水线的公开校准运行，让预测器能学到该族的损失水平；隐藏运行沿某一个轴位于校准运行之外。"))
    fam = data.get("families_table") or {
        "head": ["Part", "Family", "Pipeline", "Public calibration", "Hidden runs"],
        "rows": [
            ["A", "Marin-matched", "Marin optimizer-sweep recipe, Levanter on TPU v4, Llama-3 tokenizer, Paloma C4-en eval",
             "published Marin runs (130M, 300M), if the reproduction check passes",
             "520M (1.2B later), new hyper-parameters for several optimizers"],
            ["A", "StepLaw-matched (GPU)", "StepLaw shapes, AdamW, cosine to 1e-5; PyTorch on GPU; DCLM-baseline, GPT-NeoX tokenizer, held-out DCLM and C4-en eval",
             "72M-372M, Sobol over learning rate and batch", "451M"],
            ["B", "new schedules (GPU)", "same GPU pipeline", "cosine", "WSD with 10/20/30% decay, 1-sqrt cooldown"],
            ["B", "new optimizers (GPU)", "same GPU pipeline", "AdamW, NAdamW, Cautious, Mars, Muon, Lion",
             "AdEMAMix, signum, Adafactor, Schedule-Free AdamW"],
            ["B", "architecture, scale, length", "fleet pipelines", "planned", "GQA, SwiGLU, aspect ratio; >= 2B params; >= 80 tokens/param"],
        ]}
    h.append(table(fam["head"], fam["rows"]))
    h.append(P("<b>Two seeds per config, and the floor.</b> Two runs that differ only in the random seed end at "
               "different losses. A predictor never sees the seed, so the best it can do is predict their mean. "
               "Each hidden config is therefore trained twice, the target is the seed-mean curve, and the floor is "
               "the mean of |seed 1 &minus; seed 2| / 2, which for independent Gaussian seed noise is distributed like "
               "the error of a perfect predictor. Every metric is printed with its floor.",
               "<b>每个配置两个种子，以及下限。</b>只差随机种子的两次运行，最终损失也不同。预测器看不到种子，最多只能预测两者的均值。"
               "所以每个隐藏配置训练两次，目标是两个种子的平均曲线，下限是 |种子1 &minus; 种子2| / 2 的均值；在种子噪声独立且服从高斯分布时，"
               "它与完美预测器的误差同分布。每个指标都和它的下限一起报告。"))
    h.append(P("<b>Metric and weighting.</b> For each config we take the mean absolute error over the checkpoints in "
               "the last 90% of training (curve MAE, in nats) and the error at the final checkpoint. Each config weighs "
               "the same within its family, and each family weighs the same in the overall score. v0 pooled all "
               "(run, step) points, which let StepLaw, with about 87 checkpoints per run against about 24 for Marin, "
               "dominate the score (Figure 3). Final-loss MAE, RMSE and Spearman correlation per family are reported "
               "for comparison with NCPL's Table 1. Two predictors are compared with a paired bootstrap over configs, "
               "and one is called better only if the 95% interval of the difference excludes zero.",
               "<b>指标与加权。</b>对每个配置，取训练后 90% 区间内各检查点的平均绝对误差（曲线 MAE，单位 nats），以及最后一个检查点的误差。"
               "族内每个配置等权，总分中每个族等权。v0 把所有 (运行, 步) 点混在一起平均，StepLaw 每次运行约 87 个检查点、Marin 约 24 个，"
               "于是 StepLaw 主导了分数（图 3）。为了和 NCPL 表 1 对比，也按族报告最终损失的 MAE、RMSE 和 Spearman 相关。"
               "两个预测器用按配置配对的 bootstrap 比较，只有差值的 95% 区间不含 0 时才说一个更好。"))
    h.append("</section>")
    h.append(f'<div class="wide"><figure>{figs["weighting"]}<figcaption>' + FIG()
             + T(f"Share of each source in the public validation split, counted by runs (the v1 weight) and by pooled "
                 f"(run, step) points (the v0 weight). Val has {runs.get('marin',0)} Marin, {runs.get('steplaw',0)} "
                 f"StepLaw and {runs.get('nanochat',0)} nanochat runs.",
                 f"公开验证集中各来源所占比例：按运行计（v1 的权重）与按混合的 (运行, 步) 点计（v0 的权重）。验证集有 "
                 f"{runs.get('marin',0)} 个 Marin、{runs.get('steplaw',0)} 个 StepLaw、{runs.get('nanochat',0)} 个 nanochat 运行。")
             + "</figcaption></figure></div>")

    h.append('<section class="col">')
    h.append(f'<h3>{T("How large is the floor? A first estimate from public data", "下限有多大？来自公开数据的初步估计")}</h3>')
    h.append(P(f"The public Marin data already contains a rough version of the seed experiment. {dup['n_runs']} Marin "
               f"runs fall into {dup['n_groups']} groups whose recorded configs are identical. Some are re-runs, some "
               f"differ in settings the logs do not record, so this overestimates seed noise. Within these groups the "
               f"final losses differ by a median of {dup['median']:.4f} nats and a mean of {dup['mean']:.4f} "
               f"(half the pairwise difference, {dup['n_pairs']} pairs). The best final-loss MAE on Marin validation "
               f"is 0.013 (NCPL-intermediate), several times larger, so most of the error of current predictors is not seed noise.",
               f"公开的 Marin 数据里已经有一个粗糙版本的种子实验：{dup['n_runs']} 个 Marin 运行落在 {dup['n_groups']} 组里，"
               f"每组记录下来的配置完全相同。其中有的是重跑，有的在日志未记录的设置上不同，所以这会高估种子噪声。"
               f"组内最终损失之差（成对差值的一半，共 {dup['n_pairs']} 对）的中位数是 {dup['median']:.4f} nats，均值 {dup['mean']:.4f}。"
               f"Marin 验证集上最好的最终损失 MAE 是 0.013（NCPL-intermediate），大好几倍，因此当前预测器的大部分误差不是种子噪声。"))
    h.append("</section>")
    h.append(f'<div class="wide"><figure>{figs["dup"]}<figcaption>' + FIG()
             + T(f"Half the difference in final loss between two public Marin runs with identical recorded configs "
                 f"({dup['n_pairs']} pairs from {dup['n_groups']} groups). Bars give the share of pairs in each range (nats).",
                 f"记录配置完全相同的两个公开 Marin 运行之间最终损失差值的一半（来自 {dup['n_groups']} 组的 {dup['n_pairs']} 对）。"
                 f"柱子表示落在各区间（nats）的配对比例。")
             + "</figcaption></figure></div>")

    if figs["seeds"]:
        h.append('<section class="col">')
        h.append(f'<h3>{T("Seed noise in the first fleet runs", "首批车队运行中的种子噪声")}</h3>')
        h.append(paras(data.get("seed_paras"), P))
        h.append("</section>")
        h.append(f'<div class="wide"><figure>{figs["seeds"]}<figcaption>' + FIG()
                 + T(data.get("seed_caption", {}).get("en", ""), data.get("seed_caption", {}).get("zh"))
                 + "</figcaption></figure></div>")

    h.append('<section class="col">')
    h.append(P("<b>Submissions.</b> A predictor is submitted as code. The eval server runs it in a sandbox without "
               "network on the hidden configs, giving it only the config and the code files under opaque ids, and "
               "releases family-level metrics with intervals and floors. Per-config errors are never released, each "
               "submitter gets one test evaluation per week, and every evaluation is listed.",
               "<b>提交方式。</b>预测器以代码形式提交。评测服务器在无网络的沙箱里，对隐藏配置运行它，只提供配置和代码文件（使用不透明的编号），"
               "公布按族汇总的指标、置信区间和下限。逐配置的误差从不公开；每个提交者每周只能评测一次；每一次评测都会列出。"))
    h.append("</section>")

    # ---------------- LLM track
    h.append('<section class="col">')
    h.append(f'<h2>{T("The LLM-predictor track", "LLM 预测器赛道")}</h2>')
    h.append(P("A frontier LLM agent can read a recipe, its code and thousands of public curves, and write a "
               "prediction. To make that a measurement, each tier fixes what the agent can do, and the harness enforces it. Every result reports tokens and wall time per prediction, "
               "because cost is part of the answer.",
               "前沿 LLM 智能体可以读配方、读代码、读上千条公开曲线，然后写出预测。为了让它成为一种测量，每一档规定智能体能做什么，"
               "由评测框架强制执行。每个结果都报告每次预测的 token 数和耗时，因为成本也是答案的一部分。"))
    h.append(table(
        [T("Tier", "档"), T("Allowed", "允许"), T("Enforced by", "强制方式")],
        [["T0", T("read and search the bundle (configs, code, public curves); write predictions",
                  "读取和搜索资料包（配置、代码、公开曲线）；写预测"),
          T("tool allowlist (Read, Glob, Grep, Write to one file); path hook; transcript audit",
            "工具白名单（Read、Glob、Grep、只写一个文件）；路径钩子；对话记录审计")],
         ["T1", T("T0 plus Python on CPU: fit models to public data, count parameters and FLOPs. Not allowed: running "
                  "or training the target model or any shrunk copy, or any network on token inputs",
                  "T0 加上 CPU 上的 Python：在公开数据上拟合模型，计算参数量和 FLOPs。不允许：运行或训练目标模型或任何缩小的副本，"
                  "或任何以 token 为输入的网络"),
          T("no network, no GPU, no tokenizers or text; 2 CPU-hours, 8 GB; import hook blocks run code and "
            "embedding/attention layers; logs of every script",
            "无网络、无 GPU、无分词器和文本；2 CPU 小时、8 GB；导入钩子阻止运行代码与嵌入/注意力层；记录每个脚本")],
         ["T2", T("T1 plus small pilot runs (at most 1/4 of the target's parameters) through the harness, within "
                  "0.3%, 1% or 3% of the target's FLOPs",
                  "T1 加上通过评测框架发起的小规模试跑（参数量不超过目标的 1/4），总算力不超过目标 FLOPs 的 0.3%、1% 或 3%"),
          T("pilot API is the only accelerator access; FLOPs metered before launch",
            "试跑 API 是唯一的加速器入口；启动前计量 FLOPs")]]))
    h.append(paras(data.get("llm_paras"), P))
    h.append("</section>")
    if figs["llm"]:
        h.append(f'<div class="wide"><figure>{figs["llm"]}<figcaption>' + FIG()
                 + T(data.get("llm_caption", {}).get("en", ""), data.get("llm_caption", {}).get("zh"))
                 + "</figcaption></figure></div>")
    if data.get("llm_table"):
        lt = data["llm_table"]
        h.append('<section class="col">' + table(lt["head"], lt["rows"], set(lt.get("num_cols", [])))
                 + (P(lt["note"], lt.get("note_zh"), "note") if lt.get("note") else "") + "</section>")

    # ---------------- Data
    h.append('<section class="col">')
    h.append(f'<h2>{T("The data", "数据")}</h2>')
    h.append(table(
        [T("Source", "来源"), T("Train", "训练"), T("Val", "验证"), T("Params", "参数量"), T("Loss", "损失")],
        [["Marin optimizer sweeps (via NCPL)", "2,134", "415", "130M-1.2B",
          T("C4-en eval loss, 11 optimizers", "C4-en 验证损失，11 种优化器")],
         ["StepLaw (via NCPL)", "1,843", "694", "72M-908M", T("training loss, AdamW lr x batch", "训练损失，AdamW 学习率×批大小")],
         ["nanochat / autoresearch", "590", "220", "d8-d24", T("training loss, Muon + AdamW", "训练损失，Muon + AdamW")]]
        + [[r["name"], str(r["train"]), str(r["val"]), r["params"], T(r["loss_en"], r.get("loss_zh"))]
           for r in data.get("fleet_data_rows", [])],
        num_cols={1, 2}))
    h.append(P("The public runs come from published sweeps. To grow the data toward a world model of training, the v1 "
               "fleet packs many short runs onto idle TPUs and GPUs and records each run the same way: the complete "
               "config, the code that ran and its commit, one tokenizer and fixed held-out eval sets per family, eval "
               "at fixed token intervals, repeated seeds, and a Sobol design over size, shape, learning rate, weight "
               "decay, batch, warmup and schedule, optimizer, sequence length and data mix. Public runs join the "
               "training data; hidden runs stay in private storage.",
               "公开运行来自已发表的扫参。为了让数据朝训练世界模型的方向增长，v1 车队把大量短训练塞进空闲的 TPU 和 GPU，并用同一方式记录每次运行："
               "完整配置、实际运行的代码及其提交号、每族一个分词器和固定的留出验证集、按固定 token 间隔评估、重复种子，"
               "以及在规模、形状、学习率、权重衰减、批大小、预热与学习率计划、优化器、序列长度和数据配比上的 Sobol 设计。"
               "公开运行加入训练数据，隐藏运行只存放在私有存储中。"))
    h.append(paras(data.get("fleet_paras"), P))
    if data.get("fleet_table"):
        ft = data["fleet_table"]
        h.append(table(ft["head"], ft["rows"], set(ft.get("num_cols", []))))
    h.append("</section>")

    # ---------------- Leaderboard
    h.append('<section class="col">')
    h.append(f'<h2>{T("Leaderboard", "排行榜")}</h2>')
    h.append(paras(data.get("leaderboard_paras"), P) or P(
        "The hidden test is not frozen yet, so there is no test leaderboard. Validation numbers are above.",
        "隐藏测试集尚未冻结，因此还没有测试排行榜。验证集结果见上文。"))
    h.append("</section>")

    # ---------------- Limits
    h.append('<section class="col">')
    h.append(f'<h2>{T("Limits and corrections", "局限与更正")}</h2>')
    h.append(paras(data.get("limits"), P))
    h.append("</section>")

    # ---------------- Take part
    h.append('<section class="col">')
    h.append(f'<h2>{T("Taking part", "参与方式")}</h2>')
    h.append(P('To build a predictor, follow <a href="https://github.com/dangxingyu/losscast-bench/blob/master/PREDICT.md">'
               'PREDICT.md</a>. To contribute runs, follow <a href="https://github.com/dangxingyu/losscast-bench/blob/master/CONTRIBUTE.md">'
               'CONTRIBUTE.md</a>; runs with two seeds, a fixed eval set and the code that ran help most.',
               '想构建预测器，请看 <a href="https://github.com/dangxingyu/losscast-bench/blob/master/PREDICT.md">PREDICT.md</a>。'
               '想贡献运行，请看 <a href="https://github.com/dangxingyu/losscast-bench/blob/master/CONTRIBUTE.md">CONTRIBUTE.md</a>；'
               '带两个种子、固定验证集和实际运行代码的运行最有用。'))
    h.append("<pre>git clone https://github.com/dangxingyu/losscast-bench.git\ncd losscast-bench && pip install -e .\n"
             "losscast-score -p predictions.json --split val</pre>")
    h.append(f'<h2>{T("References", "参考文献")}</h2><ol class="refs">'
             '<li>Zhang, Wen, Ma. Configuration-to-Performance Scaling Law with Neural Ansatz (NCPL). '
             '<a href="https://arxiv.org/abs/2602.10300">arXiv 2602.10300</a>, 2026. Code: '
             '<a href="https://github.com/zhqwqwq/Configuration-to-Performance-Scaling-Law">github.com/zhqwqwq/Configuration-to-Performance-Scaling-Law</a>.</li>'
             '<li>Marin optimizer-scaling sweeps. <a href="https://github.com/marin-community/marin">github.com/marin-community/marin</a>.</li>'
             '<li>StepLaw: Predictable Scale hyper-parameter sweeps. <a href="https://github.com/step-law/steplaw">github.com/step-law/steplaw</a>.</li>'
             '<li>Hoffmann et al. Training Compute-Optimal Large Language Models (Chinchilla). 2022.</li>'
             '<li>Karpathy. nanochat and autoresearch. <a href="https://github.com/karpathy/nanochat">github.com/karpathy/nanochat</a>.</li>'
             "</ol>")
    h.append(f'<footer>{T("Generated by docs/pagegen/build_page.py.", "由 docs/pagegen/build_page.py 生成。")}</footer>')
    h.append("</section>")
    return "\n".join(h)
