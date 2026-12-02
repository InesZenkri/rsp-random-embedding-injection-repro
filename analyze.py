"""Rebuilds figures and the fp16-vs-bf16 comparison from results/*.json."""
import json, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
L = lambda n: json.load(open(f"results/{n}.json"))
fn, fs = L("math500_fp16_baseline_per_problem"), L("math500_fp16_suffix_per_problem")
bn, bs = L("first32_bf16_baseline_per_problem"), L("first32_bf16_suffix_per_problem")
acc = lambda r: 100 * sum(x["ok"] for x in r) / len(r)
C = {"base": "#8a8f98", "rsp": "#2b6cb0", "paper": "#d69e2e"}

# 1. baseline vs suffix vs paper
fig, ax = plt.subplots(figsize=(5.5, 4))
w = 0.36; xs = [0, 1]
ours = [acc(fn), acc(fs)]; paper = [34.40, 51.00]
b1 = ax.bar([x - w/2 for x in xs], ours, w, color=C["rsp"], label="this repro (fp16, seed 15)")
b2 = ax.bar([x + w/2 for x in xs], paper, w, color=C["paper"], label="paper (Table 10, single seed)")
for b in list(b1) + list(b2): ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=9)
ax.set_xticks(xs); ax.set_xticklabels(["baseline", "suffix RSP (L=20)"]); ax.set_ylim(0, 65)
ax.set_ylabel("MATH-500 accuracy (%)"); ax.set_title("Qwen2.5-Math-1.5B base, ChatML, greedy"); ax.legend(frameon=False, fontsize=8, loc="upper left")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("figures/math500_baseline_vs_suffix.png", dpi=160); plt.close(fig)

# 2. fp16 vs bf16 on first 32
fig, ax = plt.subplots(figsize=(5.5, 4))
vals = {"fp16": [acc(fn[:32]), acc(fs[:32])], "bf16": [acc(bn), acc(bs)]}
b1 = ax.bar([x - w/2 for x in xs], vals["fp16"], w, color=C["rsp"], label="fp16")
b2 = ax.bar([x + w/2 for x in xs], vals["bf16"], w, color=C["base"], label="bf16 (repo default)")
for b in list(b1) + list(b2): ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1, f"{b.get_height():.1f}", ha="center", fontsize=9)
ax.set_xticks(xs); ax.set_xticklabels(["baseline", "suffix RSP"]); ax.set_ylim(0, 80)
ax.set_ylabel("accuracy on first 32 problems (%)"); ax.set_title("fp16 vs bf16, first 32 MATH-500 problems"); ax.legend(frameon=False, fontsize=8, loc="upper left")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("figures/first32_fp16_vs_bf16.png", dpi=160); plt.close(fig)

# 3. accuracy by difficulty level
fig, ax = plt.subplots(figsize=(5.5, 4))
lv = [1, 2, 3, 4, 5]
def by(r): 
    c = collections.defaultdict(lambda: [0, 0])
    for x in r: c[x["level"]][0] += x["ok"]; c[x["level"]][1] += 1
    return [100 * c[l][0] / c[l][1] for l in lv]
ax.plot(lv, by(fn), "o-", color=C["base"], label="baseline"); ax.plot(lv, by(fs), "o-", color=C["rsp"], label="suffix RSP")
ax.set_xticks(lv); ax.set_xlabel("MATH difficulty level"); ax.set_ylabel("accuracy (%)"); ax.set_ylim(0, 80); ax.legend(frameon=False)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("figures/math500_by_level.png", dpi=160); plt.close(fig)

# 4. truncation at the 3072-token limit
fig, ax = plt.subplots(figsize=(5.5, 4))
t = [sum(x["tok"] >= 3072 for x in fn), sum(x["tok"] >= 3072 for x in fs)]
bars = ax.bar(["baseline", "suffix RSP"], t, color=[C["base"], C["rsp"]], width=0.5)
for b in bars: ax.text(b.get_x() + b.get_width()/2, b.get_height() + 3, f"{int(b.get_height())}", ha="center")
ax.set_ylabel("answers cut off at 3072 tokens (of 500)"); ax.set_ylim(0, 160)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("figures/math500_truncated_answers.png", dpi=160); plt.close(fig)

for name, f, b in (("baseline", fn[:32], bn), ("suffix", fs[:32], bs)):
    print(name, "fp16", sum(x["ok"] for x in f), "bf16", sum(x["ok"] for x in b),
          "same right/wrong", sum(x["ok"] == y["ok"] for x, y in zip(f, b)), "of 32",
          "identical final answer", sum(x["pred"] == y["pred"] for x, y in zip(f, b)), "of 32")
