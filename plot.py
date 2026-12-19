"""Charts and summary table: results/*.json -> results/*.png and results/SUMMARY.md."""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))
TAGS = ["stage1", "stage2", "stage3", "stage4", "stage5", "vllm"]
NAME = {"stage1": "1 sequential", "stage2": "2 static batch", "stage3": "3 + streaming",
        "stage4": "4 continuous batch", "stage5": "5 + paged KV", "vllm": "vLLM"}
def load_result(tag, scenario):
    path = f"results/{tag}_{scenario}.json"
    return json.load(open(path)) if os.path.exists(path) else None

burst = {t: r["results"] for t in TAGS if (r := load_result(t, "burst"))}
mixed = {t: r["results"] for t in TAGS if (r := load_result(t, "mixed"))}

def plot_burst_metric(metric, ylabel, fname, title):
    """One line per server: metric vs number of users."""
    plt.figure(figsize=(8, 4.5))
    for t, rs in burst.items():
        plt.plot([r["users"] for r in rs], [r[metric] for r in rs], "o-", label=NAME[t])
    plt.xscale("log", base=2); plt.xlabel("users at once"); plt.ylabel(ylabel); plt.title(title)
    plt.grid(alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(f"results/{fname}", dpi=150); plt.close()

plot_burst_metric("throughput_tok_s", "tokens / second (all users)", "e1_throughput.png", "E1: total throughput")
plot_burst_metric("latency_max", "seconds", "e1_last_user_wait.png", "E1: how long the last user waits")
plot_burst_metric("ttft_p50", "seconds", "e2_ttft.png", "E2: time to first word (median)")

if mixed:
    plt.figure(figsize=(8, 4.5))
    ts = list(mixed)
    plt.bar([NAME[t] for t in ts], [mixed[t]["short"]["latency"] for t in ts])
    plt.ylabel("seconds"); plt.title('E3: short question ("What is 2 + 2?") finish time, 7 long jobs running')
    plt.xticks(rotation=15); plt.tight_layout(); plt.savefig("results/e3_short_request.png", dpi=150); plt.close()

rows = ["| server | users | tok/s | TTFT p50 (s) | latency p50 (s) | last user (s) |", "|---|---|---|---|---|---|"]
for t, rs in burst.items():
    rows += [f"| {NAME[t]} | {r['users']} | {r['throughput_tok_s']:.1f} | {r['ttft_p50']:.2f} | "
             f"{r['latency_p50']:.2f} | {r['latency_max']:.2f} |" for r in rs]
rows += ["", "| server | short TTFT (s) | short done (s) | longest long job (s) |", "|---|---|---|---|"]
rows += [f"| {NAME[t]} | {m['short']['ttft']:.2f} | {m['short']['latency']:.2f} | "
         f"{max(r['latency'] for r in m['longs']):.2f} |" for t, m in mixed.items()]
open("results/SUMMARY.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
