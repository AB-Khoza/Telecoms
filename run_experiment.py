"""
run_experiment.py
Train/evaluate minLink and minAP for K in {..} and β in {1,2}, then plot
#active AP–UE links vs #users on the same axes.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

from trainer_minlink import train_minlink_for_K, evaluate_links
from trainer_minap   import train_minap_for_K, evaluate_links_minap

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--M", type=int, default=10)
    p.add_argument("--Nt", type=int, default=10)  # NEW: antennas per AP
    p.add_argument("--Ks", type=int, nargs="+", default=[2,4,6,8,10])
    p.add_argument("--betas", type=float, nargs="+", default=[1.0, 2.0])
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_trials", type=int, default=200)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    results_minlink = {}
    results_minap = {}

    # ----- Train & eval minLink -----
    for beta in args.betas:
        y = []
        for K in args.Ks:
            print(f"\n[minLink] Training: M={args.M}, Nt={args.Nt}, K={K}, beta={beta} ...")
            agent = train_minlink_for_K(args.M, K, beta,
                                        episodes=args.episodes,
                                        batch_size=args.batch_size,
                                        seed=args.seed,
                                        device=args.device,
                                        Nt=args.Nt)
            avg_links, meet_ratio = evaluate_links(agent, args.M, K, beta,
                                                   trials=args.eval_trials, seed=123+K, Nt=args.Nt)
            print(f"  -> [minLink] avg links: {avg_links:.2f}, meet%: {meet_ratio*100:.1f}%")
            y.append(avg_links)
        results_minlink[beta] = np.array(y, dtype=np.float32)

    # ----- Train & eval minAP -----
    for beta in args.betas:
        y = []
        for K in args.Ks:
            print(f"\n[minAP] Training: M={args.M}, Nt={args.Nt}, K={K}, beta={beta} ...")
            agent = train_minap_for_K(args.M, K, beta,
                                      episodes=args.episodes,
                                      batch_size=args.batch_size,
                                      seed=args.seed,
                                      device=args.device,
                                      Nt=args.Nt)
            avg_links, meet_ratio = evaluate_links_minap(agent, args.M, K, beta,
                                                         trials=args.eval_trials, seed=222+K, Nt=args.Nt)
            print(f"  -> [minAP] avg links: {avg_links:.2f}, meet%: {meet_ratio*100:.1f}%")
            y.append(avg_links)
        results_minap[beta] = np.array(y, dtype=np.float32)

    # -------- plot both on same axes --------
    plt.figure(figsize=(7,4.5))

    styles = {1.0: "-", 2.0: "--"}
    # minLink: red
    for beta in args.betas:
        plt.plot(args.Ks, results_minlink[beta], linestyle=styles[beta], color="tab:red",
                 marker="o", label=fr"minLink, $\beta={int(beta)}$")
    # minAP: blue
    for beta in args.betas:
        plt.plot(args.Ks, results_minap[beta], linestyle=styles[beta], color="tab:blue",
                 marker="^", label=fr"minAP, $\beta={int(beta)}$")

    plt.xlabel("Number of users")
    plt.ylabel("Number of active AP–UE links")
    plt.title(f"M={args.M}, Nt={args.Nt}")
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=2)
    plt.tight_layout()
    out = f"fig_minlink_minap_M{args.M}_Nt{args.Nt}.png"
    plt.savefig(out, dpi=160)
    print(f"\nSaved plot to {out}")

if __name__ == "__main__":
    main()
