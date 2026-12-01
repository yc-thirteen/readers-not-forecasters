"""Rebuild every table and figure of the paper outline (writeup/PAPER_OUTLINE.md) from the committed results.

    python writeup/build_tables_figures.py

Tables (Markdown) go to writeup/tables/, figures (PNG, 200 dpi) to writeup/figures/. Inputs are the committed
results files plus the committed prediction files; two items are computed here from those predictions because no
results file held them for Claude: Figure 2 (signal vs return windows) and Table 2 (the price-report split).
Colours: Jev blue #2a78d6, Claude orange #eb6834, word count aqua #1baf7a (validated for colour-blind separation;
the aqua is always direct-labelled), reference lines grey.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import config  # noqa: E402
from common.evaluate import per_headline  # noqa: E402

TAB, FIG = ROOT / "writeup" / "tables", ROOT / "writeup" / "figures"
LABEL = {1: "Figure 1", 2: "Figure 2", 3: "Figure 3", 4: "Figure 4", 5: "Figure 5"}   # --short: the 10-page paper's numbering
if "--short" in __import__("sys").argv:
    FIG = ROOT / "writeup" / "figures_short"
    LABEL = {1: "Figure A1", 2: "Figure 1", 3: "Figure A2", 4: "Figure A3", 5: "Figure 2"}
R_BTC, R_TENK = ROOT / "results" / "ext_btc", ROOT / "results" / "tenk" / "analysis"
JEV, CLAUDE, KW, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#b4b2ab", "#0b0b0b", "#52514e"
BERT = "#7b52c7"                                     # ModernBERT (Part 2 fine-tuning), direct-labelled
N_BOOT, SEED = 1000, 0


def fmt(v, d=3, sign=False):
    return "" if pd.isna(v) else (f"{v:+.{d}f}" if sign else f"{v:.{d}f}")


def ci(v, lo, hi, d=3, sign=False):
    return f"{fmt(v, d, sign)} [{fmt(lo, d, sign)}, {fmt(hi, d, sign)}]"


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def write(name, title, df, note):
    (TAB / f"{name}.md").write_text(f"**{title}**\n\n" + md(df) + f"\n{note}\n")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color="#ecebe8", lw=0.6)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ Part 1
def btc_frame():
    from ext_btc.build import PATH
    d = pd.read_parquet(PATH)
    P = {m: pd.read_parquet(ROOT / "predictions_ext" / f"{m}.parquet").set_index("id").loc[d["id"]].reset_index()
         for m in ("jev", "claude_sonnet5")}
    return d, P


def table1():
    t = pd.read_csv(R_BTC / "table1_forecasting.csv")
    names = [("jev", "Jev"), ("claude_sonnet5", "Claude"), ("jev_tscaled", "Jev, corrected"),
             ("claude_sonnet5_tscaled", "Claude, corrected"), ("kev4b", "Kev-4B, fine-tuned on February-March"),
             ("base_rate", "Base rate (training shares)"),
             ("vendor_score", "Vendor sentiment score (logistic)"), ("momentum", "Momentum (logistic)")]
    rows = []
    for m, lab in names:
        r = {"Model": lab}
        for hz, h in (("15m", "15 minutes"), ("1h", "1 hour"), ("4h", "4 hours")):
            g = t[(t.horizon == hz) & (t.model == m)].iloc[0]
            r[f"{h}: log loss"] = ci(g.log_loss, g.ll_low, g.ll_high, 4)
            r[f"{h}: minus one third each"] = ci(g.minus_uniform, g.mu_low, g.mu_high, 4, True)
        rows.append(r)
    u = t[t.model == "uniform"].set_index("horizon")["log_loss"]
    rows.append({"Model": "One third each (uniform)", **{f"{h}: log loss": fmt(u[hz], 4) for hz, h in
                 (("15m", "15 minutes"), ("1h", "1 hour"), ("4h", "4 hours"))}})
    write("table1_forecasting", "Table 1. Log loss of next-move forecasts, May-October 2026 (20,705 headlines, 184 days)",
          pd.DataFrame(rows).fillna(""), "Lower is better. Brackets: 95% day-bootstrap intervals. 'Minus one third each' is "
          "the paired difference from the uniform forecast, log(3) = 1.0986. Corrected = temperature scaling with one "
          "temperature per model fitted on February-March one-hour labels (Jev T = 113.3, Claude T = 91.3) and applied "
          "unchanged at all three horizons. Kev-4B is Qwen3.5-4B fine-tuned on the February-March headlines and their "
          "one-hour labels, calibrated on validation (retrained 30 November with the 10 November recipe, bf16 backbone). The base rate, vendor score and momentum baselines are fitted on "
          "February-March one-hour labels and scored at each horizon.")


def table1_compact():
    """Short-paper Table 1: log loss with intervals only, the uniform difference left to the full table."""
    t = pd.read_csv(R_BTC / "table1_forecasting.csv")
    names = [("jev", "Jev"), ("claude_sonnet5", "Claude"), ("jev_tscaled", "Jev, corrected"),
             ("claude_sonnet5_tscaled", "Claude, corrected"), ("kev4b", "Kev-4B, fine-tuned"),
             ("base_rate", "Base rate (training shares)"), ("vendor_score", "Vendor sentiment (logistic)"),
             ("momentum", "Momentum (logistic)")]
    hz = (("15m", "15 minutes"), ("1h", "1 hour"), ("4h", "4 hours"))
    rows = []
    for m, lab in names:
        r = {"Model": lab}
        for h, name in hz:
            g = t[(t.horizon == h) & (t.model == m)].iloc[0]
            r[name] = ci(g.log_loss, g.ll_low, g.ll_high, 4)
        rows.append(r)
    u = t[t.model == "uniform"].set_index("horizon")["log_loss"]
    rows.append({"Model": "One third each (uniform)", **{name: fmt(u[h], 4) for h, name in hz}})
    write("table1_compact", "Table 1. Log loss of next-move forecasts, May-October 2026 (20,705 headlines, 184 days)",
          pd.DataFrame(rows), "Lower is better. Brackets: 95% day-bootstrap intervals. Corrected = temperature scaling "
          "with one temperature per model, fitted on February-March one-hour labels (Jev T = 113.3, Claude T = 91.3) and "
          "applied unchanged at all horizons. Kev-4B = Qwen3.5-4B fine-tuned on the February-March headlines and their "
          "one-hour labels, calibrated on April 1-15. Benchmarks are fitted on February-March one-hour labels. Jev gives a "
          "probability of exactly zero to the actual outcome on 39 headlines; probabilities are capped at 0.000001 before "
          "taking logs.")


def figure1(d, P):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0.3, 1], [0.3, 1], color=GREY, lw=1, ls="--")
    ax.text(0.62, 0.66, "well calibrated", color=MUTED, fontsize=7.5, ha="center", rotation=42)
    for m, col, lab in (("jev", JEV, "Jev"), ("claude_sonnet5", CLAUDE, "Claude")):
        h = per_headline(P[m].assign(**{config.TARGET: d[config.TARGET].to_numpy()}))
        b = pd.qcut(h["conf"].rank(method="first"), 10, labels=False)
        g = h.groupby(b).agg(conf=("conf", "mean"), acc=("correct", "mean"))
        ax.plot(g["conf"], g["acc"], color=col, lw=2, marker="o", ms=4)
        ax.text(g["conf"].iloc[-1] + 0.01, g["acc"].iloc[-1], lab, color=INK, fontsize=8, va="center")
    ax.axhline(1 / 3, color=GREY, lw=0.8)
    ax.text(0.335, 1 / 3 - 0.022, "chance (one third)", color=MUTED, fontsize=7.5, ha="left")
    ax.set(xlim=(0.3, 1.0), ylim=(0.25, 1.0), xlabel="Stated probability of the chosen answer",
           ylabel="Share of answers that were right")
    ax.set_title(f"{LABEL[1]}. Next-hour answers, May-October 2026\n(10 equal-count bins)", fontsize=9, loc="left", color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "figure1_reliability_part1.png", dpi=200)
    plt.close(fig)


def windows(d):
    from ext_btc.build import btc_minutes
    px = btc_minutes()
    f = lambda t: px.reindex(pd.DatetimeIndex(t)).to_numpy()
    e = d["entry_time"]
    p0 = f(e)
    return {"24h before": np.log(p0 / f(e - pd.Timedelta(hours=24))), "1h before": np.log(p0 / f(e - pd.Timedelta(hours=1))),
            "15m before": np.log(p0 / f(e - pd.Timedelta(minutes=15))),
            "publication to entry": np.log(p0 / f(pd.to_datetime(d["published_at"], utc=True).dt.ceil("1min"))),
            "15m after": d["ret_15m"].to_numpy(), "1h after": d["ret_1h"].to_numpy(), "4h after": d["ret_4h"].to_numpy(),
            "24h after": np.log(f(e + pd.Timedelta(hours=24)) / p0)}


def boot_days(d, rng):
    day = d["entry_time"].dt.floor("D").to_numpy()
    days = np.unique(day)
    by = {x: np.where(day == x)[0] for x in days}
    return [np.concatenate([by[x] for x in rng.choice(days, len(days))]) for _ in range(N_BOOT)]


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1]


def figure2_table2(d, P):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(SEED)
    draws = boot_days(d, rng)
    W = windows(d)
    sig = {m: (P[m]["p_up"] - P[m]["p_down"]).to_numpy() for m in P}
    rows = []
    for m, s in sig.items():
        for w, y in W.items():
            b = [corr(s[i], y[i]) for i in draws]
            rows.append({"model": m, "window": w, "corr": corr(s, y), "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)})
    F = pd.DataFrame(rows)
    F.to_csv(R_BTC / "figure2_windows.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    order = list(W)
    x = np.arange(len(order))
    for k, (m, col, lab) in enumerate((("jev", JEV, "Jev"), ("claude_sonnet5", CLAUDE, "Claude"))):
        g = F[F.model == m].set_index("window").loc[order]
        xx = x + (k - 0.5) * 0.28
        ax.bar(xx, g["corr"], width=0.26, color=col, label=lab, zorder=2)
        ax.vlines(xx, g["lo"], g["hi"], color=INK, lw=0.8, zorder=3)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(3.5, color=GREY, lw=0.8, ls=":")
    top = ax.get_ylim()[1]
    ax.text(3.35, top * 0.97, "before our entry  \u2190", ha="right", va="top", fontsize=7.5, color=MUTED)
    ax.text(3.65, top * 0.97, "\u2192  after our entry", ha="left", va="top", fontsize=7.5, color=MUTED)
    ax.set_xticks(x, order, rotation=30, ha="right")
    ax.set_ylabel("Correlation of up-minus-down signal\nwith Bitcoin's return")
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    ax.set_title(f"{LABEL[2]}. The answers track the past, not the future\nMay-October 2026; lines are 95% day-bootstrap intervals",
                 fontsize=9, loc="left", color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "figure2_windows.png", dpi=200)
    plt.close(fig)

    # Table 2: past-24h correlation, split by Jev's 'reports a past price move' answer
    A = pd.read_parquet(R_BTC / "jev_answers_ext.parquet").set_index("id").loc[d["id"]]
    rp = A["reports_past_move"].to_numpy()
    rows = []
    for gname, mask in (("Report a past price move (Jev yes > 0.7)", rp > 0.7), ("Do not (Jev yes < 0.3)", rp < 0.3),
                        ("All headlines", np.ones(len(d), bool))):
        sub = d[mask]
        dr = boot_days(sub, rng)
        r = {"Headlines": gname, "Count": f"{int(mask.sum()):,}"}
        for m, lab in (("jev", "Jev"), ("claude_sonnet5", "Claude")):
            s, y = sig[m][mask], W["24h before"][mask]
            b = [corr(s[i], y[i]) for i in dr]
            r[lab] = ci(corr(s, y), np.percentile(b, 2.5), np.percentile(b, 97.5), 2, True)
        rows.append(r)
    nt = d["news_type"].to_numpy()
    for gname, mask in (("Vendor label: reactive (robustness)", nt == "reactive"), ("Vendor label: proactive (robustness)", nt == "proactive")):
        sub = d[mask]
        dr = boot_days(sub, rng)
        r = {"Headlines": gname, "Count": f"{int(mask.sum()):,}"}
        for m, lab in (("jev", "Jev"), ("claude_sonnet5", "Claude")):
            sg, y = sig[m][mask], W["24h before"][mask]
            b = [corr(sg[i], y[i]) for i in dr]
            r[lab] = ci(corr(sg, y), np.percentile(b, 2.5), np.percentile(b, 97.5), 2, True)
        rows.append(r)
    write("table2_price_reports", "Table 2. Correlation of each model's signal with Bitcoin's past 24 hours, by headline type (May-October 2026)",
          pd.DataFrame(rows), "Brackets: 95% day-bootstrap intervals. The first two rows split headlines by Jev's own yes/no "
          "answer to 'does the headline report a price move that has already happened?', so for Jev the split is partly "
          "circular; the last two rows use the vendor's point-in-time reactive/proactive label instead, which no model "
          "in this study produced.")


def table3():
    b = pd.read_csv(R_BTC / "beliefs_daily_273.csv")
    r = pd.read_csv(R_BTC / "beliefs_daily_reg_273.csv")
    c = pd.read_csv(R_BTC / "beliefs_daily_273_claude.csv")
    rows = []
    for lab, m in (("Jev", "jev"), ("Claude", "claude_sonnet5"), ("Vendor sentiment score", "vendor_tone")):
        src = c if m == "claude_sonnet5" else b
        g = src[(src.model == m) & (src["sample"] == "Feb-Oct, 273 days")].set_index("window")
        rr = c if m == "claude_sonnet5" else r
        rcol = "window" if m == "claude_sonnet5" else "regression"
        rg = rr[(rr.model == m) & (rr["sample"] == "Feb-Oct, 273 days")].set_index(rcol)
        rows.append({"Daily index": lab,
                     "Previous day": ci(g.at["previous day", "corr"], g.at["previous day", "ci_low"], g.at["previous day", "ci_high"], 2, True),
                     "t, index on previous day": fmt(rg.at["B_d on previous-day return", "t_newey_west"], 1),
                     "Next day": ci(g.at["next day", "corr"], g.at["next day", "ci_low"], g.at["next day", "ci_high"], 2, True),
                     "t, next day on index": fmt(rg.at["next-day return on B_d", "t_newey_west"], 2),
                     "t, next 7 days on index": fmt(rg.at["next-7-day return on B_d", "t_newey_west"], 2)})
    write("table3_belief_index", "Table 3. Daily belief index and Bitcoin's return, 1 February - 31 October 2026 (273 days)",
          pd.DataFrame(rows), "Index = (up answers - down answers) / (up + down) per day. For the vendor row each "
          "headline's answer is the sign of its sentiment score (positive = up, negative = down, zero = flat), so it is the "
          "same balance statistic, not a mean score. Correlations with 10-day block-bootstrap 95% intervals; "
          "t = Newey-West t-statistic (5 lags; 10 for 7 days).")


# ------------------------------------------------------------------ Part 2
def table4():
    a = pd.read_csv(R_TENK / "A_h1_scores.csv").set_index("model")
    p = pd.read_csv(R_TENK / "A_h1_paired.csv")
    rc = pd.read_csv(R_TENK / "extra_recalibration.csv")
    tv = pd.read_csv(R_TENK / "A_truth_versions.csv")
    rows = []
    for m, lab in (("jev", "Jev"), ("claude", "Claude"), ("keyword", "Word count (fitted)")):
        r = a.loc[m]
        rec = rc[rc.model == f"{m}, recalibrated out-of-fold"].iloc[0]
        rows.append({"Model": lab, "Log loss": ci(r.log_loss, r.ll_low, r.ll_high), "AUROC": fmt(r.auroc),
                     "Brier": fmt(r.brier), "Calibration slope": fmt(r.calib_slope, 2),
                     "Log loss after correction (exploratory)": fmt(rec.log_loss)})
    main = p[(p.comparison == "jev minus claude") & (p["sample"] == "all scored")].iloc[0]
    recd = rc[rc.model == "jev minus claude, both recalibrated"].iloc[0]
    tvd = tv[tv.model == "Jev minus Claude"]
    note = (f"754 firms, 101 holders. Jev minus Claude, log loss: {ci(main.diff_log_loss, main.ci_low, main.ci_high, 3, True)} "
            f"(primary); after the out-of-fold correction {ci(recd.log_loss, recd.ci_low, recd.ci_high, 3, True)}. "
            f"By truth version: primary {fmt(tvd.log_loss.iloc[0], 4, True)}; corrected rulings {fmt(tvd.log_loss.iloc[1], 4, True)}; "
            f"six edge cases excluded {fmt(tvd.log_loss.iloc[2], 4, True)}. Brackets: 95% bootstrap over firms.")
    write("table4_holdings", "Table 4. Does the company itself hold crypto? (2026 10-Ks, masked)", pd.DataFrame(rows), note)


def table5():
    b = pd.read_csv(R_TENK / "B_exposure.csv")
    k = pd.read_csv(R_TENK / "extra_nonholders_keyword.csv").set_index("measure")
    rows = []
    for m, lab in (("jev", "Jev"), ("claude", "Claude")):
        for q, ql in (("E1_score", "How central is Bitcoin (E1)"), ("E2", "Would a fall harm (E2)")):
            r = b[(b.target == "beta_dimson") & (b.model == m) & (b.measure == q)].iloc[0]
            rows.append({"Measure": f"{lab}: {ql}", "Spearman with beta": ci(r.spearman, r.sp_low, r.sp_high, 3, True),
                         "Added value after holdings, word count, industry (t)": fmt(r.t_text, 2)})
    hr = b[b.model == "holdings_ratio"].iloc[0]
    rows.append({"Measure": "Audited holdings ratio", "Spearman with beta": fmt(hr.spearman, 3, True),
                 "Added value after holdings, word count, industry (t)": ""})
    note = (f"561 firms with a precise Dimson beta (standard error at most 0.5). Exploratory, 478 firms with no "
            f"holdings: Spearman of E1 with beta, Jev {ci(k.at['jev E1', 'spearman'], k.at['jev E1', 'ci_low'], k.at['jev E1', 'ci_high'], 2, True)}, "
            f"Claude {ci(k.at['claude E1', 'spearman'], k.at['claude E1', 'ci_low'], k.at['claude E1', 'ci_high'], 2, True)}, "
            f"word count {ci(k.at['keyword count', 'spearman'], k.at['keyword count', 'ci_low'], k.at['keyword count', 'ci_high'], 2, True)}; "
            f"Jev minus word count {ci(k.at['jev E1 minus keyword count', 'spearman'], k.at['jev E1 minus keyword count', 'ci_low'], k.at['jev E1 minus keyword count', 'ci_high'], 2, True)}, "
            f"Claude minus word count {ci(k.at['claude E1 minus keyword count', 'spearman'], k.at['claude E1 minus keyword count', 'ci_low'], k.at['claude E1 minus keyword count', 'ci_high'], 2, True)}.")
    write("table5_exposure", "Table 5. Does the reading match how the stock moves with Bitcoin?", pd.DataFrame(rows), note)


def tenk_frame():
    import tenk.analyze as T
    return T, T.frame(T.answers())


def figure3(T, dd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    s = dd[dd["h1_truth"].notna() & dd["jev_H1"].notna() & dd["claude_H1"].notna()].reset_index(drop=True)
    y = s["h1_truth"].to_numpy()
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
    for ax, title, recal in ((axes[0], "As answered", False), (axes[1], "After a one-step correction (exploratory)", True)):
        ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
        for m, col, lab in (("jev", JEV, "Jev"), ("claude", CLAUDE, "Claude")):
            p = s[f"{m}_H1"].to_numpy()
            if recal:
                X, q = lg(p)[:, None], np.zeros(len(s))
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=T.SEED).split(X, y):
                    q[te] = LogisticRegression().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                p = q
            b = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
            g = pd.DataFrame({"p": p, "y": y, "b": b}).groupby("b").mean()
            ax.plot(g["p"], g["y"], color=col, lw=2, marker="o", ms=4, label=lab)
        ax.set(xlim=(0, 1), ylim=(-0.02, 1.02), xlabel="Stated probability that the firm holds crypto")
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        style(ax)
    axes[0].set_ylabel("Share of firms that do hold crypto")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"{LABEL[3]}. Reliability of the holdings answer (754 firms, 10 equal-count bins)", fontsize=9, x=0.02, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "figure3_reliability_part2.png", dpi=200)
    plt.close(fig)


def figure4(T, dd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = dd[dd["beta_dimson"].notna() & (dd["beta_dimson_se"] <= T.BETA_SE_MAX)]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), sharey=True)
    for ax, (m, col, lab) in zip(axes, (("jev", JEV, "Jev"), ("claude", CLAUDE, "Claude"))):
        for holder, mk, face, name in ((0.0, "o", "none", "no holdings"), (1.0, "o", col, "holds crypto")):
            g = s[s["h1_truth"] == holder]
            ax.scatter(g[f"{m}_E1_score"], g["beta_dimson"], s=14, marker=mk, facecolors=face, edgecolors=col,
                       linewidths=0.8, alpha=0.8, label=name)
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set(xlim=(-0.05, 3.05))
        ax.set_title(lab, fontsize=8.5, loc="left", color=INK)
        style(ax)
    axes[0].set_ylabel("Stock's Bitcoin beta (Dimson)")
    for ax in axes:
        ax.set_xlabel("How central is Bitcoin? (0 = general risk only, 3 = core)", fontsize=7.5, color=INK)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=MUTED, label="no crypto holdings"),
         Line2D([], [], marker="o", ls="", markerfacecolor=MUTED, markeredgecolor=MUTED, label="holds crypto (audited)")]
    fig.suptitle(f"{LABEL[4]}. The models' reading against how the stock moves with Bitcoin (561 firms)", fontsize=9, x=0.02, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.legend(handles=h, frameon=False, fontsize=7.5, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(FIG / "figure4_beta_scatter.png", dpi=200)
    plt.close(fig)

FT_SIZES = ("25", "50", "100", "200", "all")


def finetune_curve():
    c = pd.read_csv(ROOT / "results" / "tenk" / "finetune" / "curve.csv", dtype={"n": str})
    return c[c["truth"] == "pre-registered"].set_index(["model", "n"])


def table7():
    c = finetune_curve()
    pr = pd.read_csv(ROOT / "results" / "tenk" / "finetune" / "paired.csv").set_index(["truth", "comparison"])
    names = {"finetuned": "ModernBERT, fine-tuned", "frozen": "ModernBERT, frozen + logistic",
             "jev_recal": "Jev, recalibrated", "claude_recal": "Claude, recalibrated", "keyword": "Word count, fitted"}
    rows = []
    for m, lab in names.items():
        r = {"Model": lab}
        for n in FT_SIZES:
            r["all (603)" if n == "all" else n] = fmt(c.at[(m, n), "log_loss"])
        r["AUROC, all"] = fmt(c.at[(m, "all"), "auroc"])
        r["Slope, all"] = fmt(c.at[(m, "all"), "calib_slope"], 2)
        rows.append(r)
    for m, lab in (("jev", "Jev, raw (no labels)"), ("claude", "Claude, raw (no labels)")):
        rows.append({"Model": lab, **{("all (603)" if n == "all" else n): "" for n in FT_SIZES},
                     "AUROC, all": fmt(c.at[(m, "none"), "auroc"]), "Slope, all": fmt(c.at[(m, "none"), "calib_slope"], 2)})
        rows[-1]["all (603)"] = fmt(c.at[(m, "none"), "log_loss"])
    g = lambda k, v="pre-registered": pr.loc[(v, k)]
    d = lambda k, v="pre-registered": ci(g(k, v)["diff_log_loss"], g(k, v)["ci_low"], g(k, v)["ci_high"], 3, True)
    note = ("Out-of-fold log loss on all 754 firms (101 holders) by the number of labelled training firms per fold; "
            "the training subsets are nested and identical for every model. AUROC and calibration slope are for the "
            "models trained on all training firms. Raw Jev and Claude use no labels, so their log loss is shown once. "
            "Fine-tuned minus recalibrated, all training firms (pre-registered): Jev "
            f"{d('finetuned (n=all) minus jev_recal (n=all)')}, Claude {d('finetuned (n=all) minus claude_recal (n=all)')}; "
            f"fine-tuned minus frozen {d('finetuned (n=all) minus frozen (n=all)')}. Against the hand-corrected truth "
            f"(117 holders): fine-tuned minus recalibrated Claude {d('finetuned (n=all) minus claude_recal (n=all)', 'hand-corrected')}. "
            "Brackets: 95% bootstrap over firms. ModernBERT reads the first 8,192 tokens of each passage (114 of 754 "
            "passages are longer).")
    write("table7_finetune", "Table 7. Models trained on the holdings labels against the general models",
          pd.DataFrame(rows), note)


def figure5():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = finetune_curve()
    x = [25, 50, 100, 200, 603]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    lines = (("finetuned", BERT, "-", "o", "ModernBERT, fine-tuned"), ("frozen", BERT, "--", "o", "ModernBERT, frozen"),
             ("keyword", KW, "-", "s", "Word count"), ("jev_recal", JEV, "-", "o", "Jev, recalibrated"),
             ("claude_recal", CLAUDE, "-", "o", "Claude, recalibrated"))
    for m, col, ls, mk, lab in lines:
        v = [c.at[(m, n), "log_loss"] for n in FT_SIZES]
        face = "white" if m == "frozen" else col
        ax.plot(x, v, color=col, ls=ls, lw=1.8, marker=mk, ms=4, markerfacecolor=face, markeredgecolor=col, label=lab)
    for m, col, lab in (("jev", JEV, "Jev, raw (no labels)"), ("claude", CLAUDE, "Claude, raw (no labels)")):
        v = c.at[(m, "none"), "log_loss"]
        ax.axhline(v, color=col, lw=0.8, ls=":")
        ax.text(30 if m == "jev" else 105, v + (0.016 if m == "jev" else -0.017), lab, color=col, fontsize=6.5, va="center", ha="left")
    ax.set_xscale("log")
    ax.set_xticks(x); ax.set_xticklabels(["25", "50", "100", "200", "all (603)"]); ax.minorticks_off()
    ax.set(xlim=(21, 700), ylim=(0, 0.85), xlabel="Labelled training firms per fold",
           ylabel="Out-of-fold log loss (754 firms)")
    style(ax)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_title(f"{LABEL[5]}. Training on the holdings labels (log loss, lower is better)",
                 fontsize=9, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "figure5_finetune.png", dpi=200)
    plt.close(fig)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    table1(); table1_compact(); table3(); table4(); table5(); table7()
    d, P = btc_frame()
    figure1(d, P); figure2_table2(d, P)
    T, dd = tenk_frame()
    figure3(T, dd); figure4(T, dd); figure5()
    print("tables:", sorted(p.name for p in TAB.iterdir())); print("figures:", sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
