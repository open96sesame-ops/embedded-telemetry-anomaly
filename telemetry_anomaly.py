"""組込み機器テレメトリ 異常検知デモ：ログ → 多チャンネル解析 → 異常抽出 → レポート。

電源/基板/IoTノードが残す時系列ログ（温度・電源電圧・消費電流）を読み込み、
規格外（ハードリミット）・統計外れ値（ロバストzスコア）・センサ固着（ドロップアウト）を
自動検出し、異常をマークした時系列グラフと一覧レポートを生成する。

データ生成 simulate_telemetry() は、デモを誰でも動かせるよう実機ログを模擬し、
既知の異常（電圧サグ・熱暴走・電流スパイク・温度センサ固着）を注入してある。
実案件では、ここを実機ログ(CSV)の読み込みに差し替えるだけで検知・レポート部はそのまま。

    python telemetry_anomaly.py
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "out"

# ── 計測条件・規格 ───────────────────────────────────────────────────────────
DAYS = 7
DT_MIN = 5                                   # サンプル周期 [min]
N = DAYS * 24 * 60 // DT_MIN                  # サンプル数
RNG = np.random.default_rng(11)

VRAIL_NOM = 3.30
SPEC = dict(
    vrail_lo=3.30 * 0.95, vrail_hi=3.30 * 1.05,   # 電源電圧 ±5%
    temp_max=70.0,                                # 温度上限 [°C]
    curr_max=1500.0,                              # 電流上限 [mA]
)
DETREND_W = 24       # ロバスト基準のローリング窓（24×5min = 2h）
Z_THRESH = 6.0       # 統計外れ値しきい値（ロバストz）
STUCK_W = 12         # 固着判定の窓（1h）


def simulate_telemetry():
    """実機ログを模擬（既知の異常を注入）。実案件ではCSV読込に置換。"""
    t0 = datetime(2026, 5, 25, 0, 0, 0)
    ts = np.array([t0 + timedelta(minutes=DT_MIN * i) for i in range(N)])
    hours = np.arange(N) * DT_MIN / 60.0
    diurnal = np.sin(2 * np.pi * hours / 24.0)

    # 消費電流: 日中に負荷が高いパターン + ノイズ
    load = 0.5 + 0.5 * np.clip(diurnal, 0, 1)
    current = 200 + 600 * load + RNG.normal(0, 15, N)
    # 温度: ベース + 日内変動 + 負荷相関 + ノイズ
    temp = 40 + 4 * diurnal + 12 * load + RNG.normal(0, 0.4, N)
    # 電源電圧: 公称 + 微小ノイズ - 負荷による僅かなドループ
    vrail = VRAIL_NOM - 0.01 * load + RNG.normal(0, 0.004, N)

    # ── 異常注入 ──
    # 1) 電圧サグ（数点の急降下）
    for idx in (320, 980, 1500):
        vrail[idx:idx + 2] -= RNG.uniform(0.22, 0.30)
    # 2) 熱暴走（4日目に数時間かけて上昇）
    s = 4 * 24 * 60 // DT_MIN
    ramp = np.zeros(N); seg = slice(s, s + 36)
    ramp[seg] = np.linspace(0, 40, 36)        # +40°C 山
    temp += ramp
    # 3) 電流スパイク（瞬間的な過電流）
    for idx in (610, 1320):
        current[idx] += RNG.uniform(1400, 1900)
    # 4) 温度センサ固着（6日目に1.5h 値が張り付く）
    f = 6 * 24 * 60 // DT_MIN
    temp[f:f + 18] = temp[f]
    return ts, dict(temp=temp, vrail=vrail, current=current)


def _rolling_median(x, w):
    out = np.empty_like(x)
    h = w // 2
    for i in range(len(x)):
        out[i] = np.median(x[max(0, i - h):min(len(x), i + h + 1)])
    return out


def detect(ch_name, x):
    """1チャンネルの異常を検出。返り値: list[(idx, type, value, severity)]。"""
    anomalies = []
    # ハードリミット（規格外＝重大）
    if ch_name == "vrail":
        bad = (x < SPEC["vrail_lo"]) | (x > SPEC["vrail_hi"])
        for i in np.flatnonzero(bad):
            anomalies.append((int(i), "規格外(電圧)", x[i], "重大"))
    if ch_name == "temp":
        for i in np.flatnonzero(x > SPEC["temp_max"]):
            anomalies.append((int(i), "規格外(温度)", x[i], "重大"))
    if ch_name == "current":
        for i in np.flatnonzero(x > SPEC["curr_max"]):
            anomalies.append((int(i), "規格外(過電流)", x[i], "重大"))
    # 統計外れ値（トレンド除去後のロバストzスコア＝サグ/スパイク/ドリフト）
    resid = x - _rolling_median(x, DETREND_W)
    mad = np.median(np.abs(resid - np.median(resid))) or 1e-9
    z = resid / (1.4826 * mad)
    for i in np.flatnonzero(np.abs(z) > Z_THRESH):
        anomalies.append((int(i), f"統計外れ値(z={z[i]:+.1f})", x[i], "警告"))
    # センサ固着（窓内の変動がゼロ＝ドロップアウト）
    for i in range(STUCK_W, len(x)):
        if np.std(x[i - STUCK_W:i]) < 1e-6:
            anomalies.append((int(i), "センサ固着", x[i], "警告"))
    # 同一indexの重複は重大優先で1件に
    best = {}
    for idx, typ, val, sev in anomalies:
        if idx not in best or (sev == "重大" and best[idx][3] != "重大"):
            best[idx] = (idx, typ, val, sev)
    return sorted(best.values())


def recommend(found) -> list[tuple[str, list[str]]]:
    """検出した異常の種別から、想定原因と改善策（電気設計の観点）を提示する。"""
    cats = set()
    for ch in found:
        for _idx, typ, _val, _sev in found[ch]:
            if ch == "vrail":
                cats.add("voltage")
            elif ch == "temp" and "固着" not in typ:
                cats.add("temp")
            elif ch == "current":
                cats.add("current")
            if "固着" in typ:
                cats.add("stuck")
    catalog = {
        "voltage": ("電源電圧の逸脱・サグ", [
            "原因候補: 電源の電流供給能力/過渡応答不足、デカップリング不足、PDNインピーダンス過大、配線・コネクタのIRドロップ、レギュレータの電流リミット/ブラウンアウト",
            "対策: バルク/デカップリングコンデンサ増強、レギュレータの電流容量・過渡応答(位相余裕)見直し、配線インピーダンス低減、負荷急変時のスルーレート確認",
        ]),
        "temp": ("温度上昇・熱異常", [
            "原因候補: 放熱不足、過負荷、周囲温度上昇、熱暴走、効率低下による発熱増",
            "対策: ヒートシンク/エアフロー強化、サーマルスロットリング導入、損失源の効率改善、温度上限での保護動作、熱設計(θja)とディレーティング見直し",
        ]),
        "current": ("過電流・電流スパイク", [
            "原因候補: 突入電流、負荷短絡/フォルト、起動シーケンス不良、容量性負荷の充電",
            "対策: ソフトスタート/突入電流制限、過電流保護(eFuse/ヒューズ)、短絡保護、負荷投入シーケンスの見直し",
        ]),
        "stuck": ("センサ固着・ドロップアウト", [
            "原因候補: センサ故障、I2C/SPIバスのハング、ファームウェア不具合、配線断",
            "対策: ウォッチドッグ、センサの定期再初期化、I2Cバスリカバリ(クロックパルス)、値のサニティ/レンジ監視、必要なら冗長化",
        ]),
    }
    order = ["voltage", "temp", "current", "stuck"]
    return [catalog[c] for c in order if c in cats]


def main():
    import sys
    try:                       # Windowsコンソール(cp932)でも絵文字を表示できるように
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    OUT.mkdir(exist_ok=True)
    plt.rcParams["font.family"] = ["MS Gothic", "Yu Gothic", "sans-serif"]
    ts, data = simulate_telemetry()
    hours = np.arange(N) * DT_MIN / 60.0

    found = {ch: detect(ch, x) for ch, x in data.items()}
    n_crit = sum(1 for ch in found for a in found[ch] if a[3] == "重大")
    n_warn = sum(1 for ch in found for a in found[ch] if a[3] == "警告")

    # ── グラフ（チャンネル別・異常をマーク）──
    labels = {"temp": ("温度 [°C]", "#d62728"), "vrail": ("電源電圧 [V]", "#1f77b4"),
              "current": ("消費電流 [mA]", "#2ca02c")}
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for ax, ch in zip(axes, ["temp", "vrail", "current"]):
        lab, col = labels[ch]
        ax.plot(hours, data[ch], color=col, lw=0.8)
        for idx, typ, val, sev in found[ch]:
            ax.scatter(hours[idx], val, s=40,
                       color="red" if sev == "重大" else "orange",
                       zorder=5, edgecolors="k", linewidths=0.4)
        ax.set_ylabel(lab); ax.grid(alpha=0.3)
    axes[-1].set_xlabel("経過時間 [h]")
    axes[0].set_title(f"テレメトリ異常検知（重大{n_crit}件 / 警告{n_warn}件）"
                      "　赤=重大 橙=警告")
    fig.tight_layout(); fig.savefig(OUT / "telemetry_overview.png", dpi=130); plt.close()

    # ── 異常一覧CSV・テレメトリCSV ──
    with open(OUT / "anomalies.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["timestamp", "channel", "type", "value", "severity"])
        rows = []
        for ch in found:
            for idx, typ, val, sev in found[ch]:
                rows.append((ts[idx], ch, typ, round(float(val), 3), sev))
        for r in sorted(rows):
            w.writerow([r[0].strftime("%Y-%m-%d %H:%M"), r[1], r[2], r[3], r[4]])
    with open(OUT / "telemetry.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["timestamp", "temp_C", "vrail_V", "current_mA"])
        for i in range(N):
            w.writerow([ts[i].strftime("%Y-%m-%d %H:%M"), round(data["temp"][i], 2),
                        round(data["vrail"][i], 4), round(data["current"][i], 1)])

    # ── レポート ──
    verdict = "❌ 異常あり（要対応）" if n_crit else ("⚠️ 警告のみ" if n_warn else "✅ 正常")
    lines = [
        "# 組込みテレメトリ 異常検知レポート（自動生成）", "",
        f"**判定: {verdict}**　重大 {n_crit} 件 / 警告 {n_warn} 件", "",
        f"- 期間: {ts[0]:%Y-%m-%d %H:%M} 〜 {ts[-1]:%Y-%m-%d %H:%M}"
        f"（{DAYS}日 / {N}サンプル / {DT_MIN}分周期）",
        f"- 規格: 電源 {SPEC['vrail_lo']:.3f}–{SPEC['vrail_hi']:.3f}V / "
        f"温度 ≤{SPEC['temp_max']:g}°C / 電流 ≤{SPEC['curr_max']:g}mA", "",
        "## 検出した異常（重大）", "",
        "| 時刻 | チャンネル | 種別 | 値 |", "|---|---|---|---|",
    ]
    crit = sorted((ts[a[0]], ch, a[1], round(float(a[2]), 3))
                  for ch in found for a in found[ch] if a[3] == "重大")
    for tm, ch, typ, val in crit[:20]:
        lines.append(f"| {tm:%m-%d %H:%M} | {ch} | {typ} | {val} |")
    recs = recommend(found)
    if recs:
        lines += ["", "## 改善提案（想定原因と対策）", ""]
        for title, bullets in recs:
            lines.append(f"### {title}")
            lines += [f"- {b}" for b in bullets]
            lines.append("")
    lines += ["## グラフ", "", "![異常検知](telemetry_overview.png)", "",
              "全異常一覧: [out/anomalies.csv](anomalies.csv)", "",
              "---", "*simulate_telemetry() を実機ログCSVの読み込みに差し替えると実運用になります。*"]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"判定: {verdict}  重大{n_crit}件 / 警告{n_warn}件")
    print(f"出力先: {OUT}")


if __name__ == "__main__":
    main()
