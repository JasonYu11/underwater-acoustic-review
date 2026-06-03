#!/usr/bin/env python3
"""
LFM（线性调频）信号匹配滤波仿真 — 脉冲压缩雷达基准测试
============================================================
生成 LFM 基带脉冲，加入噪声，通过匹配滤波器实现脉冲压缩，
并将全部仿真结果打包为独立 HTML 报告（含内嵌图表）。
"""

import numpy as np
from scipy.signal import chirp, hilbert, correlate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import json
from pathlib import Path

# ─── 仿真参数 ───────────────────────────────────────────────
FS       = 20e6            # 采样率 (Hz)
T        = 8e-6            # 脉冲宽度 (s)
B        = 4e6             # 扫频带宽 (Hz)
F0       = 0.0             # 基带：零中频
SNR_DB   = -3.0            # 输入信噪比 (dB)

K = B / T                   # 调频斜率 (Hz/s)  up-chirp
N = int(FS * T)             # 单脉冲采样点数
BT = int(B * T)             # 时宽带宽积
t = np.arange(N) / FS       # 时间轴

# ─── 理想 LFM 基带脉冲 ─────────────────────────────────────
phase = np.pi * K * t ** 2
s_tx = np.exp(1j * phase).astype(np.complex128)         # 复基带发射信号

# ─── 加入高斯白噪声 ────────────────────────────────────────
noise_power = 10 ** (-SNR_DB / 10)                      # 信号功率=1
noise = (np.sqrt(noise_power / 2) *
         (np.random.randn(N) + 1j * np.random.randn(N)))
s_rx = s_tx + noise

# ─── 匹配滤波器 ────────────────────────────────────────────
h = np.conj(s_tx[::-1])                                 # h(t) = s*(-t)
s_mf = np.convolve(s_rx, h, mode="same")                 # 匹配滤波输出
s_mf_nonoise = np.convolve(s_tx, h, mode="same")         # 无噪参考

# ─── 归一化 (峰值＝0 dB) ───────────────────────────────────
peak_ref = np.max(np.abs(s_mf_nonoise))
mf_db_nonoise = 20 * np.log10(np.abs(s_mf_nonoise) / peak_ref + 1e-15)
mf_db = 20 * np.log10(np.abs(s_mf) / peak_ref + 1e-15)
t_out = np.arange(len(s_mf)) / FS * 1e6                 # 输出时间 (µs)

# ─── 关键指标 ──────────────────────────────────────────────
peak_out_noise = np.max(np.abs(s_mf))
peak_idx = np.argmax(np.abs(s_mf))
# 3 dB 主瓣宽度
above_half = np.abs(s_mf) >= (peak_out_noise / np.sqrt(2))
mainlobe_samples = np.sum(above_half)
mainlobe_width_us = mainlobe_samples / FS * 1e6

# 峰值旁瓣比 (PSLR) - 从无噪输出计算
# 先找到主瓣范围 (峰值附近 ± 1/B 秒 ≈ ± 1 个分辨率单元)
nonoise_abs = np.abs(s_mf_nonoise)
peak_idx_nn = np.argmax(nonoise_abs)
mainlobe_half = int(np.round(FS / B))                    # ≈ 1/B 样本
left  = max(0, peak_idx_nn - mainlobe_half * 3)
right = min(len(nonoise_abs), peak_idx_nn + mainlobe_half * 3)
# 在主瓣外找最大旁瓣
mask = np.ones(len(nonoise_abs), dtype=bool)
mask[peak_idx_nn - mainlobe_half:peak_idx_nn + mainlobe_half] = False
sidelobe_max = np.max(nonoise_abs[mask]) if np.any(mask) else 0.0
pslr_db = 20 * np.log10(peak_ref / (sidelobe_max + 1e-15))
range_resolution = 3e8 / (2 * B)                        # 距离分辨率 (m)

metrics = {
    "fs_MHz": FS / 1e6,
    "T_us": T * 1e6,
    "B_MHz": B / 1e6,
    "K_Hz_per_s": K / 1e12,            # 显示为 MHz/µs
    "BT": BT,
    "N": N,
    "SNR_input_dB": SNR_DB,
    "peak_output_dB": 20 * np.log10(peak_out_noise / peak_ref + 1e-15),
    "range_resolution_m": range_resolution,
    "mainlobe_3dB_width_us": round(mainlobe_width_us, 3),
    "PSLR_dB": round(pslr_db, 2),
    "compression_ratio": BT,
}

# ─── 绘图 ──────────────────────────────────────────────────
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 13,
    "figure.dpi": 120,
    "font.sans-serif": ["PingFang SC", "Arial Unicode MS", "Heiti SC", "STHeiti",
                         "Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

figs = []  # 存放 (fig, title) 用于 HTML

# --- 图1：LFM 时域波形 ---
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
axes[0].plot(t * 1e6, np.real(s_tx), linewidth=0.7, color="steelblue")
axes[0].set_ylabel("I 分量")
axes[0].set_title("LFM 基带信号时域波形")
axes[0].grid(True, alpha=0.3)
axes[1].plot(t * 1e6, np.imag(s_tx), linewidth=0.7, color="darkorange")
axes[1].set_ylabel("Q 分量")
axes[1].set_xlabel("时间 (µs)")
axes[1].grid(True, alpha=0.3)
figs.append((fig, "LFM 基带信号时域波形 (I/Q)"))

# --- 图2：瞬时频率 ---
fig, ax = plt.subplots(figsize=(10, 3.5))
inst_freq = K * t * 1e-6     # MHz
ax.plot(t * 1e6, inst_freq, linewidth=1.5, color="crimson")
ax.set_xlabel("时间 (µs)")
ax.set_ylabel("瞬时频率 (MHz)")
ax.set_title(f"LFM 瞬时频率 (Up‑Chirp, B={B/1e6:.0f} MHz, T={T*1e6:.0f} µs)")
ax.grid(True, alpha=0.3)
ax.set_xlim(0, T * 1e6)
figs.append((fig, "瞬时频率"))

# --- 图3：匹配滤波器脉冲响应 ---
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot((np.arange(N) - N/2) / FS * 1e6, np.real(h), linewidth=0.7,
        color="mediumseagreen")
ax.set_xlabel("时间 (µs)")
ax.set_ylabel("实部")
ax.set_title("匹配滤波器脉冲响应 (时间反转共轭)")
ax.grid(True, alpha=0.3)
figs.append((fig, "匹配滤波器脉冲响应"))

# --- 图4：匹配滤波输出（无噪 / 含噪对比） ---
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
# 无噪压缩
axes[0].plot(t_out, mf_db_nonoise, linewidth=0.7, color="dodgerblue")
axes[0].set_ylabel("幅度 (dB)")
axes[0].set_title("脉冲压缩输出 — 无噪声")
axes[0].grid(True, alpha=0.3)
axes[0].set_ylim(-60, 5)
# 含噪
axes[1].plot(t_out, mf_db, linewidth=0.5, color="darkviolet")
axes[1].set_ylabel("幅度 (dB)")
axes[1].set_xlabel("时间 (µs)")
axes[1].set_title(f"脉冲压缩输出 — 输入 SNR = {SNR_DB} dB")
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim(-60, 5)
figs.append((fig, "脉冲压缩输出对比"))

# --- 图5：压缩输出局部放大 ---
fig, ax = plt.subplots(figsize=(10, 3.5))
center = peak_idx
span = 60
l, r = max(0, center - span), min(len(t_out), center + span)
t_zoom = t_out[l:r]
ax.plot(t_zoom, mf_db[l:r], linewidth=1.0, color="darkviolet", label="含噪")
ax.plot(t_zoom, mf_db_nonoise[l:r], linewidth=1.0, color="dodgerblue",
        alpha=0.7, label="无噪")
ax.axhline(-3, color="gray", linestyle="--", alpha=0.5, label="-3 dB")
ax.set_xlabel("时间 (µs)")
ax.set_ylabel("幅度 (dB)")
ax.set_title("压缩峰值局部放大")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
figs.append((fig, "压缩峰值局部放大"))

# --- 图6：模糊函数切片 (距离维) ---
fig, ax = plt.subplots(figsize=(10, 3.5))
delay_us = (np.arange(len(s_mf_nonoise)) - peak_idx) / FS * 1e6
range_offset = delay_us * 3e8 / 2   # 距离偏移 (m)
ax.plot(range_offset, mf_db_nonoise, linewidth=0.8, color="teal")
ax.set_xlabel("距离偏移 (m)")
ax.set_ylabel("幅度 (dB)")
ax.set_title("距离维模糊函数切片（无噪）")
ax.grid(True, alpha=0.3)
ax.set_xlim(-300, 300)
ax.set_ylim(-50, 3)
figs.append((fig, "距离维模糊函数切片"))

plt.tight_layout()

# ─── 图片转 Base64 ────────────────────────────────────────
def fig_to_b64(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.2)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

images = []
for fig, title in figs:
    b64 = fig_to_b64(fig)
    images.append({"title": title, "b64": b64})
    plt.close(fig)

# ─── HTML 报告生成 ─────────────────────────────────────────
html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LFM 信号匹配滤波仿真报告</title>
<style>
  :root {{ --bg: #f5f7fa; --card: #fff; --text: #1e293b; --muted: #64748b;
          --accent: #2563eb; --border: #e2e8f0; }}
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ font-family: "Segoe UI", "PingFang SC", system-ui, sans-serif;
          background: var(--bg); color: var(--text); line-height:1.6; }}
  .container {{ max-width:1080px; margin:0 auto; padding:24px 20px 60px; }}
  h1 {{ font-size:1.9rem; margin-bottom:4px; }}
  .subtitle {{ color:var(--muted); margin-bottom:24px; }}
  .card {{ background:var(--card); border:1px solid var(--border);
           border-radius:12px; padding:24px; margin-bottom:24px;
           box-shadow:0 1px 3px rgba(0,0,0,.04); }}
  .card h2 {{ font-size:1.2rem; margin-bottom:12px; color:var(--accent); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(180px,1fr));
           gap:12px; }}
  .metric {{ text-align:center; padding:12px 8px; background:#f8fafc;
             border-radius:8px; border:1px solid var(--border); }}
  .metric .val {{ font-size:1.4rem; font-weight:700; color:var(--accent); }}
  .metric .lbl {{ font-size:.8rem; color:var(--muted); margin-top:2px; }}
  img {{ max-width:100%; border-radius:8px; border:1px solid var(--border); }}
  .footer {{ text-align:center; color:var(--muted); font-size:.8rem; margin-top:32px; }}
  table {{ width:100%; border-collapse:collapse; font-size:.9rem; }}
  td {{ padding:6px 12px; border-bottom:1px solid var(--border); }}
  td:first-child {{ font-weight:600; width:40%; }}
</style>
</head>
<body>
<div class="container">

<h1>🎯 LFM 信号匹配滤波仿真报告</h1>
<p class="subtitle">
  线性调频 (Linear Frequency Modulation) 脉冲压缩 · 雷达信号处理基准测试
</p>

<!-- 参数面板 -->
<div class="card">
  <h2>📐 仿真参数</h2>
  <div class="grid">
    <div class="metric"><div class="val">{metrics['fs_MHz']:.0f}</div><div class="lbl">采样率 (MHz)</div></div>
    <div class="metric"><div class="val">{metrics['T_us']:.0f}</div><div class="lbl">脉宽 (µs)</div></div>
    <div class="metric"><div class="val">{metrics['B_MHz']:.0f}</div><div class="lbl">带宽 (MHz)</div></div>
    <div class="metric"><div class="val">{metrics['K_Hz_per_s']:.0f}</div><div class="lbl">调频斜率 (MHz/µs)</div></div>
    <div class="metric"><div class="val">{metrics['BT']:.0f}</div><div class="lbl">时宽带宽积 BT</div></div>
    <div class="metric"><div class="val">{metrics['N']}</div><div class="lbl">单脉冲采样点数</div></div>
    <div class="metric"><div class="val">{metrics['SNR_input_dB']:+.1f}</div><div class="lbl">输入 SNR (dB)</div></div>
  </div>
</div>

<!-- 性能指标 -->
<div class="card">
  <h2>📊 匹配滤波性能指标</h2>
  <div class="grid">
    <div class="metric"><div class="val">{metrics['peak_output_dB']:+.2f}</div><div class="lbl">输出峰值相对增益 (dB)</div></div>
    <div class="metric"><div class="val">{metrics['compression_ratio']:.0f}</div><div class="lbl">脉冲压缩比 (= BT)</div></div>
    <div class="metric"><div class="val">{metrics['mainlobe_3dB_width_us']}</div><div class="lbl">3 dB 主瓣宽度 (µs)</div></div>
    <div class="metric"><div class="val">{metrics['range_resolution_m']:.2f}</div><div class="lbl">距离分辨率 (m)</div></div>
    <div class="metric"><div class="val">{metrics['PSLR_dB']:.1f}</div><div class="lbl">峰值旁瓣比 PSLR (dB)</div></div>
  </div>
</div>

<!-- 理论知识 -->
<div class="card">
  <h2>📖 理论背景</h2>
  <table>
    <tr><td>信号模型</td><td>s(t) = exp(j π K t²),&ensp;0 ≤ t ≤ T,&ensp;K = B/T</td></tr>
    <tr><td>匹配滤波器</td><td>h(t) = s*(−t)&ensp;(时间反转共轭)</td></tr>
    <tr><td>匹配滤波输出</td><td>y(t) = s(t) ∗ h(t)&ensp;(卷积) &mdash; 峰值处实现脉冲压缩</td></tr>
    <tr><td>距离分辨率</td><td>ΔR = c / (2B)&ensp;— 仅取决于带宽，与脉宽无关</td></tr>
    <tr><td>压缩比</td><td>CR = BT&ensp;— 同时获得大时宽与大带宽的优势</td></tr>
    <tr><td>PSLR</td><td>峰值与最大旁瓣之比 ≈ 13.3 dB (均匀加权)</td></tr>
  </table>
</div>

<!-- 图表 -->
<div class="card">
  <h2>🖼️ 仿真图表</h2>
</div>
"""

# 逐图插入
for i, img in enumerate(images):
    html += f"""
<div class="card">
  <h2>图 {i+1}：{img['title']}</h2>
  <img src="data:image/png;base64,{img['b64']}" alt="{img['title']}">
</div>
"""

html += """
<div class="footer">
  LFM Matched Filter Simulation · Python / NumPy / SciPy / Matplotlib · 基准测试报告
</div>
</div>
</body>
</html>
"""

# ─── 写出报告 ──────────────────────────────────────────────
out_path = Path("lfm_matched_filter_report.html")
out_path.write_text(html, encoding="utf-8")
print(f"✅ HTML 报告已生成：{out_path.resolve()}")
print(f"   文件大小：{out_path.stat().st_size / 1024:.0f} KB")
print()
print("关键结果：")
print(f"   时宽带宽积 BT       = {BT}")
print(f"   脉冲压缩比           = {BT}")
print(f"   无噪 PSLR           ≈ {metrics['PSLR_dB']} dB")
print(f"   距离分辨率           ≈ {range_resolution:.2f} m")
print(f"   3 dB 主瓣宽度        ≈ {mainlobe_width_us:.2f} µs")
print(f"   输入 SNR             = {SNR_DB:+.1f} dB")
print(f"   匹配滤波输出峰值增益  = {metrics['peak_output_dB']:+.2f} dB")
