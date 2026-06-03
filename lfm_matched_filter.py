#!/usr/bin/env python3
"""
LFM (Linear Frequency Modulation) 信号匹配滤波仿真
生成时域/频域/匹配滤波输出图，保存为 PNG 和 HTML
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
import base64
from io import BytesIO

# 尝试使用系统支持中文的字体
import platform
_sys = platform.system()
_cjk_font = None
for _f in ['Heiti TC', 'PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS']:
    try:
        _fp = FontProperties(family=_f)
        if _fp.get_name() != 'sans-serif':
            _cjk_font = _f
            break
    except Exception:
        continue
if _cjk_font:
    plt.rcParams['font.family'] = _cjk_font
    _use_english = False
else:
    plt.rcParams['font.family'] = 'sans-serif'
    # fallback: 用英文标题
    _use_english = True
plt.rcParams['axes.unicode_minus'] = False

# ========== 参数设置 ==========
fs = 10e6          # 采样率 10 MHz
T = 50e-6          # 脉冲宽度 50 us
B = 2e6            # 带宽 2 MHz
fc = 0             # 载频（基带仿真，设为0）

# 派生参数
N = int(T * fs)    # 采样点数
t = np.linspace(-T/2, T/2, N, endpoint=False)  # 时间轴
k = B / T          # 调频斜率

# ========== LFM 信号生成 ==========
# s(t) = exp(j * pi * k * t^2)
lfm_signal = np.exp(1j * np.pi * k * t**2)

# ========== 匹配滤波器 ==========
# 匹配滤波器是发射信号的时间反转共轭
matched_filter = np.conj(lfm_signal[::-1])

# 匹配滤波输出（卷积）
matched_out = np.convolve(lfm_signal, matched_filter, mode='same')
matched_out = matched_out / np.max(np.abs(matched_out))  # 归一化

# ========== 理论分辨率 ==========
# 距离分辨率 delta_R = c / (2*B)，这里只看时域
# 压缩后脉冲宽度 tau = 1/B
tau_compressed = 1 / B
print(f"采样率 fs = {fs/1e6:.1f} MHz")
print(f"脉冲宽度 T = {T*1e6:.1f} us")
print(f"带宽 B = {B/1e6:.1f} MHz")
print(f"时宽带宽积 BT = {B*T:.0f}")
print(f"理论压缩脉宽 tau = 1/B = {tau_compressed*1e6:.3f} us")
print(f"采样点数 N = {N}")

# ========== 绘图 ==========
fig, axes = plt.subplots(3, 2, figsize=(14, 10))
_title_main = 'LFM 信号匹配滤波仿真' if not _use_english else 'LFM Signal Matched Filter Simulation'
fig.suptitle(_title_main, fontsize=16, fontweight='bold')

# 颜色
c_real = '#1f77b4'
c_imag = '#ff7f0e'
c_env  = '#2ca02c'
c_out  = '#d62728'

# 中/英文辅助函数
_t = lambda zh, en: zh if not _use_english else en

# 1. LFM 实部 / 虚部
ax = axes[0, 0]
ax.plot(t*1e6, np.real(lfm_signal), color=c_real, linewidth=0.8, label='实部')
ax.plot(t*1e6, np.imag(lfm_signal), color=c_imag, linewidth=0.8, label='虚部')
ax.set_xlabel(_t('时间 (us)', 'Time (us)'))
ax.set_ylabel(_t('幅度', 'Amplitude'))
ax.set_title(_t('LFM 信号 (时域)', 'LFM Signal (Time Domain)'))
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# 2. LFM 频谱
fft_spec = np.fft.fftshift(np.fft.fft(lfm_signal, N*4))
freq = np.fft.fftshift(np.fft.fftfreq(N*4, d=1/fs))
ax = axes[0, 1]
ax.plot(freq/1e6, 20*np.log10(np.abs(fft_spec) / np.max(np.abs(fft_spec)) + 1e-12), color=c_env, linewidth=1)
ax.set_xlabel(_t('频率 (MHz)', 'Frequency (MHz)'))
ax.set_ylabel(_t('幅度 (dB)', 'Amplitude (dB)'))
ax.set_title(_t('LFM 频谱', 'LFM Spectrum'))
ax.set_xlim([-B/1e6*1.5, B/1e6*1.5])
ax.set_ylim([-60, 3])
ax.grid(True, alpha=0.3)

# 3. 匹配滤波器冲激响应
ax = axes[1, 0]
ax.plot(t*1e6, np.real(matched_filter), color=c_real, linewidth=0.8, label=_t('实部', 'Real'))
ax.plot(t*1e6, np.imag(matched_filter), color=c_imag, linewidth=0.8, label=_t('虚部', 'Imag'))
ax.set_xlabel(_t('时间 (us)', 'Time (us)'))
ax.set_ylabel(_t('幅度', 'Amplitude'))
ax.set_title(_t('匹配滤波器 h(t) = s*(-t)', 'Matched Filter h(t) = s*(-t)'))
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# 4. 匹配滤波输出（对数）
ax = axes[1, 1]
ax.plot(t*1e6, 20*np.log10(np.abs(matched_out) + 1e-12), color=c_out, linewidth=1.2)
ax.set_xlabel(_t('时间 (us)', 'Time (us)'))
ax.set_ylabel(_t('幅度 (dB)', 'Amplitude (dB)'))
ax.set_title(_t('匹配滤波输出 (归一化)', 'Matched Filter Output (Normalized)'))
ax.grid(True, alpha=0.3)
ax.set_ylim([-60, 3])

# 标注主瓣宽度
peak_idx = np.argmax(np.abs(matched_out))
half_power = np.where(20*np.log10(np.abs(matched_out) + 1e-12) >= -3)[0]
if len(half_power) > 1:
    left_3db = t[half_power[0]] * 1e6
    right_3db = t[half_power[-1]] * 1e6
    width_3db = right_3db - left_3db
    ax.axvline(left_3db, color='gray', linestyle='--', linewidth=0.8)
    ax.axvline(right_3db, color='gray', linestyle='--', linewidth=0.8)
    ax.annotate(_t(f'-3dB 宽度 ≈ {width_3db:.3f} us', f'-3dB Width ≈ {width_3db:.3f} us'),
                xy=(0, -3), xytext=(0.3, -10),
                fontsize=9, color='gray',
                arrowprops=dict(arrowstyle='->', color='gray'))
    print(f"-3dB 脉宽 = {width_3db:.3f} us (理论 {tau_compressed*1e6:.3f} us)")

# 5. 匹配滤波输出（线性）
ax = axes[2, 0]
ax.plot(t*1e6, np.abs(matched_out), color=c_out, linewidth=1.2)
ax.set_xlabel(_t('时间 (us)', 'Time (us)'))
ax.set_ylabel(_t('幅度', 'Amplitude'))
ax.set_title(_t('匹配滤波输出 (线性幅度)', 'Matched Filter Output (Linear)'))
ax.grid(True, alpha=0.3)

# 6. 时频图（短时傅里叶变换示意）
ax = axes[2, 1]
# 用简单的瞬时频率绘制
inst_freq = k * t  # 瞬时频率
ax.plot(t*1e6, inst_freq/1e6, color='purple', linewidth=1.5)
ax.set_xlabel(_t('时间 (us)', 'Time (us)'))
ax.set_ylabel(_t('频率 (MHz)', 'Frequency (MHz)'))
ax.set_title(_t('LFM 瞬时频率', 'LFM Instantaneous Frequency'))
ax.grid(True, alpha=0.3)
ax.set_ylim([-B/1e6*0.6, B/1e6*0.6])

plt.tight_layout(rect=[0, 0, 1, 0.95])

# ========== 保存 PNG ==========
png_path = 'lfm_matched_filter.png'
plt.savefig(png_path, dpi=150, bbox_inches='tight')
print(f"\nPNG 已保存: {png_path}")

# ========== 生成 HTML ==========
# 将 PNG 嵌入 HTML
with open(png_path, 'rb') as f:
    img_b64 = base64.b64encode(f.read()).decode('utf-8')

html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>LFM 信号匹配滤波仿真结果</title>
<style>
  body {{
    font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif;
    max-width: 1000px;
    margin: 40px auto;
    padding: 20px;
    background: #f5f5f5;
    color: #333;
  }}
  .container {{
    background: white;
    border-radius: 12px;
    padding: 30px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.1);
  }}
  h1 {{
    text-align: center;
    color: #1a1a2e;
    margin-bottom: 8px;
  }}
  .subtitle {{
    text-align: center;
    color: #666;
    margin-bottom: 24px;
  }}
  .params {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 12px;
    background: #f8f9fa;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 24px;
  }}
  .param-item {{
    display: flex;
    flex-direction: column;
  }}
  .param-label {{
    font-size: 12px;
    color: #888;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }}
  .param-value {{
    font-size: 18px;
    font-weight: 600;
    color: #1a1a2e;
  }}
  img {{
    width: 100%;
    border-radius: 8px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08);
  }}
  .footer {{
    text-align: center;
    margin-top: 20px;
    font-size: 13px;
    color: #aaa;
  }}
</style>
</head>
<body>
<div class="container">
  <h1>📡 LFM 信号匹配滤波仿真</h1>
  <p class="subtitle">Linear Frequency Modulation — Matched Filter Simulation</p>

  <div class="params">
    <div class="param-item">
      <span class="param-label">采样率 fs</span>
      <span class="param-value">{fs/1e6:.1f} MHz</span>
    </div>
    <div class="param-item">
      <span class="param-label">脉冲宽度 T</span>
      <span class="param-value">{T*1e6:.1f} μs</span>
    </div>
    <div class="param-item">
      <span class="param-label">带宽 B</span>
      <span class="param-value">{B/1e6:.1f} MHz</span>
    </div>
    <div class="param-item">
      <span class="param-label">时宽带宽积 BT</span>
      <span class="param-value">{B*T:.0f}</span>
    </div>
    <div class="param-item">
      <span class="param-label">理论压缩脉宽</span>
      <span class="param-value">{tau_compressed*1e6:.3f} μs</span>
    </div>
    <div class="param-item">
      <span class="param-label">采样点数</span>
      <span class="param-value">{N}</span>
    </div>
  </div>

  <img src="data:image/png;base64,{img_b64}" alt="LFM Matched Filter Results">

  <div class="footer">
    生成时间: {np.datetime64('now')} &nbsp;|&nbsp; Mcode Simulation
  </div>
</div>
</body>
</html>
"""

html_path = 'lfm_matched_filter.html'
with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html_content)

print(f"HTML 已保存: {html_path}")
print("完成！")
