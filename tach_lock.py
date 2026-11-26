"""
tach 與聲音的鎖相分析 (order tracking)

用 tach 的上升緣算出每個取樣的轉子角度 phi，把 Ref (x) 與 Err (d) 在第 k 階 (頻率 k f0，跟著轉速走) 解調成
慢變的複數振幅 A_k：0.1 秒 Hann 窗、每 0.05 秒一點，追蹤頻帶約 +/-7.5 Hz (等效雜訊頻寬 15 Hz)。

每一階印出：
  - 準位：追蹤頻帶內的 rms (dBV)；
  - 鎖相比例：|平均 A_k|^2 / 平均 |A_k|^2，1 = 整段都鎖在轉子角度上 (大小和相位都不變)；
  - 相位漂移：最後 5 秒與最前 5 秒的 arg A_k 差 (度)，鎖相比例 0.5 以上才印；
  - 上限 (dB)：每一點只用前後 T/2 秒內的其他點來預測 (不含該點)，殘差佔原本多少，換成 dB 就是記憶長度 T 的
    窄頻消除器在這個頻帶最多能降多少 (不考慮次級路徑、因果性與收斂過程)。
      tach 參考：預測值 = 相鄰點 A_k 的平均 (tach 只知道轉子角度)；
      Ref 參考：預測值 = 相鄰點估出的複數增益 x Ref 的 A_k (Ref 麥克風聽到的同一個音)。
    兩者同頻寬、同記憶長度，可以直接比較哪一種參考訊號在這一階比較好。

用法 (在 FxNLMS 資料夾)：
    python tach_lock.py <錄音.npz> [...] [--orders 1,2,3,4,5,6,12,18] [--memory 0.2,0.5,2] [--segments 0-30,36-90] [--plot]
  --segments：只算這些時間段 (秒，錄音內的時間)，例如轉速切換的錄音分成切換前、切換中、切換後。
  --plot：在錄音旁存 <錄音名>_lock.png：Err 第 1 與第 6 階的大小、相位與轉速對時間。
  --spectrum：階次頻譜 (把訊號依 tach 重新取樣到轉子角度上再做 FFT，轉速飄移不會把線抹開)。這顆風扇的諧波是
    剛好落在整數階的尖線，別的音源或對轉子角度抖動的部分落在線旁邊。每一階印出 Err/Ref 的線 (+/-0.05 Hz)、
    線旁 +/-2 Hz 的裙邊、+/-7.5 Hz 頻帶的準位與線佔頻帶的比例，並存 <錄音名>_orders.png。
"""
import argparse
import os

import numpy as np

import NIDAQ

BLOCK = 0.1   # 秒：解調的 Hann 窗長
HOP = 0.05    # 秒：每一點的間隔 (窗長的一半)


def rotation_phase(tach: np.ndarray, fs: float, ppr: int = NIDAQ.PULSES_PER_REV) -> tuple:
    """
    每個 tach 上升緣的轉子角度 (rad)。第 m 圈第 i 個脈衝 = 2 pi (m + 第 i 個脈衝在一圈中的位置)，
    位置用整段的平均脈衝間隔算 (兩個 Hall 不一定正好相隔 180 度)。

    Returns:
        tuple: (上升緣時間 s, 角度 rad)
    """
    t, _, _ = NIDAQ.tach_edges(tach, fs)
    if t is None or len(t) < 4 * ppr:
        raise ValueError('tach 沒有訊號，算不出轉子角度')
    gaps = np.diff(t)
    n_full = (len(gaps) // ppr) * ppr
    g = gaps[:n_full].reshape(-1, ppr).mean(axis=0)
    frac = np.r_[0.0, np.cumsum(g)[:-1]] / g.sum()
    i = np.arange(len(t))
    return t, 2 * np.pi * (i // ppr + frac[i % ppr])


def order_amplitudes(sig: np.ndarray, fs: float, t_e: np.ndarray, ph_e: np.ndarray, orders) -> tuple:
    """
    各階的複數振幅 A_k (峰值，V)，每 HOP 秒一點。角度在上升緣之間線性內插 (一個脈衝內轉速視為不變)。

    Returns:
        tuple: (每點的中心時間 s, {k: A_k})
    """
    n0, n1 = int(np.ceil(t_e[0] * fs)), int(np.floor(t_e[-1] * fs))
    phi = np.interp(np.arange(n0, n1) / fs, t_e, ph_e)
    s = sig[n0:n1]
    H = int(round(HOP * fs))
    w = np.hanning(2 * H)
    w /= w.sum()
    nb = len(s) // H
    t_c = (n0 + (np.arange(nb - 1) + 1) * H) / fs
    out = {}
    for k in orders:
        Z = (s[:nb * H] * np.exp(-1j * k * phi[:nb * H])).reshape(nb, H)
        out[k] = 2 * (Z[:-1] @ w[:H] + Z[1:] @ w[H:])
    return t_c, out


def order_spectrum(sig: np.ndarray, fs: float, t_e: np.ndarray, ph_e: np.ndarray, per_rev: int = 128) -> tuple:
    """
    階次頻譜：訊號在轉子角度上等間隔重新取樣 (每圈 per_rev 點，線性內插)，加 Hann 窗做 FFT。

    Returns:
        tuple: (階數軸, 複數振幅 (峰值，V；剛好落在某一階的線讀到的就是它的振幅), 圈數)
    """
    step = 2 * np.pi / per_rev
    theta = np.arange(np.ceil(ph_e[0] / step), np.floor(ph_e[-1] / step)) * step
    u = np.interp(np.interp(theta, ph_e, t_e), np.arange(len(sig)) / fs, sig)
    w = np.hanning(len(u))
    return np.fft.rfftfreq(len(u), 1 / per_rev), np.fft.rfft(u * w) * 2 / w.sum(), len(u) / per_rev


def band_dbv(o: np.ndarray, U: np.ndarray, k: int, lo_hz: float, hi_hz: float, f0: float) -> float:
    """階次頻譜在第 k 階旁 lo_hz <= |偏移| <= hi_hz 範圍內的 rms (dBV)；Hann 窗的等效雜訊頻寬是 1.5 格。"""
    off = np.abs(o - k) * f0
    sel = (off >= lo_hz) & (off <= hi_hz)
    return 10 * np.log10(np.sum(np.abs(U[sel]) ** 2) / 2 / 1.5 + 1e-30)


def print_order_spectrum(fn: str, x: np.ndarray, d: np.ndarray, fs: float, t_e, ph_e, orders):
    f0 = (len(t_e) - 1) / (t_e[-1] - t_e[0]) / NIDAQ.PULSES_PER_REV
    spec = {name: order_spectrum(s, fs, t_e, ph_e) for name, s in (('Err', d), ('Ref', x))}
    revs = spec['Err'][2]
    print(f"  階次頻譜：{revs:.0f} 圈，解析度 {f0 / revs:.4f} Hz (以平均 f0 {f0:.2f} Hz 換算)")
    print(f"    {'階':>3} | {'Err 線':>7} {'裙邊':>6} {'頻帶':>6} {'線佔%':>5} | {'Ref 線':>7} {'裙邊':>6} {'頻帶':>6} "
          f"{'線佔%':>5}   (dBV；線 +/-0.05 Hz，裙邊 0.05-2 Hz，頻帶 +/-7.5 Hz)")
    for k in orders:
        cells = []
        for name in ('Err', 'Ref'):
            o, U, _ = spec[name]
            line = band_dbv(o, U, k, 0.0, 0.05, f0)
            skirt = band_dbv(o, U, k, 0.05, 2.0, f0)
            band = band_dbv(o, U, k, 0.0, 7.5, f0)
            cells.append(f"{line:7.1f} {skirt:6.1f} {band:6.1f} {100 * 10 ** ((line - band) / 10):5.0f}")
        print(f"    {k:3d} | {cells[0]} | {cells[1]}")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(orders), 1, figsize=(11, 2.4 * len(orders)), squeeze=False)
    for ax, k in zip(axes[:, 0], orders):
        for name, color in (('Ref', '0.6'), ('Err', '#c0504d')):
            o, U, _ = spec[name]
            sel = np.abs(o - k) * f0 <= max(6.0, 0.6 * k)
            ax.plot((o[sel] - k) * f0, 20 * np.log10(np.abs(U[sel]) / np.sqrt(2) + 1e-30), lw=0.7, color=color,
                    label=name)
        ax.axvline(0, color='0.3', lw=0.6, ls='--')
        ax.set_ylabel(f'order {k} (dBV)')
        ax.grid(True, color='0.9', lw=0.5)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0, 0].legend(frameon=False)
    axes[0, 0].set_title(f"{os.path.basename(fn)}: order spectrum (resampled to the rotor angle); "
                         f"dashed = this fan's harmonic", fontsize=10)
    axes[-1, 0].set_xlabel(f'offset from the exact order (Hz at the mean f0 {f0:.1f} Hz)')
    fig.tight_layout()
    png = os.path.splitext(fn)[0] + '_orders.png'
    fig.savefig(png, dpi=110)
    plt.close(fig)
    print(f"  圖：{png}")


def neighbours(v: np.ndarray, h: int) -> np.ndarray:
    """每一點前後各 h 點的和 (不含該點)。"""
    return np.convolve(v, np.ones(2 * h + 1), 'same') - v


def ceiling_tach(A: np.ndarray, h: int) -> float:
    """tach 參考的上限 (dB)：用相鄰 2h 點 A 的平均預測每一點。"""
    pred = neighbours(A, h) / (2 * h)
    sl = slice(h, len(A) - h)
    return -10 * np.log10(np.sum(np.abs(A[sl] - pred[sl]) ** 2) / np.sum(np.abs(A[sl]) ** 2))


def ceiling_ref(Ae: np.ndarray, Ar: np.ndarray, h: int) -> float:
    """Ref 參考的上限 (dB)：用相鄰 2h 點估複數增益 G (最小平方)，預測值 G x Ref 的 A。"""
    G = neighbours(Ae * np.conj(Ar), h) / neighbours(np.abs(Ar) ** 2, h)
    sl = slice(h, len(Ae) - h)
    return -10 * np.log10(np.sum(np.abs(Ae[sl] - G[sl] * Ar[sl]) ** 2) / np.sum(np.abs(Ae[sl]) ** 2))


def level_dbv(A: np.ndarray) -> float:
    return 10 * np.log10(np.mean(np.abs(A) ** 2) / 2 + 1e-30)


def locked_fraction(A: np.ndarray) -> float:
    return float(np.abs(np.mean(A)) ** 2 / np.mean(np.abs(A) ** 2))


def phase_drift_deg(t: np.ndarray, A: np.ndarray) -> float:
    ph = np.unwrap(np.angle(A))
    head, tail = t < t[0] + 5.0, t > t[-1] - 5.0
    return float(np.degrees(np.median(ph[tail]) - np.median(ph[head])))


def analyse(fn: str, orders, memories, segments, plot: bool, spectrum: bool = False):
    z = np.load(fn)
    x, d, tach, fs = z['x'], z['d'], z['tach'], float(z['fs'])
    t_e, ph_e = rotation_phase(tach, fs)
    if spectrum:
        print(f"\n{os.path.basename(fn)}")
        print_order_spectrum(fn, x, d, fs, t_e, ph_e, orders)
        return
    t_c, Ax = order_amplitudes(x, fs, t_e, ph_e, orders)
    _, Ad = order_amplitudes(d, fs, t_e, ph_e, orders)
    # 每點的 f0：上升緣的角度對時間的斜率
    f0 = np.interp(t_c, 0.5 * (t_e[1:] + t_e[:-1]), np.diff(ph_e) / np.diff(t_e) / (2 * np.pi))
    print(f"\n{os.path.basename(fn)}: {len(t_e)} 個 tach 上升緣，f0 {np.median(f0):.2f} Hz (中位數)，"
          f"{t_c[-1] - t_c[0]:.1f} 秒")

    for a, b in segments or [(t_c[0], t_c[-1])]:
        sel = (t_c >= a) & (t_c <= b)
        if sel.sum() < 20:
            print(f"  {a:g}-{b:g} s：點數太少，略過")
            continue
        tt = t_c[sel]
        lo, hi = np.percentile(f0[sel], [1, 99])
        print(f"  {tt[0]:.1f}-{tt[-1]:.1f} s，f0 {np.median(f0[sel]):.2f} Hz (1-99 百分位 {lo:.1f}-{hi:.1f})")
        mem = '  '.join(f'T={m:g}s' for m in memories)
        print(f"    {'階':>3} {'Hz':>7} | {'Err dBV':>7} {'鎖相':>5} {'漂移°':>6} | {'Ref dBV':>7} {'鎖相':>5} | "
              f"tach 上限 dB ({mem}) | Ref 上限 dB ({mem})")
        for k in orders:
            e, r = Ad[k][sel], Ax[k][sel]
            le, lr = locked_fraction(e), locked_fraction(r)
            drift = f"{phase_drift_deg(tt, e):+6.0f}" if le >= 0.5 else '     -'
            hs = [max(1, int(round(m / HOP / 2))) for m in memories]
            # 段落比記憶長度短時算不出來 (至少要有前後各 h 點以外的內部點)
            ct = ' '.join(f"{ceiling_tach(e, h):5.1f}" if len(e) > 4 * h else '    -' for h in hs)
            cr = ' '.join(f"{ceiling_ref(e, r, h):5.1f}" if len(e) > 4 * h else '    -' for h in hs)
            print(f"    {k:3d} {k * np.median(f0[sel]):7.1f} | {level_dbv(e):7.1f} {le:5.2f} {drift} | "
                  f"{level_dbv(r):7.1f} {lr:5.2f} | {ct:>22} | {cr:>21}")

    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        ks = [k for k in (1, 6) if k in orders]
        fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
        colors = {1: '#1f4e79', 6: '#c0504d'}
        for k in ks:
            A = Ad[k]
            axes[0].plot(t_c, 20 * np.log10(np.abs(A) / np.sqrt(2) + 1e-30), lw=0.9, color=colors[k],
                         label=f'order {k}')
            axes[1].plot(t_c, np.degrees(np.unwrap(np.angle(A))), lw=0.9, color=colors[k], label=f'order {k}')
        axes[2].plot(t_c, f0, lw=0.9, color='0.3')
        axes[0].set_ylabel('Err |A_k| (dBV rms)')
        axes[1].set_ylabel('Err phase vs rotor (deg)')
        axes[2].set_ylabel('f0 from the tach (Hz)')
        axes[2].set_xlabel('time in the recording (s)')
        axes[0].set_title(f"{os.path.basename(fn)}: Err orders tracked with the tach "
                          f"(0.1 s Hann, 15 Hz noise bandwidth)", fontsize=10)
        for ax in axes:
            ax.grid(True, color='0.88', lw=0.6)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
        axes[0].legend(frameon=False, loc='lower right')
        fig.tight_layout()
        png = os.path.splitext(fn)[0] + '_lock.png'
        fig.savefig(png, dpi=110)
        plt.close(fig)
        print(f"  圖：{png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='+', help='有 tach 的 NIDAQ 錄音 (.npz)')
    ap.add_argument('--orders', default='1,2,3,4,5,6,12,18', help='要看的階數 (k f0)，預設 1,2,3,4,5,6,12,18')
    ap.add_argument('--memory', default='0.2,0.5,2', help='上限計算的記憶長度 T (秒)，預設 0.2,0.5,2')
    ap.add_argument('--segments', default='', help='只算這些時間段，例如 0-30,36-90 (秒)')
    ap.add_argument('--plot', action='store_true', help='存 Err 第 1、6 階對時間的圖')
    ap.add_argument('--spectrum', action='store_true', help='改印階次頻譜 (線、裙邊、頻帶) 並存圖')
    args = ap.parse_args()
    orders = [int(k) for k in args.orders.split(',')]
    memories = [float(m) for m in args.memory.split(',')]
    segments = [tuple(float(v) for v in s.split('-')) for s in args.segments.split(',') if s]
    for fn in args.files:
        analyse(fn, orders, memories, segments, args.plot, args.spectrum)


if __name__ == '__main__':
    main()
