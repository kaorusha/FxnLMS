"""
參考麥前饋 ANC 的相干上限 (Wiener 上限)

讀 NIDAQ 的雙通道錄音 (npz：x = Ref、d = Err、fs)，由 Ref 與 Err 的相干 γ²(f) 算出：只靠 Ref、用最好的固定線性
濾波器 (Wiener 濾波器，非因果：Ref 的過去與未來都知道)，Err 在一個頻帶內的總功率最多能降多少：
    上限 (dB) = -10 log10( Σ (1 - γ²) P_dd / Σ P_dd )      (頻帶內的頻格加總，兩端都含)
單一頻率最多降 -10 log10(1 - γ²) (FxNLMS.analyze_coherence 的 A_max)，這裡是依 Err 的功率加權後的整個頻帶。
實際的 FxNLMS 還受因果性、W 長度、Ŝ 誤差與步長限制，只會比這個少。

上限和分段長度有關：分段越長、頻格越窄，上限越高，到某個長度後收斂 (8/4 的錄音在 1.28-2.56 s 收斂)；其中一部分
是頻格變窄後才分得出來的弱譜線 (譜線門檻改成 3 dB 時，100% 轉速 2.56 s 的扣掉轉速音上限從 1.71 降到 1.28 dB)。
所以每個分段長度都印出來，預設 4096 點 (51.2 kHz 下 80 ms，比韌體 W 的 2048 點 = 43 ms 長) 與 131072 點 (2.56 s)。
分段越長平均次數越少，相干會偏高：預設扣掉估計偏差，γ² <- (γ² - 1/n) / (1 - 1/n)，n = 有效平均次數
(Hann、重疊 50% 時為分段數 x 0.947)；--raw 不修正。

每個頻帶印兩種上限：
  含轉速音    頻帶內全部頻格。
  扣掉轉速音  只留寬頻的部分，去掉
    (1) 轉速各階 k f0 (k >= 1) 附近：|f - k f0| <= max(25 Hz, k f0 的 1%)，半寬最多 --cap 倍 f0 (預設 0.375，
        相鄰兩階之間至少留 1/4)。不設上限 (--no-cap) 時，超過 50 階後 ±1% 會蓋滿整段 (20% 轉速從 6.5 kHz 起)。
        表上的「窗寬上限」是開始截窗寬的頻率，頻帶內沒有截到就印 -；
    (2) 其他譜線：Err 功率 (先平滑成 12.5 Hz 寬) 比前後 762 Hz 的中位數高 --line-db (預設 6 dB) 的頻格，
        兩側再各加約 31 Hz。
  另外印出去掉的頻格占頻帶的比例。寬度都以 Hz 訂，換分段長度時去掉的範圍不變。
f0 = 轉速 / 60：轉速取 npz 的 rpm 欄位，沒有時從檔名讀 (FxNLMS.fan_tones)，例如 100_dual_36159_60s -> 602.65 Hz。

數字經 2026-12-30、12-31 兩次獨立重算核對。8/4 的四段錄音 (20 / 30 / 50 / 100% 轉速)、400-4000 Hz：
  含轉速音     80 ms 0.56 / 1.03 / 1.80 / 3.16 dB，2.56 s 1.16 / 1.35 / 2.27 / 5.35 dB
  扣掉轉速音   80 ms 0.13 / 0.35 / 1.05 / 1.15 dB (去掉 48 / 36 / 25 / 11%)，2.56 s 0.18 / 0.42 / 1.42 / 1.71 dB
  --raw 的 80 ms：含轉速音 0.56 / 1.04 / 1.80 / 3.16 dB，扣掉轉速音 0.14 / 0.35 / 1.06 / 1.15 dB
--block 10 5 2 (濾波器每 10、5、2 s 可以換一次，80 ms 分段)：扣掉轉速音 0.14 / 0.35 / 1.06 / 1.17 dB，比整段固定最多
多 0.02 dB，所以「固定濾波器」這個前提幾乎不影響上限。
20 Hz-20 kHz 扣掉轉速音的值由 375 Hz 以下少數幾格主導 (12/30 的算法中位數在頻譜邊緣補零，多去掉 1-9 格，
30% 轉速就從 0.71 變 0.36 dB)，只能當參考。
這批錄音是舊的訊號鏈，機櫃之後也搬過位置，只代表 8/4 當時的參考麥位置。

用法 (在 FxNLMS 資料夾)：
    python coherence_ceiling.py measurements/2026-08-04
    python coherence_ceiling.py <錄音.npz 或資料夾> [...] [--band 400 4000] [--band 20 20000] [--nperseg 4096 131072]
                                [--cap 0.375 | --no-cap] [--line-db 6] [--raw] [--coh-range 440 535] [--block 10 5 2]
  資料夾：讀裡面的 *_dual_*.npz 與 *_tach_*.npz，依 duty 排序。
  --band：要算的頻帶 (Hz)，可給多次；預設 400-4000 Hz (參考麥版 W 更新的帶通) 與 20 Hz-20 kHz。
  --coh-range：另外印出這段頻率內相干 γ² 的最小與最大值。
  --block：另外算濾波器每 SEC 秒可以換一次時的扣掉轉速音上限：每段各自估相干與 Err 功率，殘差加總
    (相干扣掉偏差但不截斷，估計誤差才會在段間平均掉)；用第一個 --nperseg。
"""
import argparse
import glob
import os

import numpy as np
import scipy.ndimage as ndimage
import scipy.signal as signal

import FxNLMS

DEFAULT_BANDS = [(400.0, 4000.0), (20.0, 20000.0)]
DEFAULT_NPERSEG = [4096, 131072]
DEFAULT_CAP = 0.375            # 各階窗半寬的上限 (f0 的倍數)
ORDER_MIN_HALFWIDTH_HZ = 25.0  # 各階窗的最小半寬
ORDER_REL_HALFWIDTH = 0.01     # 各階窗的半寬占 k f0 的比例
LINE_MEDIAN_HZ = 762.0         # 其他譜線：中位數的窗寬
LINE_SMOOTH_HZ = 12.5          # 其他譜線：比之前先把 Err 功率平滑成這個寬度
LINE_GUARD_HZ = 31.0           # 其他譜線：兩側各多去掉的寬度 (至少各 2 格)
HANN_HALF_OVERLAP_EFFICIENCY = 0.947  # Hann、重疊 50%：有效平均次數 / 分段數 (Welch 1967)


def tone_mask(f: np.ndarray, P: np.ndarray, f0: float, cap: float = DEFAULT_CAP, line_db: float = 6.0) -> np.ndarray:
    """
    轉速各階與其他譜線所在的頻格 (True = 扣掉)。

    Args:
        f (np.ndarray): 頻率軸 (Hz)，等間隔
        P (np.ndarray): Err 的功率譜 (Welch)
        f0 (float): 轉速頻率 (Hz)
        cap (float): 各階窗半寬的上限，f0 的倍數；None 不設上限
        line_db (float): 比中位數高多少 dB 算譜線

    Returns:
        np.ndarray: 與 f 同長的布林陣列
    """
    df = f[1] - f[0]
    k = np.round(f / f0)
    half = np.maximum(ORDER_MIN_HALFWIDTH_HZ, ORDER_REL_HALFWIDTH * k * f0)
    if cap is not None:
        half = np.minimum(half, cap * f0)
    orders = (k >= 1) & (np.abs(f - k * f0) <= half)

    smooth = max(1, int(round(LINE_SMOOTH_HZ / df)))
    Ps = np.convolve(P, np.ones(smooth) / smooth, 'same')
    med = ndimage.median_filter(P, size=int(round(LINE_MEDIAN_HZ / df)) | 1)
    lines = Ps > 10 ** (line_db / 10) * med
    guard = max(5, int(round(2 * LINE_GUARD_HZ / df)) | 1)
    lines = np.convolve(lines, np.ones(guard), 'same') > 0
    return orders | lines


def cap_start_hz(f0: float, cap: float) -> float:
    """各階窗半寬開始被 cap 截掉的頻率 (Hz)；None (不設上限) 時回傳 inf。"""
    if cap is None:
        return np.inf
    if cap * f0 < ORDER_MIN_HALFWIDTH_HZ:  # 連最小半寬都超過上限：從第 1 階起就截
        return f0
    return cap * f0 / ORDER_REL_HALFWIDTH


def ceiling_db(C: np.ndarray, P: np.ndarray, m: np.ndarray) -> float:
    """頻格 m 內依 Err 功率加權的相干上限 (dB，正值 = 最多可降的量)；m 全為 False 時回傳 nan。"""
    if not np.any(m):
        return np.nan
    return float(-10 * np.log10(np.sum((1 - C[m]) * P[m]) / np.sum(P[m])))


def block_ceiling_db(x: np.ndarray, d: np.ndarray, fs: float, nperseg: int, keep: np.ndarray, block_s: float,
                     raw: bool) -> float:
    """
    濾波器每 block_s 秒可以換一次時的上限 (dB)：每一段各自估相干與 Err 功率，頻格 keep 的殘差功率全部加總。
    block_s 為 None 時整段只用一個濾波器。相干扣掉偏差後不截到 0-1，各段的估計誤差才會平均掉。
    """
    L = len(d) if block_s is None else int(round(block_s * fs))
    step = nperseg - nperseg // 2
    num = den = 0.0
    for i in range(len(d) // L):
        s = slice(i * L, (i + 1) * L)
        _, C = signal.coherence(x[s], d[s], fs=fs, window='hann', nperseg=nperseg, noverlap=nperseg // 2)
        _, P = signal.welch(d[s], fs=fs, window='hann', nperseg=nperseg, noverlap=nperseg // 2)
        if not raw:
            n_avg = ((L - nperseg) // step + 1) * HANN_HALF_OVERLAP_EFFICIENCY
            C = (C - 1 / n_avg) / (1 - 1 / n_avg)
        num += np.sum((1 - C[keep]) * P[keep])
        den += np.sum(P[keep])
    return float(-10 * np.log10(num / den))


def find_recordings(paths: list) -> list:
    """把參數裡的資料夾展開成 *_dual_*.npz 與 *_tach_*.npz，同一資料夾內依 duty 排序。"""
    def duty(fn):
        head = os.path.basename(fn).split('_')[0]
        return int(head) if head.isdigit() else 0

    files = []
    for p in paths:
        if os.path.isdir(p):
            found = glob.glob(os.path.join(p, '*_dual_*.npz')) + glob.glob(os.path.join(p, '*_tach_*.npz'))
            files += sorted(found, key=lambda fn: (duty(fn), os.path.basename(fn)))
        else:
            files.append(p)
    return files


def analyze(x: np.ndarray, d: np.ndarray, fs: float, f0: float, nperseg: int, cap: float, line_db: float,
            raw: bool) -> dict:
    """一個分段長度下的相干 (預設扣掉估計偏差)、Err 功率譜與要扣掉的頻格。"""
    f, C, _ = FxNLMS.analyze_coherence(x, d, fs=fs, nfft=nperseg)
    _, P = signal.welch(d, fs=fs, window='hann', nperseg=nperseg, noverlap=nperseg // 2)
    step = nperseg - nperseg // 2
    n_avg = ((len(d) - nperseg) // step + 1) * HANN_HALF_OVERLAP_EFFICIENCY
    if not raw:
        C = np.clip((C - 1 / n_avg) / (1 - 1 / n_avg), 0, 1)
    return {'f': f, 'C': C, 'P': P, 'n_avg': n_avg, 'cut': tone_mask(f, P, f0, cap, line_db)}


def main():
    ap = argparse.ArgumentParser(description='參考麥前饋 ANC 的相干上限 (含轉速音、扣掉轉速音)')
    ap.add_argument('paths', nargs='+', help='NIDAQ 雙通道錄音 (.npz) 或資料夾')
    ap.add_argument('--band', nargs=2, type=float, action='append', metavar=('LO', 'HI'),
                    help='頻帶 (Hz)，可給多次；預設 400 4000 與 20 20000')
    ap.add_argument('--nperseg', nargs='+', type=int, default=DEFAULT_NPERSEG,
                    help='coherence 與 Welch 的分段長度 (點)，可給多個；預設 4096 131072')
    ap.add_argument('--cap', type=float, default=DEFAULT_CAP,
                    help=f'各階窗半寬的上限，f0 的倍數 (預設 {DEFAULT_CAP})')
    ap.add_argument('--no-cap', action='store_true', help='各階窗不設半寬上限 (高階時會蓋滿整段)')
    ap.add_argument('--line-db', type=float, default=6.0, help='其他譜線：比中位數高多少 dB (預設 6)')
    ap.add_argument('--raw', action='store_true', help='相干不扣掉估計偏差')
    ap.add_argument('--coh-range', nargs=2, type=float, metavar=('LO', 'HI'),
                    help='另外印出這段頻率內相干的最小、最大值')
    ap.add_argument('--block', nargs='+', type=float, metavar='SEC',
                    help='另外算濾波器每 SEC 秒可以換一次時的扣掉轉速音上限 (用第一個分段長度)，例如 --block 10 5 2')
    args = ap.parse_args()

    bands = args.band or DEFAULT_BANDS
    cap = None if args.no_cap else args.cap
    files = find_recordings(args.paths)
    if not files:
        ap.error('找不到錄音 (*_dual_*.npz 或 *_tach_*.npz)')

    results = []
    for fn in files:
        with np.load(fn) as z:
            x, d, fs = z['x'], z['d'], float(z['fs'])
        f0, _ = FxNLMS.fan_tones(fn)
        r = {'name': os.path.basename(fn), 'f0': f0, 'cap_hz': cap_start_hz(f0, cap), 'fs': fs,
             'seg': {n: analyze(x, d, fs, f0, n, cap, args.line_db, args.raw) for n in args.nperseg}}
        if args.block:
            n = args.nperseg[0]
            s = r['seg'][n]
            r['block'] = {}
            for lo, hi in bands:
                keep = (s['f'] >= lo) & (s['f'] <= hi) & ~s['cut']
                r['block'][(lo, hi)] = [block_ceiling_db(x, d, fs, n, keep, T, args.raw) for T in [None] + args.block]
        results.append(r)

    fs0 = results[0]['fs']
    for n in args.nperseg:
        r0 = results[0]['seg'][n]
        print(f"分段 {n} 點 = {1000 * n / fs0:.0f} ms (頻格 {fs0 / n:.3g} Hz，有效平均約 {r0['n_avg']:.0f} 次)")
    print(('相干未修正偏差' if args.raw else '相干已扣掉估計偏差 (1/有效平均次數)')
          + f"；譜線門檻 {args.line_db:g} dB；各階窗半寬上限 " + ('不設' if cap is None else f'{cap:g} f0'))

    for lo, hi in bands:
        print(f"\n{lo:g}-{hi:g} Hz")
        print(f"{'錄音':<26}{'f0 (Hz)':>9}{'分段':>9}{'含轉速音':>10}{'扣掉轉速音':>12}{'去掉的頻格':>12}{'窗寬上限':>10}")
        for r in results:
            cap_txt = f"{r['cap_hz']:.0f} Hz" if r['cap_hz'] < hi else '-'
            for i, n in enumerate(args.nperseg):
                s = r['seg'][n]
                m = (s['f'] >= lo) & (s['f'] <= hi)
                head = f"{r['name']:<28}{r['f0']:>9.2f}" if i == 0 else ' ' * 37
                print(f"{head}{1000 * n / r['fs']:>8.0f} ms{ceiling_db(s['C'], s['P'], m):>8.2f} dB"
                      f"{ceiling_db(s['C'], s['P'], m & ~s['cut']):>11.2f} dB{np.mean(s['cut'][m]) * 100:>13.0f}%"
                      f"{cap_txt if i == 0 else '':>13}")

    if args.block:
        n = args.nperseg[0]
        print(f"\n濾波器可以隨時間換時的扣掉轉速音上限 (分段 {1000 * n / fs0:.0f} ms；每段各自估相干，"
              + ('未修正偏差' if args.raw else '扣掉偏差、不截斷') + ')')
        for lo, hi in bands:
            print(f"{lo:g}-{hi:g} Hz")
            print(f"{'錄音':<26}{'整段固定':>10}" + ''.join(f"{'每 %g s' % T:>10}" for T in args.block))
            for r in results:
                print(f"{r['name']:<28}" + ''.join(f"{v:>9.2f} dB" for v in r['block'][(lo, hi)]))

    if args.coh_range:
        lo, hi = args.coh_range
        print(f"\n相干在 {lo:g}-{hi:g} Hz 的最小 / 最大值")
        for r in results:
            for n in args.nperseg:
                s = r['seg'][n]
                m = (s['f'] >= lo) & (s['f'] <= hi)
                print(f"{r['name']:<28}{1000 * n / r['fs']:>6.0f} ms   {np.min(s['C'][m]):.3f} / {np.max(s['C'][m]):.3f}")


if __name__ == '__main__':
    main()
