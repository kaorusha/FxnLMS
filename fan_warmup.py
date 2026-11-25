"""
風扇暖機測試：風扇一啟動就開始記錄，看轉速和它的穩定度隨運轉時間怎麼變 (例如冷機時穩、熱了以後變慢或忽快忽慢)。

在第 0、5、10、15 分鐘各錄 60 秒存檔 (Ref、Err、tach 三個通道)，中間每次錄 20 秒只算轉速、不存波形。

用法 (在 FxNLMS 資料夾執行)：
    python fan_warmup.py              先等風扇開始轉，偵測到的時間當作第 0 分鐘
    python fan_warmup.py --no-wait    風扇已經在轉：程式啟動的時間當作第 0 分鐘
    其他選項見 --help (--duty、--snap、--snap-sec、--probe、--tag、--notes、--out)

偵測風扇啟動：tach (ai2) 算得出 100-700 Hz 的轉速，或 Ref (ai0) 在 540-640 Hz 有高出附近背景 25 dB 的線
(給沒有 tach 上拉、全速運轉時用)，連續兩次才算。程式啟動時風扇已經在轉的話會特別註明。

存檔 (預設 measurements/<今天日期>/)：
    快照錄音：<duty>_tach_<rpm>_60s_<tag><分鐘>，例如 100_tach_36120_60s_cold05；tach 沒有訊號時是
              <duty>_dual_...，轉速取 Ref 的 f0。npz 另存距離啟動的秒數 elapsed_s 與啟動時間 fan_start。
    轉速紀錄：warmup_<啟動時間 HHMMSS>.npz 與 .png。每段結束就更新 npz，中途停止也留得住。
              內容：每 0.1 秒的 tach 轉速 (bin_t, bin_f, bin_seg)、每 0.25 秒的 Ref f0 (ref_t, ref_f, ref_seg)、
              每段的種類、開始時間與統計 (seg_*)；時間都是距離風扇啟動的秒數。
"""
import argparse
import contextlib
import datetime
import io
import os
import time

import numpy as np
import nidaqmx

import NIDAQ

CHANNELS = ('ai0', 'ai1', NIDAQ.TACH_CHANNEL)   # Ref、Err、tach
FS = 51200
BIN_SEC = 0.1                                  # tach 轉速平均的區間
REF_BAND_FULL = (540.0, 640.0)                 # 全速時 Ref 找 f0 的頻帶 (沒有 tach 時用)
REF_DETECT_DB = 25.0


def acquire(seconds: float, settle: float):
    """擷取 Ref/Err/tach (不印 acquire_ni9234 的進度訊息)。回傳 (data, fs, 保留的資料開始時的 monotonic 時間)。"""
    with contextlib.redirect_stdout(io.StringIO()):
        data, fs = NIDAQ.acquire_ni9234(NIDAQ.DEVICE_NAME, CHANNELS, FS, seconds, settle)
    # task.read 在最後一個取樣進來後就返回，所以保留的資料大約從 (現在 - seconds) 開始
    return data, fs, time.monotonic() - seconds


def fan_running(data: np.ndarray, fs: float):
    """風扇在轉嗎：回傳 ('tach' 或 'ref', f0 Hz)，沒在轉時 (None, None)。"""
    s = NIDAQ.tach_summary(data[2], fs)
    if s.get('edges', 0) >= 50 and 100.0 <= s.get('f_rot', 0.0) <= 700.0:
        return 'tach', s['f_rot']
    x = data[0] - data[0].mean()
    X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / fs)
    band = np.flatnonzero((f > REF_BAND_FULL[0]) & (f < REF_BAND_FULL[1]))
    wide = (f > 300.0) & (f < 900.0)
    i = band[np.argmax(X[band])]
    if 20 * np.log10(X[i] / (np.median(X[wide]) + 1e-30)) > REF_DETECT_DB:
        return 'ref', f[i]
    return None, None


def tach_bins(tach: np.ndarray, fs: float):
    """tach 的每轉轉速平均到 BIN_SEC 的區間：回傳 (區間中心時間 s, f0 Hz)；沒有 tach 訊號時 (None, None)。"""
    t, _, _ = NIDAQ.tach_edges(tach, fs)
    p = NIDAQ.PULSES_PER_REV
    if t is None or len(t) < 10 * p:
        return None, None
    f_rev = 1.0 / (t[p:] - t[:-p])
    idx = np.floor(0.5 * (t[p:] + t[:-p]) / BIN_SEC).astype(int)
    count = np.bincount(idx)
    ok = count > 0
    return (np.flatnonzero(ok) + 0.5) * BIN_SEC, np.bincount(idx, weights=f_rev)[ok] / count[ok]


def ref_f0_track(x: np.ndarray, fs: float, lo: float, hi: float, frame: float = 0.5, hop: float = 0.25):
    """Ref 在 lo-hi Hz 之間最強的線 (0.5 秒 Hann 窗、補零 16 倍、拋物線內插)：回傳 (時間 s, f0 Hz)。"""
    n = int(frame * fs)
    w = np.hanning(n)
    pad = 16 * n
    f = np.fft.rfftfreq(pad, 1 / fs)
    sel = np.flatnonzero((f > lo) & (f < hi))
    t, out = [], []
    for s in np.arange(0.0, len(x) / fs - frame + 1e-9, hop):
        i0 = int(round(s * fs))
        X = np.abs(np.fft.rfft(x[i0:i0 + n] * w, pad))
        i = sel[np.argmax(X[sel])]
        a, b, c = np.log(X[i - 1:i + 2] + 1e-30)
        t.append(s + frame / 2)
        out.append(f[i] + 0.5 * (a - c) / (a - 2 * b + c) * (f[1] - f[0]))
    return np.array(t), np.array(out)


def spread(f: np.ndarray) -> dict:
    """轉速的中位數與相對它的變化 (%)。"""
    med = float(np.median(f))
    dev = 100.0 * (f - med) / med
    return dict(f0=med, p1=float(np.percentile(dev, 1)), p99=float(np.percentile(dev, 99)),
                lo=float(dev.min()), hi=float(dev.max()), below1=float(100.0 * np.mean(dev < -1.0)),
                off1=float(100.0 * np.mean(np.abs(dev) > 1.0)))


def mmss(sec: float) -> str:
    sec = max(0.0, sec)
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


class Log:
    """所有段落的轉速紀錄；每段結束就重寫 npz。"""

    def __init__(self, path: str, meta: dict):
        self.path, self.meta = path, meta
        self.bins, self.refs, self.segs = [], [], []

    def add(self, kind: str, t0: float, dur: float, wall: str, name: str, tb, fb, tr, fr, st: dict):
        k = len(self.segs)
        if tb is not None:
            self.bins.append((tb + t0, fb, np.full(len(tb), k)))
        if tr is not None and len(tr):
            self.refs.append((tr + t0, fr, np.full(len(tr), k)))
        self.segs.append(dict(kind=kind, t0=t0, dur=dur, wall=wall, name=name, **st))
        self.save()

    def save(self):
        def cat(parts, i, dtype=float):
            return np.concatenate([p[i] for p in parts]).astype(dtype) if parts else np.zeros(0, dtype)
        keys = ('f0', 'p1', 'p99', 'lo', 'hi', 'below1', 'off1')
        np.savez(self.path,
                 bin_t=cat(self.bins, 0), bin_f=cat(self.bins, 1), bin_seg=cat(self.bins, 2, int),
                 ref_t=cat(self.refs, 0), ref_f=cat(self.refs, 1), ref_seg=cat(self.refs, 2, int),
                 seg_kind=np.array([s['kind'] for s in self.segs]), seg_t0=np.array([s['t0'] for s in self.segs]),
                 seg_dur=np.array([s['dur'] for s in self.segs]), seg_wall=np.array([s['wall'] for s in self.segs]),
                 seg_file=np.array([s['name'] for s in self.segs]),
                 **{f'seg_{k}': np.array([s.get(k, np.nan) for s in self.segs]) for k in keys},
                 **self.meta)

    def plot(self, png: str, title: str):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 4.5))
        for s in self.segs:
            if s['kind'] == 'snap':
                ax.axvspan(s['t0'] / 60, (s['t0'] + s['dur']) / 60, color='0.92', lw=0)
        source = self.bins if self.bins else self.refs
        for t, f, _ in source:
            ax.plot(t / 60, f, color='#1f4e79', lw=1.0)
        ax.set_xlabel('minutes since the fan started')
        ax.set_ylabel('f0 (Hz)')
        ax.set_title(title + (' (tach, 0.1 s bins)' if self.bins else ' (Ref mic f0, 0.5 s frames)')
                     + '; shaded = saved 60 s recordings', fontsize=10)
        ax.grid(True, color='0.85', lw=0.6)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(png, dpi=110)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--duty', type=int, default=100, help='風扇 duty (%%)，只用在檔名，預設 100')
    ap.add_argument('--snap', default='0,5,10,15', help='存檔錄音的時間點 (分鐘，逗號分隔)，預設 0,5,10,15')
    ap.add_argument('--snap-sec', type=float, default=60.0, help='存檔錄音的長度 (秒)，預設 60')
    ap.add_argument('--probe', type=float, default=20.0, help='中間只算轉速的擷取長度 (秒)，預設 20')
    ap.add_argument('--tag', default='cold', help='存檔錄音標籤的前段，後面接分鐘數，預設 cold')
    ap.add_argument('--notes', default='', help='存進 npz 的量測條件說明')
    ap.add_argument('--no-wait', action='store_true', help='不等風扇啟動，程式啟動就是第 0 分鐘')
    ap.add_argument('--wait-timeout', type=float, default=45.0, help='等風扇啟動最多幾分鐘，預設 45')
    ap.add_argument('--out', default=None, help='存檔資料夾，預設 measurements/<今天日期>/')
    args = ap.parse_args()

    out_dir = args.out or os.path.join(NIDAQ.MEASUREMENTS_DIR, datetime.date.today().isoformat())
    os.makedirs(out_dir, exist_ok=True)
    slots = sorted(float(m) * 60.0 for m in args.snap.split(','))

    # 1. 等風扇啟動
    already = False
    if args.no_wait:
        t_ref, wall_ref, source = time.monotonic(), datetime.datetime.now(), 'no-wait'
    else:
        print(f"{datetime.datetime.now():%H:%M:%S} 等風扇啟動 (最多 {args.wait_timeout:g} 分鐘) ...", flush=True)
        t_wait0, seen_off, hits, last_note = time.monotonic(), False, 0, time.monotonic()
        while True:
            data, fs, t_start = acquire(1.0, 1.0)
            source, f = fan_running(data, fs)
            if source:
                hits += 1
                if hits == 1:
                    t_ref = t_start
                    wall_ref = datetime.datetime.now() - datetime.timedelta(seconds=time.monotonic() - t_start)
                    already = not seen_off
                if hits >= 2:
                    break
            else:
                hits, seen_off = 0, True
            if time.monotonic() - t_wait0 > 60.0 * args.wait_timeout:
                print(f"{datetime.datetime.now():%H:%M:%S} {args.wait_timeout:g} 分鐘內沒偵測到風扇啟動，結束。")
                return
            if time.monotonic() - last_note > 60.0:
                print(f"{datetime.datetime.now():%H:%M:%S} 還在等 ...", flush=True)
                last_note = time.monotonic()
        print(f"{wall_ref:%H:%M:%S} 偵測到風扇在轉 (由 {source}，f0 約 {f:.1f} Hz)"
              + ("；注意：程式啟動時風扇已經在轉，第 0 分鐘不是真正的啟動時間" if already else ""), flush=True)

    stamp = wall_ref.strftime('%H%M%S')
    log = Log(os.path.join(out_dir, f'warmup_{stamp}.npz'),
              dict(fan_start=wall_ref.isoformat(timespec='seconds'), detect=source, already_running=already,
                   duty=args.duty, notes=args.notes, channels=','.join(CHANNELS)))
    title = f"Fan speed after the start at {wall_ref:%H:%M:%S}, duty {args.duty}%"

    # 2. 依時間表擷取：時間到了就錄存檔的快照，其餘時間做只算轉速的探測
    done = []
    try:
        while len(done) < len(slots):
            el = time.monotonic() - t_ref
            due = [s for s in slots if s not in done and s <= el]
            if due:
                slot, kind, dur = due[-1], 'snap', args.snap_sec
                done.extend(due)
            else:
                nxt = min(s for s in slots if s not in done)
                dur = min(args.probe, nxt - el - NIDAQ.SETTLE_SEC - 2.0)
                if dur < 5.0:
                    time.sleep(max(0.0, nxt - el))
                    continue
                kind = 'probe'
            try:
                data, fs, t_start = acquire(dur, NIDAQ.SETTLE_SEC)
            except nidaqmx.errors.DaqError as e:
                print(f"DAQ 硬體錯誤，2 秒後重試：{e}", flush=True)
                time.sleep(2.0)
                if kind == 'snap':
                    done = [s for s in done if s not in due]
                continue
            t0 = t_start - t_ref
            wall = (wall_ref + datetime.timedelta(seconds=t0)).isoformat(timespec='seconds')
            ref, err, tach = data

            tb, fb = tach_bins(tach, fs)
            if tb is not None:
                st = spread(fb)
                band = (0.97 * fb.min(), 1.03 * fb.max())
            else:
                band = REF_BAND_FULL
            tr, fr = ref_f0_track(ref, fs, *band)
            if tb is None:
                st = spread(fr)
            ref_med = float(np.median(fr))

            name = ''
            if kind == 'snap':
                rpm = int(round(60.0 * st['f0']))
                tag = f"{args.tag}{int(round(slot / 60.0)):02d}"
                name = NIDAQ.record_name(args.duty, rpm, args.snap_sec, tag, tach=tb is not None)
                while any(os.path.exists(os.path.join(out_dir, name + ext)) for ext in ('.wav', '.npz')):
                    name += '-b'
                meta = dict(duty=args.duty, rpm=rpm, tag=tag, recorded=wall, channels=','.join(CHANNELS),
                            elapsed_s=round(t0, 2), fan_start=wall_ref.isoformat(timespec='seconds'), detect=source,
                            notes=args.notes)
                if tb is not None:
                    meta['rpm_tach'] = NIDAQ.tach_summary(tach, fs).get('rpm', np.nan)
                fn = os.path.join(out_dir, name)
                keep_tach = tach if tb is not None else None
                with contextlib.redirect_stdout(io.StringIO()):
                    NIDAQ.save_acquisition_data(fn, ref, err, fs, format='wav', tach=keep_tach)
                    NIDAQ.save_acquisition_data(fn, ref, err, fs, format='npz', tach=keep_tach, **meta)

            log.add(kind, t0, dur, wall, name, tb, fb, tr, fr, st)
            what = f"錄音 {dur:g} s -> {name}" if kind == 'snap' else f"探測 {dur:g} s"
            src, unit = ('tach', '0.1 s 區間') if tb is not None else ('Ref', 'Ref 0.5 s 框')
            print(f"{mmss(t0)} ({wall[11:]}) {what}: {src} f0 {st['f0']:.2f} Hz ({60 * st['f0']:.0f} rpm), "
                  f"{unit} 1/99%: {st['p1']:+.2f}/{st['p99']:+.2f} %, 最低 {st['lo']:+.2f} %, "
                  f"低於 -1 % 的時間 {st['below1']:.1f} %; Ref f0 {ref_med:.2f} Hz", flush=True)
    except KeyboardInterrupt:
        print("中途停止；已完成的段落都已存檔。")

    # 3. 總結
    if log.segs:
        png = os.path.splitext(log.path)[0] + '.png'
        log.plot(png, title)
        print(f"\n轉速紀錄: {log.path}\n圖: {png}")
        print("時間   種類  f0 (Hz)   rpm    1/99 % 範圍     最低 %   低於 -1 % 的時間")
        for s in log.segs:
            print(f"{mmss(s['t0'])}  {'錄音' if s['kind'] == 'snap' else '探測'}  {s['f0']:8.2f}  {60 * s['f0']:6.0f}  "
                  f"{s['p1']:+6.2f}/{s['p99']:+6.2f}  {s['lo']:+7.2f}  {s['below1']:6.1f} %")


if __name__ == '__main__':
    main()
