import numpy as np
import nidaqmx
from nidaqmx.constants import AcquisitionType, TerminalConfiguration, Coupling, ExcitationSource
import scipy.io.wavfile as wavfile
import os
import re
import sys
import datetime

# 錄音存到這個 repo 的 measurements/YYYY-MM-DD/ (gitignored)，和用它的 FxNLMS.py 放在一起
MEASUREMENTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'measurements')

DEVICE_NAME = "cDAQ1Mod1"   # NI-9234 在 NI MAX 裡的名稱
# 通道：ai0 = Ref (J17 R)、ai1 = Err (J17 L)、ai2 = 風扇 tach 與風扇 GND。
# TACH_CHANNEL 設成 None 就回到只錄 Ref/Err 的雙通道 (檔名 <duty>_dual_...)
TACH_CHANNEL = "ai2"
PULSES_PER_REV = 2          # 風扇 tach 每轉 2 個脈衝 (兩個 Hall)，所以 tach 頻率 = 2 f0
TACH_MIN_PP = 1.0           # V：tach 峰對峰值低於這個就當作沒有訊號 (0/5 V 方波經 AC 耦合後仍有約 5 V p-p)
SETTLE_SEC = 3.0            # 開始擷取後先丟掉的秒數：AC 耦合 (0.5 Hz) 濾掉 tach 約 2.5 V 的直流要 2-3 秒

def _iepe_off(ai_channel) -> None:
    """
    關閉通道的 IEPE 激磁電流並讀回確認；確認不了就丟出 RuntimeError，不開始擷取。

    IEPE 開著時 NI-9234 會從輸入端送出 2 mA 定電流，打進 J17 (DAC 輸出) 或 tach 腳 (風扇的開集極輸出)
    都可能損壞對方，所以一定要讀回「激磁來源為無」或「激磁電流 0」才繼續。

    NI-9234 要先設好取樣時鐘才讀得到通道屬性 (否則 DAQmx 錯誤 -201087)，所以在 cfg_samp_clk_timing 之後呼叫。
    電壓通道的預設是激磁來源 internal、電流 0 A，本來就沒有送電流。
    """
    for prop, value in (('ai_excit_src', ExcitationSource.NONE), ('ai_excit_val', 0.0)):
        try:
            setattr(ai_channel, prop, value)
        except nidaqmx.errors.DaqError:
            pass  # 有的驅動版本在激磁來源為無時不接受寫入激磁值，下面讀回確認即可
    readings = {}
    for prop in ('ai_excit_src', 'ai_excit_val'):
        try:
            readings[prop] = getattr(ai_channel, prop)
        except nidaqmx.errors.DaqError as e:
            readings[prop] = f"DAQmx 錯誤 {e.error_code}"
    if readings['ai_excit_src'] == ExcitationSource.NONE or readings['ai_excit_val'] == 0.0:
        return
    raise RuntimeError(f"{ai_channel.name}: 無法確認 IEPE 已關閉 (讀回 {readings})，為了保護接上的設備，不擷取。")

def acquire_ni9234(
    device_name: str,
    channels=("ai0", "ai1"),
    fs: int = 48000,
    duration_sec: float = 5.0,
    settle_sec: float = 0.0
) -> tuple:
    """
    自 NI-9234 同步擷取多個通道的電壓：每個通道都是 IEPE 關閉 (讀回確認)、AC 耦合、+/-5 V。

    Args:
        device_name (str): NI DAQ 裝置名稱 (如 'cDAQ1Mod1' 或 'Dev1'，需於 NI MAX 中確認)。
        channels: 通道名稱，依序存放，例如 ("ai0", "ai1", "ai2") = Ref、Err、tach。
        fs (int): 目標取樣頻率 (Hz)。注意：NI-9234 只有 51.2 kHz / n 這些硬體取樣率，DAQmx 會自動匹配至支援的頻率。
        duration_sec (float): 要保留的擷取時間 (秒)。
        settle_sec (float): 開頭先丟掉的秒數 (等 AC 耦合穩定)；實際擷取 duration_sec + settle_sec 秒。

    Returns:
        tuple: (data, actual_fs)
            - data (np.ndarray): 形狀 (通道數, 取樣點數) 的電壓 (Volts)，順序同 channels。
            - actual_fs (float): 硬體實際執行的取樣頻率。

    Raises:
        RuntimeError: 有通道無法確認 IEPE 已關閉
    """
    channel_list = [f"{device_name}/{ch}" for ch in channels]

    with nidaqmx.Task() as task:
        # 1. 建立類比輸入電壓通道
        ai_channels = []
        for chan in channel_list:
            ai_channel = task.ai_channels.add_ai_voltage_chan(
                physical_channel=chan,
                terminal_config=TerminalConfiguration.PSEUDO_DIFF,
                min_val=-5.0,  # NI-9234 量程為 +/- 5V
                max_val=5.0
            )
            # 交流耦合：濾除 J17 (DAC 輸出) 可能帶有的直流偏壓；tach 的 0/5 V 方波變成約 +/-2.5 V，落在量程內
            ai_channel.ai_coupling = Coupling.AC
            ai_channels.append(ai_channel)

        # 2. 設定取樣時鐘
        task.timing.cfg_samp_clk_timing(
            rate=fs,
            sample_mode=AcquisitionType.FINITE,
            samps_per_chan=int(fs * (duration_sec + settle_sec))
        )

        # 取得硬體實際設定之取樣頻率 (NI-9234 受限於內部 Delta-Sigma ADC 時脈除頻)
        actual_fs = task.timing.samp_clk_rate
        print(f"要求取樣率: {fs} Hz, 硬體實際取樣率: {actual_fs} Hz")
        samples_per_channel = int(actual_fs * (duration_sec + settle_sec))
        # 再次配置
        task.timing.cfg_samp_clk_timing(
            rate=actual_fs,
            sample_mode=AcquisitionType.FINITE,
            samps_per_chan=samples_per_channel
        )

        # 3. 硬體保護 (接的都不是 IEPE 感測器)：關閉 IEPE 激磁電流 (0 mA) 並讀回確認，避免損毀連接設備。
        # NI-9234 要先設好取樣時鐘才讀得到通道屬性，所以放在這裡；task.read 開始擷取之前一定做完
        for ai_channel in ai_channels:
            _iepe_off(ai_channel)

        # 4. 執行擷取
        # 設定 timeout 需大於擷取總時間，避免提前逾時
        timeout = duration_sec + settle_sec + 5.0
        print(f"開始擷取 {duration_sec:g} 秒數據" + (f" (另外先丟掉開頭 {settle_sec:g} 秒)..." if settle_sec else "..."))

        # read_all_avail_samp=False 確保讀取指定數量的樣本
        data = task.read(number_of_samples_per_channel=samples_per_channel, timeout=timeout)

        print("擷取完成。")

    # data 的結構為 list of lists (每個通道一個)，單一通道時是一維 list
    data = np.atleast_2d(np.array(data, dtype=np.float64))
    return data[:, int(round(actual_fs * settle_sec)):], actual_fs

def acquire_ni9234_dual_channel(
    device_name: str,
    ch0: str = "ai0",
    ch1: str = "ai1",
    fs: int = 48000,
    duration_sec: float = 5.0
) -> tuple:
    """
    自 NI-9234 同步擷取雙通道電壓數據 (舊介面，內部改用 acquire_ni9234)。

    Args:
        device_name (str): NI DAQ 裝置名稱 (如 'cDAQ1Mod1' 或 'Dev1'，需於 NI MAX 中確認)。
        ch0 (str): 第一通道名稱 (對應 Reference Mic)。
        ch1 (str): 第二通道名稱 (對應 Error Mic)。
        fs (int): 目標取樣頻率 (Hz)。
        duration_sec (float): 擷取時間長度 (秒)。

    Returns:
        tuple: (x_data, d_data, actual_fs)
            - x_data (np.ndarray): ch0 的電壓數據 (Volts)，浮點數陣列。
            - d_data (np.ndarray): ch1 的電壓數據 (Volts)，浮點數陣列。
            - actual_fs (float): 硬體實際執行的取樣頻率。
    """
    data, actual_fs = acquire_ni9234(device_name, (ch0, ch1), fs, duration_sec)
    return data[0], data[1], actual_fs

def tach_edges(tach: np.ndarray, fs: float) -> tuple:
    """
    找出 tach 每個上升緣的時間。

    上升緣用施密特觸發 (峰對峰值的 30% / 70%) 擋住邊緣的振鈴，時間取穿過 50% 的位置，線性內插到取樣點之間。

    Args:
        tach (np.ndarray): tach 電壓 (AC 耦合後)
        fs (float): 取樣率

    Returns:
        tuple: (t, pp, mid)
            - t (np.ndarray): 上升緣的時間 (秒)；峰對峰值低於 TACH_MIN_PP (沒有訊號) 時是 None。
            - pp (float): 峰對峰值 (V，1% 到 99% 百分位)。
            - mid (float): 50% 的電位 (V)。
    """
    lo, hi = np.percentile(tach, [1, 99])
    pp = float(hi - lo)
    th_lo, mid, th_hi = lo + 0.3 * pp, lo + 0.5 * pp, lo + 0.7 * pp
    if pp < TACH_MIN_PP:
        return None, pp, mid

    # 施密特觸發：高於 th_hi 為 1、低於 th_lo 為 0，中間沿用前一個狀態 (開頭還沒有狀態的取樣維持 -1)
    state = np.full(len(tach), -1, dtype=np.int8)
    state[tach > th_hi] = 1
    state[tach < th_lo] = 0
    known = np.zeros(len(tach), dtype=np.int64)
    k = np.flatnonzero(state >= 0)
    known[k] = k
    np.maximum.accumulate(known, out=known)
    state = state[known]
    rise = np.flatnonzero((state[1:] == 1) & (state[:-1] == 0)) + 1

    # 每個上升緣之前最後一次由下往上穿過 50% 的位置 (tach[c] < mid <= tach[c + 1])
    cross = np.flatnonzero((tach[:-1] < mid) & (tach[1:] >= mid))
    j = np.searchsorted(cross, rise) - 1
    c = np.unique(cross[j[j >= 0]])
    return (c + (mid - tach[c]) / (tach[c + 1] - tach[c])) / fs, pp, mid

def tach_summary(tach: np.ndarray, fs: float, pulses_per_rev: int = PULSES_PER_REV) -> dict:
    """
    由 tach 波形找出每個上升緣的時間 (tach_edges)，算轉速與脈衝的規律性。

    Args:
        tach (np.ndarray): tach 電壓 (AC 耦合後)
        fs (float): 取樣率
        pulses_per_rev (int): 每轉脈衝數

    Returns:
        dict: 一定有 pp (峰對峰值 V)；有訊號時再加上
            edges (上升緣個數)、f_tach (Hz)、f_rot (= f0, Hz)、rpm、
            rpm_1s_min / rpm_1s_max (每秒平均轉速的範圍)、rev_jitter_pct (每轉轉速的標準差 / 平均, %)、
            pulse_sep_deg (每轉 2 個脈衝時，相鄰兩脈衝相隔的角度；另一段是 360 減它)、high_frac (高電位佔的比例)
    """
    t, pp, mid = tach_edges(tach, fs)
    out = {'pp': pp}
    if t is None:
        return out
    out['edges'] = len(t)
    if len(t) < 2 * pulses_per_rev + 1:
        return out

    f_tach = (len(t) - 1) / (t[-1] - t[0])
    out.update(f_tach=f_tach, f_rot=f_tach / pulses_per_rev, rpm=60.0 * f_tach / pulses_per_rev)

    # 每一轉的轉速 (從每個脈衝起算各一次)，以及每秒的平均
    f_rev = 1.0 / (t[pulses_per_rev:] - t[:-pulses_per_rev])
    out['rev_jitter_pct'] = 100.0 * np.std(f_rev) / np.mean(f_rev)
    sec = np.floor(t[:-pulses_per_rev] - t[0]).astype(int)
    count = np.bincount(sec)
    per_s = np.bincount(sec, weights=f_rev)[count > 0] / count[count > 0]
    out['rpm_1s_min'], out['rpm_1s_max'] = 60.0 * per_s.min(), 60.0 * per_s.max()

    if pulses_per_rev == 2:
        gap = np.diff(t)
        a, b = gap[0::2].mean(), gap[1::2].mean()
        out['pulse_sep_deg'] = 360.0 * a / (a + b)
    out['high_frac'] = float(np.mean(tach > mid))
    return out

def print_tach_summary(s: dict, rpm_reading: float = None) -> None:
    """印出 tach_summary() 的結果；給了轉速讀數時一起比較。"""
    if 'rpm' not in s:
        if s.get('edges'):
            print(f"警告：tach 只找到 {s['edges']} 個上升緣 (峰對峰 {s['pp']:.2f} V)，算不出轉速。")
        else:
            print(f"警告：tach 幾乎沒有訊號 (峰對峰 {s['pp']:.3f} V)：可能是開集極輸出沒有上拉、接錯線，或風扇沒轉。")
        return
    print(f"tach: 峰對峰 {s['pp']:.2f} V，{s['f_tach']:.2f} Hz，上升緣 {s['edges']} 個 -> "
          f"轉速 {s['rpm']:.0f} rpm (f0 = {s['f_rot']:.2f} Hz，每轉 {PULSES_PER_REV} 個脈衝)")
    line = f"      每秒平均 {s['rpm_1s_min']:.0f}-{s['rpm_1s_max']:.0f} rpm，每轉轉速的變動 {s['rev_jitter_pct']:.3f}%"
    if 'pulse_sep_deg' in s:
        line += f"，兩個脈衝相隔 {s['pulse_sep_deg']:.1f}° / {360 - s['pulse_sep_deg']:.1f}°"
    print(line + f"，高電位佔 {100 * s['high_frac']:.1f}%")
    if rpm_reading:
        diff = 100.0 * (s['rpm'] - rpm_reading) / rpm_reading
        print(f"      輸入的轉速讀數 {rpm_reading} rpm，tach 與它差 {diff:+.2f}%")
        if abs(diff) > 3:
            print("警告：差超過 3%：每轉脈衝數可能不是 2，或讀數不是這次錄音當下的。")

def save_acquisition_data(filename: str, x_data: np.ndarray, d_data: np.ndarray, fs: float, format: str = 'wav',
                          tach: np.ndarray = None, **meta):
    """
    將擷取數據儲存至硬碟。

    Args:
        filename (str): 檔案名稱 (不含副檔名或含副檔名皆可)。
        x_data (np.ndarray): 參考麥克風電壓陣列。
        d_data (np.ndarray): 誤差麥克風電壓陣列。
        fs (float): 實際取樣頻率。
        format (str): 'wav' 或 'npz'。
        tach (np.ndarray): 風扇 tach 電壓陣列，None 表示沒有錄 tach。wav 的第三聲道；npz 的 tach 欄位。
        **meta: 一併存進 npz 的量測條件，例如 duty=100, rpm=36159 (wav 不存)。
    """
    # 只去掉 .wav / .npz：名稱裡的小數點不是副檔名 (例如 50_dual_17960_2.5s)
    base_name, ext = os.path.splitext(filename)
    if ext.lower() not in ('.wav', '.npz'):
        base_name = filename

    if format.lower() == 'wav':
        # 合併為多聲道陣列，形狀為 (samples, channels)：Ref, Err[, tach]
        columns = (x_data, d_data) if tach is None else (x_data, d_data, tach)
        data_f32 = np.column_stack(columns).astype(np.float32)
        # 轉換為 32-bit 浮點數，確保儲存電壓值不失真

        out_name = f"{base_name}.wav"
        # 依據 IEEE 754 標準，scipy 可直接寫入 float32
        wavfile.write(out_name, int(fs), data_f32)
        print(f"數據已儲存為 32-bit Float WAV ({data_f32.shape[1]} 聲道): {out_name}")

    elif format.lower() == 'npz':
        out_name = f"{base_name}.npz"
        extra = {} if tach is None else {'tach': tach}
        # 儲存為未壓縮的 NumPy 二進位檔案，保留 64-bit 精度
        np.savez(out_name, x=x_data, d=d_data, fs=fs, **extra, **meta)
        print(f"數據已儲存為 NumPy 陣列: {out_name}")

    else:
        raise ValueError("不支援的格式。請選擇 'wav' 或 'npz'。")

def record_name(duty: int, rpm: int, duration_sec: float, tag: str = '', tach: bool = False) -> str:
    """
    由量測條件組出錄音檔名 <duty>_dual_<rpm>_<秒數>s[_<標籤>] (不含副檔名)，
    例如 (100, 36159, 60.0) -> 100_dual_36159_60s，(100, 36159, 10, 'refA') -> 100_dual_36159_10s_refA。
    有 tach 通道的錄音中間改成 tach：(100, 36159, 60.0, tach=True) -> 100_tach_36159_60s。

    用途：FxNLMS.py 的 fan_tones() 用這個轉速決定評估時要量哪一條線 (轉速音 f0 與 BPF)，
    轉速填錄音當下的讀數即可，與實際值差 5% 以內都找得到。檔名由程式組成，不必手打整串名稱。
    標籤標示 mic 位置等條件：同一天同樣 duty、轉速的多次錄音靠它區分 (例如調 mic 位置找相干性時)。

    Raises:
        ValueError: duty 不在 1-100、轉速不大於 0 (與 fan_tones() 的檔名檢驗相同)，或標籤有英數字和 - 以外的字元
    """
    if not (1 <= duty <= 100) or rpm <= 0:
        raise ValueError(f"duty ({duty}) 須在 1-100、轉速 ({rpm}) 須大於 0")
    if tag and not re.fullmatch(r'[A-Za-z0-9-]+', tag):
        raise ValueError(f"標籤 ({tag}) 只能用英數字和 -")
    kind = 'tach' if tach else 'dual'
    return f"{duty}_{kind}_{rpm}_{duration_sec:g}s" + (f"_{tag}" if tag else "")

def run_daq(device_name: str, duty: int, rpm: int, fs: int = 48000, duration_sec: float = 5.0, tag: str = '',
            out_dir: str = None, tach_ch: str = None, settle_sec: float = SETTLE_SEC):
    """
    執行 NI-9234 擷取 (ai0 Ref、ai1 Err，給 tach_ch 時再加 tach) 並儲存數據 (.wav 與 .npz)。

    存到 out_dir，預設 MEASUREMENTS_DIR/<今天日期 YYYY-MM-DD>/。檔名由 record_name() 依 duty、轉速、秒數與標籤組成；
    npz 另存 duty、rpm、tag、錄音開始時間 recorded 與通道 channels，檔案改名或搬走也不會遺失；
    有 tach 時再存 tach 波形與由它算出的轉速 rpm_tach。
    已有同名檔案時不擷取，避免覆蓋舊的錄音。

    Args:
        device_name (str): NI DAQ 裝置名稱。
        duty (int): 風扇 duty (%)，1-100。
        rpm (int): 錄音當下的風扇轉速讀數 (rpm)。
        fs (int): 取樣頻率。
        duration_sec (float): 擷取持續時間 (不含 settle_sec)。
        tag (str): 標籤 (mic 位置等)，英數字和 -，可空白。
        out_dir (str): 存檔資料夾；None 時用 MEASUREMENTS_DIR/<今天日期>/。
        tach_ch (str): tach 的通道 (例如 "ai2")；None 表示不錄 tach。
        settle_sec (float): 開頭先丟掉的秒數 (AC 耦合穩定)。
    Example:
        run_daq(device_name="cDAQ1Mod1", duty=100, rpm=36159, fs=48000, duration_sec=60.0, tag="refA", tach_ch="ai2")
    """
    if out_dir is None:
        out_dir = os.path.join(MEASUREMENTS_DIR, datetime.date.today().isoformat())
    name = record_name(duty, rpm, duration_sec, tag, tach=bool(tach_ch))
    filename = os.path.join(out_dir, name)
    existing = [f"{name}{ext}" for ext in ('.wav', '.npz') if os.path.exists(f"{filename}{ext}")]
    if existing:
        print(f"{out_dir} 已有同名檔案 {', '.join(existing)}，不擷取以免覆蓋。請確認 duty 與轉速讀數，或換一個標籤。")
        return

    channels = ("ai0", "ai1") + ((tach_ch,) if tach_ch else ())
    try:
        recorded = datetime.datetime.now().isoformat(timespec='seconds')
        data, actual_fs = acquire_ni9234(device_name, channels, fs, duration_sec, settle_sec)
    except nidaqmx.errors.DaqError as e:
        print(f"DAQ 硬體錯誤: {e}")
        print("請確認 NI-DAQmx 驅動程式已安裝，且裝置名稱與 NI MAX 中顯示一致。")
        return
    except RuntimeError as e:
        print(e)
        return

    x_rec, d_rec = data[0], data[1]
    tach = data[2] if tach_ch else None
    print(f"x 陣列形狀: {x_rec.shape}, 數值範圍: [{x_rec.min():.4f}, {x_rec.max():.4f}] V")
    print(f"d 陣列形狀: {d_rec.shape}, 數值範圍: [{d_rec.min():.4f}, {d_rec.max():.4f}] V")

    meta = dict(duty=duty, rpm=rpm, tag=tag, recorded=recorded, channels=','.join(channels))
    summary = None
    if tach is not None:
        print(f"tach 數值範圍: [{tach.min():.3f}, {tach.max():.3f}] V")
        summary = tach_summary(tach, actual_fs)
        if 'rpm' in summary:
            meta['rpm_tach'] = summary['rpm']

    # 儲存數據 (先存檔，之後的列印或繪圖出錯也不會丟掉這次錄音)
    os.makedirs(out_dir, exist_ok=True)
    save_acquisition_data(filename, x_rec, d_rec, actual_fs, format='wav', tach=tach)
    save_acquisition_data(filename, x_rec, d_rec, actual_fs, format='npz', tach=tach, **meta)
    if summary is not None:
        print_tach_summary(summary, rpm)

    # 繪製前 1000 個取樣點驗證 (有 tach 時畫在下面另一張)
    import matplotlib.pyplot as plt
    t = np.arange(1000) / actual_fs
    rows = 1 if tach is None else 2
    fig, axes = plt.subplots(rows, 1, figsize=(10, 4 * rows), sharex=True, squeeze=False)
    ax = axes[0, 0]
    ax.plot(t, x_rec[:1000], label='Reference (ch0)')
    ax.plot(t, d_rec[:1000], label='Error (ch1)', alpha=0.7)
    if tach is not None:
        axes[1, 0].plot(t, tach[:1000], color='tab:green', label=f'Tach ({tach_ch})')
    for ax in axes[:, 0]:
        ax.set_ylabel("Voltage (V)")
        ax.legend()
        ax.grid(True)
    axes[-1, 0].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.show()

def check_inputs(device_name: str = DEVICE_NAME, tach_ch: str = TACH_CHANNEL, fs: int = 48000, seconds: float = 2.0,
                 settle_sec: float = SETTLE_SEC):
    """
    接線檢查：擷取幾秒，印出各通道的電位與 tach 算出的轉速，不存檔。
    """
    channels = ("ai0", "ai1") + ((tach_ch,) if tach_ch else ())
    try:
        data, actual_fs = acquire_ni9234(device_name, channels, fs, seconds, settle_sec)
    except nidaqmx.errors.DaqError as e:
        print(f"DAQ 硬體錯誤: {e}")
        print("請確認 NI-DAQmx 驅動程式已安裝，且裝置名稱與 NI MAX 中顯示一致。")
        return
    except RuntimeError as e:
        print(e)
        return
    for label, ch, v in zip(("Ref", "Err", "tach"), channels, data):
        print(f"{label:4s} ({ch}): rms {np.sqrt(np.mean(v ** 2)) * 1e3:9.3f} mV，峰值 {np.max(np.abs(v)):.4f} V")
    if tach_ch:
        print_tach_summary(tach_summary(data[2], actual_fs))

if __name__ == "__main__":
    # python NIDAQ.py check：接線檢查 (擷取 2 秒，印出各通道電位與 tach 轉速，不存檔)
    if len(sys.argv) > 1 and sys.argv[1] == 'check':
        check_inputs()
        sys.exit()

    # 每次錄音都重新輸入 duty、轉速讀數與標籤，檔名由程式組成，不會沿用上一段的轉速
    # 存到 MEASUREMENTS_DIR/<今天日期>/ (這個 repo 的 measurements/)
    duration_sec = 60.0
    try:
        duty = int(input("風扇 duty (%): "))
        rpm = int(input("風扇轉速讀數 (rpm): "))
        tag = input("標籤 (mic 位置等，英數字和 -，可空白): ").strip()
        name = record_name(duty, rpm, duration_sec, tag, tach=bool(TACH_CHANNEL))
        print(f"存到 {os.path.join(MEASUREMENTS_DIR, datetime.date.today().isoformat(), name)}")
    except ValueError as e:
        print(f"輸入無效: {e}")
    else:
        run_daq(device_name=DEVICE_NAME, duty=duty, rpm=rpm, fs=48000, duration_sec=duration_sec, tag=tag,
                tach_ch=TACH_CHANNEL)
