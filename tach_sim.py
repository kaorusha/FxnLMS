"""
tach 參考與參考麥 FxNLMS 的 ANC 離線模擬

用有 tach 的 NIDAQ 錄音 (2026-11-25 起：板子跑 PathMeasure，NI-9234 錄 J17 的 Ref、Err 與風扇 tach) 和韌體現在用的
Ŝ (預設韌體 repo 的 measurements/anc_paths/second_path.bin，沒有這個檔時用 second_path.h)，在 48 kHz 核心上逐點模擬：

  fw     韌體的 FxNLMS (anc_fxnlms.c)：參考麥 -> 400-4000 Hz 帶通 -> W (2048 階)，mu 0.01 (FxNLMS.FW_MU)，x' 功率 IIR
         平滑 (0.999)，漏洩每 16 點套用一次，輸出限幅 0.9 加防飽和 (ANC_RESCALE)。W 的更新只看參考帶通內：e 與 x' 先過
         同一個帶通 (ANC_UPDATE_BAND，2026-12-03；--no-update-band 用之前的做法)。四項發散保護 (FwGuards；--no-fw-guard
         關)：判定後 y 淡出、W 停住，表上印出原因與時間。突發聲閘門 (ANC_GATE，2026-12-09；--no-gate 關)：帶通內
         Err 的 5 ms 平均比之二的 1 秒平均大 12 dB 時，之二不算這些取樣、W 不更新，表上印出關了幾次、多久。
         回授中和假設完全 (F̂ = F)，參考就是錄音的 Ref。
  fw 線上 Ŝ (--ospm，run_fw_ospm)：同樣的韌體 FxNLMS，喇叭另外送出帶通的白雜訊 (探測雜訊)，Ŝ 用 NLMS 從探測雜訊學
         到 Err 的路徑 (Eriksson 的做法)，x' 用當下的 Ŝ 逐點算；probe:<dBFS> 探測的 rms 固定，scaled:<dB> 探測在 Err 上
         維持在帶通內殘差的 <dB>。給 Ŝ 是別的地方或很久以前量的 (--s-hat、--s-hat-gain) 時，看能不能自己修正。
  fw 擾動法 (--perturb，run_fw 的 perturb、perturb_estimate)：同樣的韌體 FxNLMS，在排定的時間把 W 停住，先送出 W * u、
         再送出 beta W * u，各 T 秒 (PI-CFG 的做法，report repo 對照表第 66 列)，用兩個狀態的 Err/Ref 與 y/Ref 解出 S：
         各階用 tach 鎖相，寬頻用 Welch 互頻譜 (論文的式 7)。喇叭不另外出聲。目前只比較估計的 S 對真實 S，不回頭改 Ŝ。
  tach   窄頻 FxLMS：每一階 k 一個複數權重 w_k，y = Re(sum w_k exp(j k phi))。phi 是由 tach 上升緣因果外插的轉子角度
         (只用已經發生的上升緣，以最近 8 圈的平均轉速外插)。濾波參考用 Ŝ 在 k f0 的複數響應，步長依 |Ŝ(k f0)|^2 正規化
         (加一個底，s_response)，每一階都以時間常數 tau 收斂 (--tau，可給多個值比較)；再依轉速把整組步長縮小到等效迴路
         預測的最大放大量不超過 --max-db (sensitivity_peak、step_schedule)。所以 tau 是最快的時間常數：demo1646 的 Ŝ
         在 100% 約 23 ms、50% 約 20 ms、30% 約 60 ms。不縮時 30%、50% 在 tau 5-10 ms 會發散 (見 run_tach)。
         k f0 在 --tach-band 內的階才開 (--orders 只開指定的階)，輸出同樣限幅 0.9 加防飽和 (整組 w 一起縮)。
         逐階發散保護 (預設開，--no-guard 關)：某一階的殘差比同一時間 ANC 關時大 3 dB、持續 0.3 秒，就把那一階關掉；
         S 與 Ŝ 在某一階差超過 90 度時，不關的話那一階會拖垮所有階 (見 run_tach)。韌體沒有逐階保護，用 --no-guard。
         韌體 Tach 版的發散保護 (2026-12-11 起模擬；--no-fw-guard 關)：之一到之三與突發聲閘門 (FwGuards，Tach 版沒有
         之四)，判定後靜音 --tach-restart 秒 (預設 5，韌體 ANC_AUTO_RESTART_S) 自動重來，靜音期間之二的基準照常更新。
         --base-f0-exp P：提議的韌體改法，之二的基準跟著 tach 的轉速縮放 x (f0 / 量基準時的 f0)^P。
  table  tach 加上依轉速存權重 (gain scheduling)：f0 每 1 Hz 一格存一組 w_k。轉速到了存過的格子就直接拿那組來用並繼續調，
         沒存過的格子沿用目前的 w。表先用同一段錄音從頭跑一遍建立 (等於這次運轉稍早已經經過這些轉速)，再從頭跑一次評估。
         tach 每圈 2 個一樣的脈衝，分不出哪一個是第 0 個，所以奇數階的相位在重新開機後有 180 度的不確定；
         表只能在同一次運轉內沿用 (這裡的兩遍是同一段錄音，上升緣的編號相同)。

誤差麥 e = d + S * y。S 預設與 Ŝ 相同 (沒有模型誤差)。S 的誤差：--s-true 換一組 S 當真實路徑，--s-delta A,B 在真實路徑
加上兩個量測的差 (例如同一天出風口前有人 - 沒人的 S，模擬有人站到出風口前)。路徑可以是 .bin、.h 或韌體 repo 的
pathmeas.py 量測 (.npz，用 tools/export_paths.py 的方法換成 48 kHz 核心的 2048 階；舊韌體的量測自動換算)。
有 S 誤差時先印出各階的相位差：兩種做法都用 Ŝ 算梯度，差超過 90 度的頻率調整方向就是錯的。
回授中和的誤差 (只影響 fw，tach 不用參考麥)：--f-true 換一組 F 當真實的回授路徑，或 --f-error G,T 把 F̂ 乘上 G dB、
延遲 T 微秒當真實的 F，fw 的參考就多出 (F - F̂) * y (逐點算，慢約 7 倍)。2026-11-26：100% 時連回授中和都拿掉，f0 也只少
2.5 dB (W 會把漏回參考麥的部分一起學進去)，所以 F̂ 的誤差不是實驗室 f0 只降 9-11 dB (模擬 +22) 的原因。
合成拍手 (--clap，2026-12-09)：在指定的時間把白雜訊乘 5 ms 衰減、長 60 ms 的突發聲加到 Err (--clap-ref 時參考麥也加)，
帶通內開頭 15 ms 比沒有 ANC 時前 1 秒大 --clap-db (預設 22 dB，約 12/09 實驗室第一下拍手)。看發散保護之二會不會誤判、
突發聲閘門關多久、拍手後各音調多久回來 (print_claps；和 --no-gate 比)。
錄音換成板子單位：J17 的電壓除以 J17_FULL_SCALE_VPEAK。ANC 從第 --start 秒開始 (之前 y = 0、權重不動)。

評估 (和韌體 repo 的 tools/anc_labtest.py 同樣的量法)：0.5 秒 Hann 窗、每 0.25 秒一段的功率譜；音調 = k f0 +/-6 Hz 內的
功率，f0 用這段時間 tach 的中位數；總量 60 Hz-20 kHz、A 加權總量、400-4000 Hz，以及 500 Hz-10 kHz 的 1/3 倍頻程中
變大最多的一個 (正值 = 都沒變大)。這段時間內轉速變動超過 0.5% (例如轉速切換) 時，音調改用階次追蹤
(tach_lock.order_amplitudes，跟著轉速走的 +/-7.5 Hz)。每個數字都是同一段時間 ANC 關 (d) 對 ANC 開 (e) 的 dB，
正值 = 變小聲。穩態的段落另外用階次頻譜拆成線 (+/-0.05 Hz) 與裙邊 (0.05-2 Hz) 各降多少。

沒有給 S 誤差時是模擬的上限：S 與 Ŝ 相同、回授中和完全、錄音中沒有人移動造成 S 改變。

用法 (在 FxNLMS 資料夾)：
    python tach_sim.py <錄音.npz> [--tau 0.005,0.02,0.1] [--table] [--segments 20-31,31-32.5,32.5-37,40-90] [--xlim 28-40]
    python tach_sim.py <錄音.npz> --s-delta "<有人>.npz,<沒人>.npz" --tag seated
    python tach_sim.py <錄音.npz> --boost 6:7:7 --tag lab6f0     (6 f0 調成實驗室的音量，見 --boost)
    python tach_sim.py <錄音.npz> --start 3 --clap 20,30,45 --tag clap     (合成拍手，再加 --no-gate 比較)
    python tach_sim.py 50_tach_18321_90s_step100.npz --start 15 --no-fw --orders 1,5,6 --no-guard --base-f0-exp 5
        (50% 開始、轉到 100%：之二的基準在 50% 量，現在的韌體會判定；--base-f0-exp 跟著轉速)
  輸出：印出各段的表，並在錄音旁存 <錄音名>_sim[_tag].png (Err 的 f0、6 f0 與總量對時間；--xlim 另存放大的一張)
  與 <錄音名>_sim[_tag].txt (印出的內容)。
"""
import argparse
import io
import json
import os
import sys
import time

import numpy as np
from scipy import signal
from scipy.linalg import blas
from scipy.ndimage import maximum_filter1d

import NIDAQ
import tach_lock
from FxNLMS import (FIRMWARE_DIR, FW_FS, FW_W_TAPS, FW_MU, FW_LEAK, FW_EPSILON, FW_OUTPUT_LIMIT, FW_REF_BAND,
                    FW_UPDATE_BAND, load_anc_path_header)

# J17 (板子 DAC 送出的麥克風訊號) 的滿刻度峰值電壓：把 NI 錄到的電壓換成板子單位 (ADC 滿刻度 = 1)。
# 由同一顆風扇 100% 時參考麥的寬頻均方決定：韌體等待期間的狀態列 ref = -44.2 ~ -44.8 dB (板子單位，11/17-11/24 共 13 次)，
# 11/25 NI 錄 J17 R 為 -42.0 dBV^2，相差 2.4 dB -> 1.32 V 峰值 (0.93 V rms)。8/4 的錄音 (ADAU1787 J23，以 ADC 滿刻度
# 2.25 V rms 換算) 得 -43.9 dB，與狀態列差 0.5 dB，換算方式一致。
J17_FULL_SCALE_VPEAK = 1.32

# anc_fxnlms.h 裡 FxNLMS.py 沒有的設定
FW_PWR_ALPHA = 0.999        # ANC_PWR_SMOOTH_ALPHA
FW_LEAK_INTERVAL = 16       # ANC_LEAK_INTERVAL
# 韌體的四項發散保護 (FwGuards)：判定後 y 在 FW_TRIP_FADE_S 內淡出到 0、W 停住
FW_TRIP_TAU = 0.25          # ANC_TRIP_TAU_S：之一 (截斷比例) 與之三 (低頻的 y) 的平均時間常數
FW_TRIP_CLIP = 0.5          # ANC_TRIP_CLIP_FRACTION：之一
FW_TRIP_ERR_DB, FW_TRIP_ERR_TAU, FW_TRIP_ERR_REF_TAU = 2.0, 1.0, 2.0   # ANC_TRIP_ERR_*：之二 (帶通內 Err 對基準)
FW_TRIP_LOW_HZ, FW_TRIP_LOW_DBFS = 200.0, -30.0                       # ANC_TRIP_LOW_*：之三 (2026-12-03)
FW_TRIP_W2, FW_TRIP_W2_EVERY = 10000.0, 16   # ANC_TRIP_W2：之四，W 的總能量 sum w^2 (2026-12-07)，韌體每 16 點算完一次
FW_TRIP_FADE_S = 0.005      # ANC_TRIP_FADE_MS
# 突發聲閘門 (ANC_GATE_*，韌體 f0747e9，2026-12-09)：門檻、快平均的時間常數、回到門檻下後再關多久、最多連續關多久
FW_GATE_DB, FW_GATE_FAST_TAU, FW_GATE_HOLD_S, FW_GATE_MAX_S = 12.0, 0.005, 0.1, 0.5
FW_TRIP_QUIET_S = 0.010     # ANC_TRIP_QUIET_MS：判定後淡出完再過這麼久，之二的基準才開始更新 (anc_fxnlms.c 4d)
FW_SWITCH_FADE_S = 0.05     # ANC_SWITCH_FADE_MS：重來後輸出從 0 淡入，淡入完才更新、才累計保護
# 判定後自動重來 (ANC_AUTO_RESTART_*，韌體 6a0a637，2026-12-09；只有 run_tach 模擬)：靜音幾秒後重來、連續最多幾次、
# 判定時這一輪已經跑了這麼久就不算連續
FW_AUTO_RESTART_S, FW_AUTO_RESTART_MAX, FW_AUTO_RESTART_GOOD_S = 5.0, 3, 60.0
BASE_F0_REF = 600.0         # --base-f0-exp：轉速代理 (f0 / BASE_F0_REF)^P，除這個值只為了讓數值在 1 附近
# 線上 Ŝ (run_fw_ospm)
OSPM_MU = 0.01              # Ŝ 的 NLMS 步長 (對探測雜訊的功率正規化)
OSPM_PWR_TAU = 0.05         # 探測雜訊功率的平滑 (秒)，給 NLMS 正規化
OSPM_CTRL_TAU = 0.2         # scaled：帶通內殘差與探測在 Err 上的估計功率的平滑 (秒)
OSPM_CTRL_EVERY = 480       # scaled：每 10 ms 調一次探測的增益
OSPM_CTRL_EXP = 0.25        # scaled：每次往目標靠近 1/4 (dB)，每次最多變 x0.8-x1.25
OSPM_START_DB = -30.0       # scaled：探測一開始的 rms (dBFS，y 的單位)
OSPM_PROBE_DB = (-70.0, -15.0)   # scaled：探測 rms 的上下限 (dBFS)
OSPM_TRACK_S = 0.1          # 每 0.1 秒記一次 Ŝ 對真實 S 的誤差
OSPM_NFFT = 8192
OSPM_NOTCH_R = 0.995         # 陷波器的極點半徑：-3 dB 寬約 (1 - r) fs / pi = 76 Hz，tach 外插的 f0 差 +/-0.5 Hz 時 6 f0 也蓋得住
# 擾動法辨識 S (PI-CFG，run_fw 的 perturb 與 perturb_estimate)
PERT_SETTLE_S = 0.02        # 每個狀態開頭不算的時間：y 剛變，Err 還在過渡
PERT_COH_BLOCKS = 4         # 各階的相干：每個狀態切成 4 段鎖相

PERT_NPERSEG = 2048         # 寬頻 (論文的式 7)：Welch 互頻譜一段 2048 點 (23.4 Hz)
PERT_GAP_HZ = (440.0, 535.0)   # f0 以下的頻段 (100% 時 f0 約 600 Hz)：換地點後 Ŝ 相位差超過 90 度的地方 (11/17 在 447 Hz 發散)
PERT_TONE_HW = 35.0         # 寬頻統計的「音調之間」= 離每個 k f0 超過這麼多 Hz
# 合成拍手 (--clap，make_claps 與 print_claps，2026-12-09)：白雜訊乘指數衰減，像 12/09 實驗室的拍手
CLAP_TAU_S, CLAP_LEN_S, CLAP_MEAS_S = 0.005, 0.06, 0.015   # 衰減的時間常數、長度、量準位用的開頭
CLAP_SEED = 7
CLAP_BEFORE = (-0.6, -0.1)                                   # print_claps：拍手前的基準時段 (秒，相對於拍手)
CLAP_WIN = ((0.06, 0.16), (0.16, 0.26), (0.26, 0.36), (0.5, 0.6))   # 拍手後比較的時段 (拍手本身 60 ms 就結束)
CLAP_ORDERS = (1, 6)

RUNTIME_S = os.path.join(FIRMWARE_DIR, 'measurements', 'anc_paths', 'second_path.bin')
HEADER_S = os.path.join(FIRMWARE_DIR, 'second_path.h')
RUNTIME_F = os.path.join(FIRMWARE_DIR, 'measurements', 'anc_paths', 'feedback_path.bin')
HEADER_F = os.path.join(FIRMWARE_DIR, 'feedback_path.h')
LEGACY_BEFORE = '2026-11-05T18:00'   # 這之前的 pathmeas 量測是舊的 192 kHz 韌體 (48 kHz 核心從 11/5 18:16 那組開始)

TONE_HW = 6.0               # anc_labtest.py：音調 = k f0 +/-6 Hz 內的功率
PSD_SEG = 0.5               # anc_labtest.py：0.5 秒一段，每 0.25 秒一段
STEADY_SPREAD = 0.005       # 段落內 f0 的 1-99 百分位差超過這個比例就改用階次追蹤
REPORT_ORDERS = (1, 2, 3, 4, 5, 6, 12, 18)
TABLE_BIN_HZ = 1.0          # 依轉速存權重的格寬 (f0)
FLOOR_DB, FLOOR_HZ = -20.0, 400.0   # tach 步長正規化的底：每一階 +/-400 Hz 內最大 |Ŝ|^2 的 -20 dB (s_response)
SENS_MAX_DB = 3.0           # tach 步長依轉速縮放到等效迴路的最大放大量不超過這個值 (sensitivity_peak)
# tach 逐階發散保護 (run_tach)：殘差比 ANC 關大 GUARD_DB、持續 GUARD_HOLD 秒就關掉那一階
GUARD_DB, GUARD_TAU, GUARD_HOLD = 3.0, 0.05, 0.3   # 0.1 秒會誤判 S 差約 40 度、音又弱的階 (11/26)
GUARD_STEADY = 0.005        # 0.2 秒內轉速變動小於這個比例才判定
GUARD_RESET = 0.05          # 轉速離關掉時超過這個比例，那一階重新開
COLORS = {'ANC off': '#8a8a8a', 'fw': '#2a6fdb', 'table': '#8e44ad'}
TACH_COLORS = ('#159a85', '#d9822b', '#c0392b', '#6b8e23')
OSPM_COLORS = ('#e8702a', '#5b2c83', '#b07d12', '#2e8b57')   # fw 線上 Ŝ 的各組 (--ospm)


def load_path(fn: str) -> tuple:
    """
    讀路徑：.bin = 韌體開機時讀的 measurements/anc_paths/*.bin ("ANCP"、uint32 版本、路徑、取樣率、階數、108 bytes 註記、
    float32 係數)，.h = second_path.h / feedback_path.h，.npz = 韌體 repo 的 pathmeas.py 量測結果，用韌體 repo 的
    tools/export_paths.py 換成 48 kHz 核心的 2048 階 (和匯出標頭檔相同的截取與淡出)。LEGACY_BEFORE 以前量的是舊的
    192 kHz 韌體，照 export_paths.py --legacy-192k 換算。

    Returns:
        tuple: (係數, 取樣率, 說明)
    """
    if fn.lower().endswith('.npz'):
        sys.path.insert(0, os.path.join(FIRMWARE_DIR, 'tools'))
        import export_paths
        z = np.load(fn)
        meta = json.loads(str(z['meta']))
        legacy = meta.get('started', '') < LEGACY_BEFORE
        ir, _ = export_paths.core_ir(z, legacy)
        h = export_paths.shape(ir, meta['fs'], meta['path']).astype(np.float64)
        return h, int(meta['fs']), os.path.splitext(os.path.basename(fn))[0] + (' (舊韌體，換算)' if legacy else '')
    if fn.lower().endswith('.bin'):
        raw = open(fn, 'rb').read()
        if raw[:4] != b'ANCP':
            raise ValueError(f'{fn}: 不是 ANCP 檔')
        _, _, fs, taps = (int(v) for v in np.frombuffer(raw[4:20], '<u4'))
        note = raw[20:128].rstrip(b'\0').decode('ascii', 'replace')
        return np.frombuffer(raw[128:128 + 4 * taps], '<f4').astype(np.float64), fs, note
    taps, fs = load_anc_path_header(fn)
    with open(fn, encoding='utf-8') as f:
        src = next((l.split(':', 1)[1].strip() for l in f if l.strip().startswith('* Source:')), '')
    return taps, fs, src


def causal_rotor(t_e: np.ndarray, ph_e: np.ndarray, t: np.ndarray, ppr: int = NIDAQ.PULSES_PER_REV,
                 revs: int = 8) -> tuple:
    """
    即時系統拿得到的轉子角度：在時間 t 只用 t 以前的上升緣，從最後一個上升緣以最近 revs 圈的平均轉速外插。
    上升緣本身有約 2 us (100%)、3 us (50%) rms 的抖動 (2026-11-25 錄音；16 倍升頻找邊緣也一樣，不是 NI 取樣造成的)，
    只看上一圈的轉速會差 +/-0.5%；平均 8 圈後轉速變化 (例如轉速切換時每秒 290 Hz) 只落後約 2 Hz。

    Returns:
        tuple: (角度 rad, f0 Hz, 有效 (至少已經有 revs 圈))
    """
    i = np.searchsorted(t_e, t, side='right') - 1
    ok = i >= revs * ppr
    i = np.maximum(i, revs * ppr)
    f0 = revs / (t_e[i] - t_e[i - revs * ppr])
    return ph_e[i] + 2 * np.pi * (t - t_e[i]) * f0, f0, ok


def parse_band(text: str) -> tuple:
    """'lo-hi' 或多段 'lo-hi+lo-hi@dB+...' (Hz；@dB = 這一段的增益，預設 0) -> ((lo, hi, dB), ...)"""
    out = []
    for s in text.split('+'):
        rng, _, g = s.partition('@')
        lo, hi = (float(v) for v in rng.split('-'))
        out.append((lo, hi, float(g) if g else 0.0))
    return tuple(out)


def band_filter(x, band):
    """
    參考帶通：band = (lo, hi) 或多段 ((lo, hi[, dB]), ...)。每段是 4 階 Butterworth 帶通 (與 anc_ref_band.h 相同的設計)，
    多段時乘上各自的增益後並聯相加 (只讓各個音附近進參考；韌體要多幾組雙二階段)。各段增益用來平衡 x' 裡各個音的
    功率：W 共用一個依 x' 總功率正規化的步長，x' 大的音 (Ŝ 強的低頻) 會分走大部分的步長。
    """
    bands = (band,) if np.isscalar(band[0]) else band
    return sum((10 ** (b[2] / 20) if len(b) > 2 else 1.0)
               * signal.sosfilt(signal.butter(4, b[:2], 'bandpass', fs=FW_FS, output='sos'), x) for b in bands)


class CausalBand:
    """
    band_filter 的逐點因果版本 (同樣的 4 階 Butterworth、多段並聯、各段增益)，給迴路內要逐點算的訊號：韌體 W 更新用的
    帶通後誤差 (e_band) 與回授中和有誤差時的 x'。prime() 先讓一段訊號通過 (例如 ANC 開始前 e = d)，之後 step() 每次
    一個取樣；狀態和 scipy sosfilt 的 zi 相同 (Direct Form II Transposed)。
    """

    def __init__(self, band):
        bands = (band,) if np.isscalar(band[0]) else band
        self.parts = []
        for b in bands:
            sos = signal.butter(4, b[:2], 'bandpass', fs=FW_FS, output='sos')
            gain = 10 ** (b[2] / 20) if len(b) > 2 else 1.0
            self.parts.append((gain, sos, [tuple(float(c) for c in row) for row in sos], [[0.0, 0.0] for _ in sos]))

    def prime(self, x):
        """整段 x 通過 (向量化)，留下最後的狀態；回傳濾波後的 x (和 band_filter 相同)"""
        out = np.zeros(len(x))
        if len(x):
            for gain, sos, _, z in self.parts:
                yb, zf = signal.sosfilt(sos, x, zi=np.array(z))
                z[:] = zf.tolist()
                out += gain * yb
        return out

    def step(self, v):
        out = 0.0
        for gain, _, rows, z in self.parts:
            s = v
            for (b0, b1, b2, _a0, a1, a2), zk in zip(rows, z):
                o = b0 * s + zk[0]
                zk[0] = b1 * s - a1 * o + zk[1]
                zk[1] = b2 * s - a2 * o
                s = o
            out += gain * s
        return out


class FwGuards:
    """
    韌體的四項發散保護 (anc_fxnlms.c 的 4b、4d、4e 與 W 總能量)，逐點：
      之一：截斷的取樣比例 (FW_TRIP_TAU 平均) 超過 FW_TRIP_CLIP。防飽和開著時 y 被縮放而不截斷，幾乎不會判定。
      之二：帶通內 Err (e_band) 的均方 (FW_TRIP_ERR_TAU 平均，從基準起算) 比喇叭沒出聲時的基準大 FW_TRIP_ERR_DB。
            基準是 ANC 開始前 (韌體的等待期間) 以 FW_TRIP_ERR_REF_TAU 平均，權重要超過 0.5 才判定，所以 ANC 開始前
            要有約 1.4 秒以上 (韌體等 15 秒；--start 預設 1 秒時之二不判定)。
      之三：送出的 y 經 FW_TRIP_LOW_HZ 的 4 階 Butterworth 低通，均方 (FW_TRIP_TAU 平均) 超過 FW_TRIP_LOW_DBFS。
      之四：W 的總能量 sum w^2 超過 FW_TRIP_W2 (2026-12-07)；呼叫端每 FW_TRIP_W2_EVERY 點用 step_w2 查一次。
    判定後由呼叫端把 y 在 FW_TRIP_FADE_S 內淡出到 0、W 停住。韌體 (2026-12-08 起) 在靜音 ANC_AUTO_RESTART_S (5 秒)
    後自動從 W = 0 重新開始，連續最多 ANC_AUTO_RESTART_MAX (3) 次，之後才等 SW3。run_tach 模擬這個自動重來：喇叭沒有
    完全打開的取樣改呼叫 idle (低通、快平均照常跑；淡出完再過 FW_TRIP_QUIET_S，之二的基準照常更新，韌體 4d)，到時間
    呼叫 restart (韌體 anc_restart)。fw 的三種跑法沒有模擬，判定後一直靜音到模擬結束。
    之二的基準跟著轉速 (q_pre 與 step 的 q，提議的韌體改法，2026-12-11；只有 run_tach 有轉速)：q 是轉速的代理 f0^P，
    基準期間以同樣的平均得 q_ref，ANC 開著時以之二的平均得 q_on (閘門關著時一樣不算)，判定改成 on / q_on 比
    ref / q_ref 大 FW_TRIP_ERR_DB，等於基準照風扇定律跟著轉速縮放。轉速沒變時和原來的判定相同；None = 現在的韌體。
    突發聲閘門 (gate，韌體 ANC_GATE 與 ANC_GATE_W，2026-12-09)：e_band^2 另以 FW_GATE_FAST_TAU 平均 (每個取樣都跑，
    ANC 開始前也是)，比之二的平均大 FW_GATE_DB 時關上，回到門檻下之後再關 FW_GATE_HOLD_S；關著時之二的平均不算這個
    取樣，step 之後 self.gated 為 True，呼叫端這個取樣不更新 W (也不累積漏洩)。連續關到 FW_GATE_MAX_S 就放開，
    等快平均回到門檻下才重新啟用。gate_stats() = (關了幾次、一共幾 ms、最長一次幾 ms)。
    """
    NAMES = {'clip': '之一 截斷', 'err': '之二 帶通內 Err', 'low': '之三 低頻的 y', 'w2': '之四 W 總能量'}

    def step_w2(self, w2):
        """之四：w2 = 這時 W 的 sum w^2。第一次判定時回傳 'w2'，否則 None。"""
        if self.reason is None and w2 > FW_TRIP_W2:
            self.reason = 'w2'
            return self.reason
        return None

    def gate_stats(self):
        """突發聲閘門 (關了幾次、一共幾 ms、最長一次幾 ms、每次關上是 ANC 開始後幾秒)；沒開閘門時 None"""
        if not self.gate:
            return None
        return self.gate_events, 1000.0 * self.gate_n / FW_FS, 1000.0 * self.gate_max / FW_FS, list(self.gate_t)

    def __init__(self, e_band_pre, gate=True, q_pre=None, q_up=False):
        self.a = 1.0 / (FW_TRIP_TAU * FW_FS)
        self.a_on = 1.0 / (FW_TRIP_ERR_TAU * FW_FS)
        a_ref = 1.0 / (FW_TRIP_ERR_REF_TAU * FW_FS)
        self.a_ref = a_ref
        e2 = np.asarray(e_band_pre, dtype=np.float64) ** 2
        self.ref = float(signal.lfilter([a_ref], [1, -(1 - a_ref)], e2)[-1]) if e2.size else 0.0
        self.q_ref = None                       # 之二的基準跟著轉速 (q_pre = ANC 開始前每個取樣的 f0^P)；None = 不跟
        if q_pre is not None:
            qp = np.asarray(q_pre, dtype=np.float64)
            self.q_ref = float(signal.lfilter([a_ref], [1, -(1 - a_ref)], qp)[-1]) if qp.size else 0.0
        self.gate = gate
        self.a_fast = 1.0 / (FW_GATE_FAST_TAU * FW_FS)
        self.fast = float(signal.lfilter([self.a_fast], [1, -(1 - self.a_fast)], e2)[-1]) if e2.size else 0.0
        self.gate_lim = 10 ** (FW_GATE_DB / 10)
        self.hold_n, self.max_n = int(round(FW_GATE_HOLD_S * FW_FS)), int(round(FW_GATE_MAX_S * FW_FS))
        self.g_hold = self.g_len = 0
        self.armed, self.gated = True, False
        self.gate_events = self.gate_n = self.gate_max = 0
        self.n_on, self.gate_t = 0, []          # step 的次數 (= ANC 開始後的取樣數)、每次關上的時間 (秒)
        self.ref_wt = 1.0 - (1.0 - a_ref) ** e2.size
        self.err_lim = 10 ** (FW_TRIP_ERR_DB / 10)
        self.low_lim = 10 ** (FW_TRIP_LOW_DBFS / 10)
        self.low_rows = [tuple(float(c) for c in row)
                         for row in signal.butter(4, FW_TRIP_LOW_HZ, 'low', fs=FW_FS, output='sos')]
        self.low_z = [[0.0, 0.0] for _ in self.low_rows]
        self.clip = self.low = 0.0
        self.on = self.q_on = None
        self.q_up = q_up                        # 只往上縮放：轉速比量基準時低的時候用原來的基準 (= 現在的韌體)
        self.peak, self.peak_n = 0.0, 0         # 之二的量 (比值) 的最大值與那時的 n_on，給 err_peak 印餘裕
        self.reason = None

    def _q_eff(self):
        """之二判定用的轉速代理：q_on；只往上縮放時不低於基準的 q (q_ref / ref_wt)。"""
        return max(self.q_on, self.q_ref / self.ref_wt) if self.q_up and self.ref_wt > 0 else self.q_on

    def err_peak(self):
        """之二的量的最大值 (dB) 與那時是 ANC 開始後幾秒 (n_on 的計時)；之二還沒算過時 (nan, nan)。"""
        if self.peak <= 0:
            return float('nan'), float('nan')
        return 10 * np.log10(self.peak), (self.peak_n - 1) / FW_FS

    def idle(self, e2_band, y_sent, baseline, q=None):
        """喇叭沒有完全打開的一個取樣 (判定後淡出與靜音、重來後淡入；run_tach)：之三的低通與閘門的快平均照常跑，
        baseline = True (判定後淡出完再過 FW_TRIP_QUIET_S，韌體 4d) 時之二的基準也更新 (q_ref 一起)。"""
        s = y_sent
        for (b0, b1, b2, _a0, a1, a2), z in zip(self.low_rows, self.low_z):
            o = b0 * s + z[0]
            z[0] = b1 * s - a1 * o + z[1]
            z[1] = b2 * s - a2 * o
            s = o
        self.fast += self.a_fast * (e2_band - self.fast)
        self.gated = False
        self.n_on += 1                          # 用 idle 的呼叫端：n_on = ANC 開始後的取樣數 (閘門關上的時間要對)
        if baseline:
            self.ref += self.a_ref * (e2_band - self.ref)
            self.ref_wt += self.a_ref * (1.0 - self.ref_wt)
            if self.q_ref is not None:
                self.q_ref += self.a_ref * (q - self.q_ref)

    def restart(self):
        """韌體 anc_restart：判定清掉，之二的平均下一個取樣從基準重新起算，之一、之三的平均歸零 (低通本身延續)，
        閘門重新啟用 (快平均延續)。基準保留，閘門的次數與時間這裡繼續累計 (韌體歸零)。"""
        self.reason = None
        self.on = self.q_on = None
        self.clip = self.low = 0.0
        self.g_hold = self.g_len = 0
        self.armed, self.gated = True, False

    def err_db(self):
        """之二現在的量 (dB)：平均比基準大多少；跟著轉速時是 (on / q_on) 比 (ref / q_ref)。韌體 [ANC TRIP] 印的值。"""
        if self.on is None or self.ref <= 0:
            return float('nan')
        if self.q_ref is None:
            return 10 * np.log10(self.on * self.ref_wt / self.ref)
        return 10 * np.log10(self.on * self.q_ref / (self.ref * self._q_eff()))

    def step(self, clipped, e2_band, y_sent, q=None):
        """一個 ANC 開著的取樣：clipped = 這個 y 被截斷 (不是防飽和縮放)，e2_band = 帶通後 Err 的平方，y_sent = 實際送出
        的 y，q = 這個取樣的轉速代理 (基準跟著轉速時)。第一次判定時回傳原因 ('clip'、'err'、'low')，否則 None；
        判定後只跑低通 (韌體也是)。之後 self.gated = 突發聲閘門關著 (這個取樣不更新 W)。"""
        s = y_sent                              # 之三的低通每個取樣都跑
        for (b0, b1, b2, _a0, a1, a2), z in zip(self.low_rows, self.low_z):
            o = b0 * s + z[0]
            z[0] = b1 * s - a1 * o + z[1]
            z[1] = b2 * s - a2 * o
            s = o
        self.fast += self.a_fast * (e2_band - self.fast)   # 閘門的快平均也每個取樣都跑
        self.gated = False
        self.n_on += 1
        if self.reason is not None:
            return None
        self.clip += self.a * ((1.0 if clipped else 0.0) - self.clip)
        if self.on is None:                     # 之二的平均從基準起算
            self.on = self.ref / self.ref_wt if self.ref_wt > 0 else e2_band
            if self.q_ref is not None:
                self.q_on = self.q_ref / self.ref_wt if self.ref_wt > 0 else q
        if self.gate:                           # 突發聲閘門 (和 anc_fxnlms.c 4b 的順序、計數相同)
            loud = self.fast > self.gate_lim * self.on
            if not self.armed:                  # 到上限放開後，等快平均回到門檻下才重新啟用
                self.armed = not loud
            elif loud or self.g_hold > 0:
                if self.g_len == 0:
                    self.gate_events += 1
                    self.gate_t.append((self.n_on - 1) / FW_FS)
                self.g_hold = self.hold_n if loud else self.g_hold - 1
                self.gated = True
                self.gate_n += 1
                self.g_len += 1
                self.gate_max = max(self.gate_max, self.g_len)
                if self.g_len >= self.max_n:
                    self.armed, self.g_hold, self.g_len = False, 0, 0
            else:
                self.g_len = 0
        if not self.gated:
            self.on += self.a_on * (e2_band - self.on)
            if self.q_ref is not None:
                self.q_on += self.a_on * (q - self.q_on)
        if self.ref_wt > 0.5 and self.ref > 0:  # 之二的量 (比值) 的最大值，只記錄，不影響判定
            r = (self.on * self.ref_wt / self.ref if self.q_ref is None
                 else self.on * self.q_ref / (self.ref * self._q_eff()))
            if r > self.peak:
                self.peak, self.peak_n = r, self.n_on
        if self.clip > FW_TRIP_CLIP:
            self.reason = 'clip'
        elif self.ref_wt > 0.5 and (self.on * self.ref_wt > self.err_lim * self.ref if self.q_ref is None
                                    else self.on * self.q_ref > self.err_lim * self.ref * self._q_eff()):
            self.reason = 'err'
        else:                                   # 之三只在之一、之二沒判定時累計 (4e 在 4b 之後)
            self.low += self.a * (s * s - self.low)
            if self.low > self.low_lim:
                self.reason = 'low'
        return self.reason


def run_fw(x, d, s_hat, s_true, start_n, band=FW_REF_BAND, mu=FW_MU, taps=FW_W_TAPS, leak=FW_LEAK,
           eps=FW_EPSILON, limit=FW_OUTPUT_LIMIT, rescale=True, power='iir', leak_interval=FW_LEAK_INTERVAL,
           f_delta=None, update_band=FW_UPDATE_BAND, guard=True, gate=True, perturb=None, perturb_avg=0.0):
    """
    韌體的 FxNLMS (anc_fxnlms.c 的 ANC_Process_Block)，每個核心取樣的順序相同：y = W * u (u 含這一點) -> 限幅 / 防飽和
    -> e = d + S * y -> 發散保護 -> W -= mu e x' / (taps * Px' + eps)。power='window' 改用最後 taps 點 x'^2 的和
    (FxNLMS.run_fxnlms 的算法，比對用)。

    perturb (擾動法 PI-CFG，arXiv 2611.38537，report repo 對照表第 66 列)：[(n0, n_obs, beta), ...]。從第 n0 點起 W 停住
    (不更新、不漏洩) 2 n_obs 點：前 n_obs 點照常送出 y (狀態 A)，後 n_obs 點送出 beta y (狀態 B)，之後照常更新。
    發散保護照常判定；停住期間 |y| 超過限幅時截斷 (防飽和會改 W)。S 由 perturb_estimate 事後解。
    perturb_avg (秒)：> 0 時停住的不是當下的 W，而是停住前這麼久 W 的平均 (每 FW_LEAK_INTERVAL 點取一次)，擾動結束後
    也從這個平均繼續。2026-12-09：mu 0.01 時各個音的權重約 10 ms 就跟著殘差變 (步長對 x' 總功率正規化，x' 的功率集中在
    音)，當下的 W 只是快照，停住 20 ms 內 f0 少降約 5 dB、6 f0 約 6 dB，兩個狀態間 H 不是定值。

    update_band (韌體 ANC_UPDATE_BAND，2026-12-03 起)：更新用的 e 與 x' 先過同一個參考帶通，Px' 也用帶通後的 x'，
    W 學不到帶通外的頻率；False = 之前的韌體 (e 不濾波)。guard：韌體的四項發散保護 (FwGuards)，判定後 y 淡出、W 停住，
    統計裡記下原因與時間；False = 不保護 (2026-12-03 以前的模擬)。gate：guard 開著時加上突發聲閘門 (韌體 ANC_GATE，
    2026-12-09)，關著的取樣 W 不更新、不累積漏洩，統計的 gate = FwGuards.gate_stats()；False = 2026-12-09 以前的韌體。

    f_delta = F - F̂ (核心取樣，第 0 階乘 y(n-1)，和 feedback_path.h 相同)：回授中和沒扣乾淨、留在參考麥的喇叭聲。
    韌體的參考是 u = 帶通(Ref + F * y - F̂ * y) = 帶通(錄音的 Ref) + (帶通 * f_delta) * y，x' = Ŝ * u，所以留下的部分
    隨 y 改變，要逐點算 (_run_fw_feedback)。None = 回授中和完全，u 與 x' 不受 y 影響，先整段算好。

    Returns:
        tuple: (e, y, 統計 dict：capped、trip = (原因, ANC 開始後幾秒) 或 None、gate)
    """
    N, L, Ls = len(d), taps, len(s_true)
    u = band_filter(x, band)
    xf = signal.fftconvolve(u, s_hat)[:N]
    eband = CausalBand(band) if (update_band or guard) else None
    eb_pre = eband.prime(d[:start_n]) if eband is not None else np.zeros(0)   # ANC 開始前 y = 0，e = d
    gd = FwGuards(eb_pre, gate) if guard else None
    if f_delta is not None:
        if perturb:
            raise ValueError('perturb 不支援回授中和有誤差 (f_delta)')
        return _run_fw_feedback(d, s_hat, s_true, start_n, band, u, xf, f_delta, mu, L, leak, eps, limit, rescale,
                                leak_interval, update_band, eband, gd)
    frz = scl = acc = None
    if perturb:                             # 停住 W 的取樣與 y 的倍數
        frz, scl = np.zeros(N, dtype=bool), np.ones(N)
        for n0, nob, beta in perturb:
            frz[n0:n0 + 2 * nob] = True
            scl[n0 + nob:n0 + 2 * nob] = beta
        if perturb_avg > 0:                 # 停住前 perturb_avg 秒累加 W，停住的第一點換成平均
            acc, n_avg = np.zeros(N, dtype=bool), int(round(perturb_avg * FW_FS))
            for n0, _, _ in perturb:
                acc[max(n0 - n_avg, start_n):n0] = True
            starts = {n0 for n0, _, _ in perturb}
            wsum, wcnt = np.zeros(taps), 0
    if update_band:
        xf = band_filter(xf, band)          # x' 再過同一個帶通 (韌體每個取樣都跑，等待期間也是)
    if power == 'iir':
        pw = signal.lfilter([1 - FW_PWR_ALPHA], [1, -FW_PWR_ALPHA], xf * xf) * L
    else:
        c = np.r_[0.0, np.cumsum(xf * xf)]
        pw = c[1:] - c[np.maximum(np.arange(1, N + 1) - L, 0)]
    gain = mu / (pw + eps)
    up = np.r_[np.zeros(L - 1), u]          # up[n:n+L] = u(n-L+1) ... u(n)
    xfp = np.r_[np.zeros(L - 1), xf]
    yp = np.zeros(N + Ls - 1)               # yp[n:n+Ls] = y(n-Ls+1) ... y(n)
    sr = np.ascontiguousarray(s_true[::-1])
    w = np.zeros(L)                         # 反轉存放，與 up 的順序相同
    e = np.array(d, dtype=np.float64)
    lk, lacc, lc, n_cap = 1.0 - leak, 1.0, 0, 0
    trip, og, fade = None, 1.0, 1.0 / (FW_TRIP_FADE_S * FW_FS)
    daxpy = blas.daxpy
    for n in range(start_n, N):
        if trip is not None and og <= 0.0:  # 判定後淡出完：y = 0，W 停住
            e[n] = d[n] + sr @ yp[n:n + Ls]
            continue
        if acc is not None:
            if acc[n] and n % leak_interval == 0:
                daxpy(w, wsum, a=lacc)
                wcnt += 1
            elif n in starts and wcnt:
                w[:] = wsum / wcnt
                lacc, lc = 1.0, 0
                wsum[:] = 0.0
                wcnt = 0
        yn = w @ up[n:n + L]
        fr = frz is not None and frz[n]
        if fr:
            yn *= scl[n]
        ay = abs(yn)
        clipped = False
        if ay > limit:
            n_cap += 1
            if rescale and trip is None and not fr:   # 防飽和：W 乘上 限幅 / |y|，連同累積的漏洩一起套用 (只在 W 更新時)
                g = limit / ay
                w *= lacc * g
                lacc, lc = 1.0, 0
                yn *= g
            else:
                yn = limit if yn > 0 else -limit
                clipped = True
        if trip is not None:                # 判定後在 FW_TRIP_FADE_S 內淡出
            yn *= og
            og = max(og - fade, 0.0)
        yp[n + Ls - 1] = yn
        en = d[n] + sr @ yp[n:n + Ls]
        e[n] = en
        eu = en
        if eband is not None:
            eb = eband.step(en)
            if update_band:
                eu = eb
            if gd is not None and trip is None and gd.step(clipped, eb * eb, yn):
                trip = (gd.reason, (n - start_n) / FW_FS)
        if (gd is not None and trip is None and (n - start_n) % FW_TRIP_W2_EVERY == 0
                and gd.step_w2(float(w @ w) * lacc * lacc)):
            trip = (gd.reason, (n - start_n) / FW_FS)
        if trip is not None or fr or (gd is not None and gd.gated):
            continue                        # W 從判定的這個取樣起停住 (擾動期間、閘門關著時也停住)
        daxpy(xfp[n:n + L], w, a=-gain[n] * eu)
        lacc *= lk
        lc += 1
        if lc >= leak_interval:
            w *= lacc
            lacc, lc = 1.0, 0
    return e, yp[Ls - 1:], {'capped': n_cap / max(N - start_n, 1), 'trip': trip,
                            'gate': gd.gate_stats() if gd is not None else None,
                            'err_peak': gd.err_peak() if gd is not None else None}


def _run_fw_feedback(d, s_hat, s_true, start_n, band, u0, xf0, f_delta, mu, L, leak, eps, limit, rescale,
                     leak_interval, update_band=False, eband=None, gd=None):
    """run_fw 加上回授中和的誤差：u(n) = u0(n) + sum_k G[k] y(n-1-k)，x'(n) = x'0(n) + sum_k H2[k] y(n-1-k)，
    G = 帶通 * f_delta，H2 = Ŝ * G。x' 的功率照韌體逐點 IIR 平滑 (ANC 開始前 y = 0，用 x'0 先算好)。
    update_band：x' 逐點再過同一個帶通，更新用帶通後的 e (eband)；gd：發散保護 (見 run_fw)。"""
    N, Ls = len(d), len(s_true)
    hb = band_filter(np.r_[1.0, np.zeros(FW_FS // 2 - 1)], band)   # 帶通的脈衝響應 (先算 0.5 s)
    tail = np.cumsum(hb[::-1] ** 2)[::-1]                          # 第 n 點以後剩下的能量
    hb = hb[:max(2048, int(np.argmax(tail < 1e-6 * tail[0])))]     # 截在剩 -60 dB：400-4000 Hz 7 ms，窄帶約 110 ms
    G = np.convolve(hb, f_delta)
    H2 = np.convolve(s_hat, G)
    P = max(Ls, len(G), len(H2))
    Gr, H2r, sr = (np.ascontiguousarray(h[::-1]) for h in (G, H2, s_true))
    LG, LH = len(G), len(H2)
    up = np.r_[np.zeros(L - 1), u0]                         # 開始後逐點覆寫成含回授的 u
    xband = CausalBand(band) if update_band else None       # x' 再過同一個帶通 (等待期間的部分先整段算)
    xf_pre = xband.prime(xf0[:start_n]) if xband is not None else xf0[:start_n]
    xfp = np.r_[np.zeros(L - 1), xf_pre, xf0[start_n:]]     # 開始後逐點覆寫
    yp = np.zeros(N + P)                                     # yp[P + n] = y(n)
    pw = float(signal.lfilter([1 - FW_PWR_ALPHA], [1, -FW_PWR_ALPHA], xf_pre ** 2)[-1]) if start_n else 0.0
    w = np.zeros(L)
    e = np.array(d, dtype=np.float64)
    a1, b1 = FW_PWR_ALPHA, 1 - FW_PWR_ALPHA
    lk, lacc, lc, n_cap = 1.0 - leak, 1.0, 0, 0
    trip, og, fade = None, 1.0, 1.0 / (FW_TRIP_FADE_S * FW_FS)
    daxpy = blas.daxpy
    for n in range(start_n, N):
        q = P + n
        if trip is not None and og <= 0.0:                  # 判定後淡出完：y = 0，W 停住
            e[n] = d[n] + sr @ yp[q - Ls + 1:q + 1]
            continue
        un = u0[n] + Gr @ yp[q - LG:q]
        up[n + L - 1] = un
        xn = xf0[n] + H2r @ yp[q - LH:q]
        if xband is not None:
            xn = xband.step(xn)
        xfp[n + L - 1] = xn
        pw = a1 * pw + b1 * xn * xn
        yn = w @ up[n:n + L]
        ay = abs(yn)
        clipped = False
        if ay > limit:
            n_cap += 1
            if rescale and trip is None:
                g = limit / ay
                w *= lacc * g
                lacc, lc = 1.0, 0
                yn *= g
            else:
                yn = limit if yn > 0 else -limit
                clipped = True
        if trip is not None:
            yn *= og
            og = max(og - fade, 0.0)
        yp[q] = yn
        en = d[n] + sr @ yp[q - Ls + 1:q + 1]
        e[n] = en
        eu = en
        if eband is not None:
            eb = eband.step(en)
            if update_band:
                eu = eb
            if gd is not None and trip is None and gd.step(clipped, eb * eb, yn):
                trip = (gd.reason, (n - start_n) / FW_FS)
        if (gd is not None and trip is None and (n - start_n) % FW_TRIP_W2_EVERY == 0
                and gd.step_w2(float(w @ w) * lacc * lacc)):
            trip = (gd.reason, (n - start_n) / FW_FS)
        if trip is not None or (gd is not None and gd.gated):
            continue
        daxpy(xfp[n:n + L], w, a=-(mu / (pw * L + eps)) * eu)
        lacc *= lk
        lc += 1
        if lc >= leak_interval:
            w *= lacc
            lacc, lc = 1.0, 0
    return e, yp[P:], {'capped': n_cap / max(N - start_n, 1), 'trip': trip,
                       'gate': gd.gate_stats() if gd is not None else None}


class NotchBank:
    """
    k f0 的二階陷波器串接 (k f0 在 [lo, hi] 內的每一階一個)，逐點、時變：set_f0 依當下的 f0 更新係數 (階數改變時新的
    那幾段從 0 開始)。H(z) = (1 - c z^-1 + z^-2) / (1 - r c z^-1 + r^2 z^-2)，c = 2 cos(2 pi k f0 / fs)。r 0.998
    (-3 dB 寬約 30 Hz) 時 6 f0 在 3 Hz 外只少 14 dB，tach 外插的 f0 差一點就漏過去；預設 0.995 (約 76 Hz)，探測雜訊
    每一階少約 2%。
    """

    def __init__(self, lo, hi, r=OSPM_NOTCH_R):
        self.lo, self.hi, self.r = lo, hi, r
        self.ks, self.c, self.z = [], [], []

    def set_f0(self, f0):
        ks = [k for k in range(1, 200) if self.lo <= k * f0 <= self.hi] if f0 > 0 else []
        if ks != self.ks:
            old = dict(zip(self.ks, self.z))
            self.z = [old.get(k, [0.0, 0.0]) for k in ks]
            self.ks = ks
        self.c = [2.0 * np.cos(2 * np.pi * k * f0 / FW_FS) for k in ks]

    def step(self, v):
        r, r2 = self.r, self.r * self.r
        for c, z in zip(self.c, self.z):
            o = v + z[0]                         # b0 = 1 (DF2T)
            z[0] = -c * v + r * c * o + z[1]
            z[1] = v - r2 * o
            v = o
        return v


def run_fw_ospm(x, d, s_hat, s_true, start_n, mode, level_db, band=FW_REF_BAND, mu=FW_MU, taps=FW_W_TAPS,
                leak=FW_LEAK, eps=FW_EPSILON, limit=FW_OUTPUT_LIMIT, rescale=True, leak_interval=FW_LEAK_INTERVAL,
                update_band=FW_UPDATE_BAND, guard=True, gate=True, ospm_mu=OSPM_MU, probe_band=None, track_f=(),
                seed=1, notch_f0=None):
    """
    韌體的 FxNLMS (run_fw，回授中和完全) 加上線上 Ŝ (online secondary-path modeling，Eriksson 的做法)：喇叭另外送出
    帶通的白雜訊 v (探測雜訊)，Ŝ 用 NLMS 學 v 到 Err 的路徑：
        e = d + S * (y + v)，v^ = Ŝ * v，f = e - v^，Ŝ += ospm_mu f v / (Lŝ Pv)
    x' = Ŝ * u 用當下的 Ŝ 逐點算 (韌體也只能這樣，x' 的歷史是用當時的 Ŝ 算的)。W 的更新與發散保護之二用 f (扣掉
    估計的探測聲；韌體要用之二的話也得這樣，否則探測本身就會讓帶通內 Err 超過基準)。發散保護判定後 y 與 v 一起淡出。
      mode 'probe'：v 的 rms 固定為 level_db (dBFS，y 的單位)。
      mode 'scaled'：v 的增益每 OSPM_CTRL_EVERY 點調整，讓探測在 Err 上的估計功率 (v^ 的均方) 維持在帶通內殘差 (f 經
        參考帶通) 的 level_db (例如 -10)：音消掉、殘差變小時探測跟著變小，殘差變大 (例如 S 變了、開始發散) 時探測變大、
        Ŝ 學得快 (Ma & Xiao, TASLP 2017 縮放探測的想法；這裡用帶通內的殘差功率，不另外抽出各個音)。
    probe_band：探測雜訊的頻帶，預設和參考帶通相同 (Ŝ 在帶外沒有激發，維持給的值；W 與 x' 也只用到帶內)。
    notch_f0 (每個核心取樣的 f0，例如 tach 的)：Ŝ 的更新先用 NotchBank 拿掉 f 裡殘留的風扇音，探測雜訊也過同一組陷波器
    (濾波誤差、濾波回歸向量的 NLMS，Ŝ 不偏)；scaled 的殘差功率也用陷波後的。沒有陷波時，Err 上沒消掉的音遠大於
    探測聲，Ŝ 正好在音的頻率學歪 (2026-12-08 測試：6 f0 的相位 5 秒內飄到 +152 度)。Ma & Xiao 2017 用帶通濾波器組
    抽出殘留的音，做的是同一件事。
    track_f：每 OSPM_TRACK_S 秒記下 Ŝ 在這些頻率對真實 S 的相位差，連同帶通內 |Ŝ - S|^2 / |S|^2 與探測的 rms。
    gate：突發聲閘門 (見 run_fw)，用 f 判斷；關著時 W、Ŝ 都不更新，scaled 的探測增益也不調 (韌體沒有線上 Ŝ，照閘門
    「不學突發聲」的用意一起停)。

    Returns:
        tuple: (e, 送出的 y + v, 統計 dict：capped、trip、gate、probe_rms (最後 20 秒 v 的 rms)、track)
    """
    N, L, Ls, Lh = len(d), taps, len(s_true), len(s_hat)
    u = band_filter(x, band)
    P = max(L, Lh)
    up = np.r_[np.zeros(P - 1), u]              # up[n + P - 1] = u(n)
    rng = np.random.default_rng(seed)
    xi = band_filter(rng.standard_normal(N + FW_FS), probe_band or band)[FW_FS:]   # 去掉濾波器起始的 1 秒
    xi /= np.sqrt(np.mean(xi ** 2))
    vp = np.zeros(N + Lh - 1)                   # vp[n + Lh - 1] = v(n)
    yp = np.zeros(N + Ls - 1)                   # yp[n + Ls - 1] = y(n) + v(n)
    sr = np.ascontiguousarray(s_true[::-1])
    hr = np.array(s_hat[::-1], dtype=np.float64)   # Ŝ 反轉存放，與 up、vp 的順序相同 (會更新)
    xband = CausalBand(band) if update_band else None
    eband = CausalBand(band) if (update_band or guard or mode == 'scaled') else None
    xf_pre = signal.fftconvolve(u[:start_n], s_hat)[:start_n]   # 等待期間：x' 用給的 Ŝ 整段算
    if xband is not None:
        xf_pre = xband.prime(xf_pre)
    xfp = np.zeros(N + L - 1)
    xfp[L - 1:L - 1 + start_n] = xf_pre
    pw = float(signal.lfilter([1 - FW_PWR_ALPHA], [1, -FW_PWR_ALPHA], xf_pre ** 2)[-1]) if start_n else 0.0
    eb_pre = eband.prime(d[:start_n]) if eband is not None else np.zeros(0)
    gd = FwGuards(eb_pre, gate) if guard else None
    w = np.zeros(L)
    e = np.array(d, dtype=np.float64)
    ysent = np.zeros(N)
    a1, b1 = FW_PWR_ALPHA, 1 - FW_PWR_ALPHA
    lk, lacc, lc, n_cap = 1.0 - leak, 1.0, 0, 0
    trip, og, fade = None, 1.0, 1.0 / (FW_TRIP_FADE_S * FW_FS)
    g = 10 ** ((level_db if mode == 'probe' else OSPM_START_DB) / 20)
    g_lo, g_hi = (10 ** (v / 20) for v in OSPM_PROBE_DB)
    rho = 10 ** (level_db / 10)
    a_v, a_c = 1.0 / (OSPM_PWR_TAU * FW_FS), 1.0 / (OSPM_CTRL_TAU * FW_FS)
    pv = g * g
    pf = pvh = 0.0
    eps_s = Lh * 10 ** (-90 / 10)              # 探測 -90 dBFS 時的正規化底
    if notch_f0 is not None:                    # Ŝ 的誤差 = 陷波(帶通(f))，回歸向量 = 陷波(帶通(v))，兩邊同樣的濾波
        pbs = ((probe_band or band),) if np.isscalar((probe_band or band)[0]) else (probe_band or band)
        lo_n, hi_n = min(b[0] for b in pbs), max(b[1] for b in pbs)
        ntf, ntv, vband = NotchBank(lo_n, hi_n), NotchBank(lo_n, hi_n), CausalBand(probe_band or band)
        if eband is None:
            eband = CausalBand(band)
            eband.prime(d[:start_n])
        vqp = np.zeros(N + Lh - 1)              # vqp[n + Lh - 1] = 陷波(帶通(v))(n)
    else:
        ntf = ntv = vband = None
        vqp = vp
    every = int(round(OSPM_TRACK_S * FW_FS))
    T = np.fft.rfft(s_true, OSPM_NFFT)
    fgr = np.fft.rfftfreq(OSPM_NFFT, 1 / FW_FS)
    pb = probe_band or band
    inb = np.zeros(len(fgr), dtype=bool)
    for b in ((pb,) if np.isscalar(pb[0]) else pb):     # (lo, hi) 或 parse_band 的多段
        inb |= (fgr >= b[0]) & (fgr <= b[1])
    kf = [int(round(f * OSPM_NFFT / FW_FS)) for f in track_f]
    trk = {'t': [], 'err_db': [], 'ph': [], 'probe_db': []}

    def track(n):
        H = np.fft.rfft(hr[::-1], OSPM_NFFT)
        trk['t'].append((n - start_n) / FW_FS)
        trk['err_db'].append(10 * np.log10(np.sum(np.abs(H[inb] - T[inb]) ** 2) / np.sum(np.abs(T[inb]) ** 2)))
        trk['ph'].append([np.degrees(np.angle(T[k] / H[k])) for k in kf])
        trk['probe_db'].append(20 * np.log10(g + 1e-30))

    track(start_n)
    daxpy = blas.daxpy
    for n in range(start_n, N):
        if trip is not None and og <= 0.0:      # 判定後淡出完：y = v = 0，W、Ŝ 停住
            e[n] = d[n] + sr @ yp[n:n + Ls]
            continue
        q = n + P - 1
        xn = hr @ up[q - Lh + 1:q + 1]
        if xband is not None:
            xn = xband.step(xn)
        xfp[n + L - 1] = xn
        pw = a1 * pw + b1 * xn * xn
        yn = w @ up[q - L + 1:q + 1]
        ay = abs(yn)
        clipped = False
        if ay > limit:
            n_cap += 1
            if rescale and trip is None:
                gg = limit / ay
                w *= lacc * gg
                lacc, lc = 1.0, 0
                yn *= gg
            else:
                yn = limit if yn > 0 else -limit
                clipped = True
        vn = g * xi[n]
        if trip is not None:
            yn *= og
            vn *= og
            og = max(og - fade, 0.0)
        vp[n + Lh - 1] = vn
        yt = yn + vn
        yp[n + Ls - 1] = yt
        ysent[n] = yt
        en = d[n] + sr @ yp[n:n + Ls]
        e[n] = en
        vh = hr @ vp[n:n + Lh]
        fn = en - vh
        eu = fn
        fq = fn                                 # Ŝ 的誤差 (有陷波時是 陷波(帶通(f)))
        if eband is not None:
            eb = eband.step(fn)
            if update_band:
                eu = eb
            if gd is not None and trip is None and gd.step(clipped, eb * eb, yt):
                trip = (gd.reason, (n - start_n) / FW_FS)
            if ntf is not None:
                if (n - start_n) % 48 == 0:     # 每 1 ms 依當下的 f0 更新陷波器
                    ntf.set_f0(notch_f0[n])
                    ntv.set_f0(notch_f0[n])
                fq = ntf.step(eb)
                vqp[n + Lh - 1] = ntv.step(vband.step(vn))
            if mode == 'scaled':
                pf += a_c * ((fq if ntf is not None else eb) ** 2 - pf)
                pvh += a_c * (vh * vh - pvh)
        if (gd is not None and trip is None and (n - start_n) % FW_TRIP_W2_EVERY == 0
                and gd.step_w2(float(w @ w) * lacc * lacc)):
            trip = (gd.reason, (n - start_n) / FW_FS)
        if (n - start_n) % every == 0 and n > start_n:
            track(n)
        if trip is not None or (gd is not None and gd.gated):
            continue
        daxpy(xfp[n:n + L], w, a=-(mu / (pw * L + eps)) * eu)
        lacc *= lk
        lc += 1
        if lc >= leak_interval:
            w *= lacc
            lacc, lc = 1.0, 0
        vq = vqp[n + Lh - 1]
        pv += a_v * (vq * vq - pv)
        daxpy(vqp[n:n + Lh], hr, a=(ospm_mu / (Lh * pv + eps_s)) * fq)
        if mode == 'scaled' and (n - start_n) % OSPM_CTRL_EVERY == 0 and pvh > 0.0 and pf > 0.0:
            g *= min(max((rho * pf / pvh) ** OSPM_CTRL_EXP, 0.8), 1.25)
            g = min(max(g, g_lo), g_hi)
    track(N - 1)
    tail = vp[Lh - 1 + max(start_n, N - 20 * FW_FS):Lh - 1 + N]     # 最後 20 秒的探測雜訊
    return e, ysent, {'capped': n_cap / max(N - start_n, 1), 'trip': trip,
                      'gate': gd.gate_stats() if gd is not None else None,
                      'probe_rms': float(np.sqrt(np.mean(tail ** 2))),
                      'track': {k: np.array(v) for k, v in trk.items()}}


def perturb_estimate(u, y, e, d, phi, f0, events, orders, s_true, s_hat, band, e_ref=None):
    """
    擾動法 (PI-CFG) 的 S 辨識，用 run_fw(perturb=events) 的訊號事後算。W 停住時 Err 對參考 u 的轉移是 H = E/U = P + S G，
    G = Y/U (實際送出的 y 對 u)；狀態 A (W) 與 B (beta W) 各估一次，S = (H_A - H_B) / (G_A - G_B)。論文寫成 W_opt 的
    形式；這裡直接用送出的 y，不需要 W 的頻率響應，截斷也算進去 (e = d + S * y 的符號)。每個狀態開頭 PERT_SETTLE_S 不算。
      各階：u、y、e、d 乘上 exp(-j k phi) (tach 的轉子角度) 與整個狀態長的 Hann 窗後加總 (頻寬約 +/-2/T)，H = E/U、
            G = Y/U；和真實 S、Ŝ 在 k f0 (這次擾動期間 f0 的中位數) 比較。降噪 = 同樣鎖相的 d 對 e 功率比 (dB)；
            給 e_ref (同一段錄音、沒有擾動的 fw) 時另算它在同兩段的降噪 (red_ref)，兩者的差就是 W 停住的代價。
            相干 = 狀態切成 PERT_COH_BLOCKS 段各自鎖相，|sum E U*|^2 / (sum |E|^2 sum |U|^2)。2026-12-09：原本每 20 ms 一段
            (+/-25 Hz) 的 H1 在合成的 d = P * x 也解不準：W 只在音的那一點消得深，+/-25 Hz 內 H 變化很大，兩個狀態的
            頻譜權重不同，P 的部分就消不掉。
      寬頻：論文的式 (7)，每個狀態用 Welch 互頻譜 (PERT_NPERSEG 點、Hann、一半重疊) 解每個頻點的 S，統計 PERT_GAP_HZ
            與帶通內音調之間 (離每個 k f0 超過 PERT_TONE_HW) 的頻點。

    Returns:
        list: 每次擾動一個 dict (n0、obs 秒、beta、f0、orders {k: est、hat (對真實 S 的複數比)、coh、red (A, B)}、bb)
    """
    ns = int(PERT_SETTLE_S * FW_FS)
    NF = 1 << 17
    fg = np.arange(NF // 2 + 1) * FW_FS / NF
    Ht, Hh = np.fft.rfft(s_true, NF), np.fft.rfft(s_hat, NF)
    fb = np.fft.rfftfreq(PERT_NPERSEG, 1 / FW_FS)
    Tb, Hb = interp_c(fb, fg, Ht), interp_c(fb, fg, Hh)
    inb = np.zeros(len(fb), dtype=bool)
    for b in ((band,) if np.isscalar(band[0]) else band):
        inb |= (fb >= b[0]) & (fb <= b[1])
    kw = dict(fs=FW_FS, nperseg=PERT_NPERSEG, noverlap=PERT_NPERSEG // 2)
    out = []
    for n0, nob, beta in events:
        wins = ((n0 + ns, n0 + nob), (n0 + nob + ns, n0 + 2 * nob))
        fm = float(np.median(f0[n0:n0 + 2 * nob]))
        r = {'n0': n0, 'obs': nob / FW_FS, 'beta': beta, 'f0': fm, 'orders': {}, 'bb': {}}
        for k in orders:
            st = []
            for a_, b_ in wins:
                nb = (b_ - a_) // PERT_COH_BLOCKS
                m = nb * PERT_COH_BLOCKS
                z = np.exp(-1j * k * phi[a_:a_ + m])
                hw = np.hanning(m) * z
                U, Y, E, D = (s[a_:a_ + m] @ hw for s in (u, y, e, d))
                Ub, Eb = ((s[a_:a_ + m] * z).reshape(-1, nb).mean(axis=1) for s in (u, e))
                coh = abs(np.sum(Eb * np.conj(Ub))) ** 2 / (np.sum(np.abs(Ub) ** 2) * np.sum(np.abs(Eb) ** 2))
                rr = 20 * np.log10(abs(D) / abs(e_ref[a_:a_ + m] @ hw)) if e_ref is not None else np.nan
                st.append((E / U, Y / U, coh, 20 * np.log10(abs(D) / abs(E)), rr))
            (hA, gA, cA, rA, qA), (hB, gB, cB, rB, qB) = st
            s_t = interp_c(k * fm, fg, Ht)
            r['orders'][k] = {'est': (hA - hB) / (gA - gB) / s_t, 'hat': interp_c(k * fm, fg, Hh) / s_t,
                              'coh': min(cA, cB), 'red': (rA, rB), 'red_ref': (qA, qB)}
        st = []
        for a_, b_ in wins:
            _, puu = signal.welch(u[a_:b_], **kw)
            _, pee = signal.welch(e[a_:b_], **kw)
            _, pue = signal.csd(u[a_:b_], e[a_:b_], **kw)     # scipy：csd(x, y) = conj(X) Y，所以 H = Pxy / Pxx
            _, puy = signal.csd(u[a_:b_], y[a_:b_], **kw)
            st.append((pue / puu, puy / puu, np.abs(pue) ** 2 / (puu * pee)))
        (hA, gA, cA), (hB, gB, cB) = st
        sb = (hA - hB) / (gA - gB)
        tone = np.zeros(len(fb), dtype=bool)
        for k in range(1, int(fb[-1] / fm) + 1):
            tone |= np.abs(fb - k * fm) <= PERT_TONE_HW
        coh = np.minimum(cA, cB)
        for name, sel in (('gap', inb & ~tone & (fb >= PERT_GAP_HZ[0]) & (fb <= PERT_GAP_HZ[1])),
                          ('between', inb & ~tone)):
            pe = np.degrees(np.abs(np.angle(sb[sel] / Tb[sel])))
            ph = np.degrees(np.abs(np.angle(Hb[sel] / Tb[sel])))
            r['bb'][name] = {'n': int(sel.sum()), 'ph': float(np.median(pe)), 'over': 100 * float(np.mean(pe > 90)),
                             'db': float(np.median(np.abs(20 * np.log10(np.abs(sb[sel] / Tb[sel]))))),
                             'hat_ph': float(np.median(ph)), 'hat_over': 100 * float(np.mean(ph > 90)),
                             'coh': float(np.median(coh[sel]))}
        out.append(r)
    return out


def print_perturb(res, trip):
    """perturb_estimate 的結果印成四張表：各階 S 的誤差、相干、降噪 (狀態 A / B)、寬頻"""
    ks = list(res[0]['orders'])

    def c_db_deg(c):
        return f"{20 * np.log10(abs(c)):>+7.1f}/{np.degrees(np.angle(c)):<+5.0f}"

    def head(title):
        print(f"    {title}")
        print("       beta     T  開始(秒)" + ''.join(f"{f'{k} f0':>13}" for k in ks))

    def rows(fmt):
        for r in res:
            print(f"      {r['beta']:5.3f} {r['obs']:5.2f} {r['n0'] / FW_FS:9.1f}"
                  + ''.join(fmt(r['orders'][k]) for k in ks))

    print(f"\n  擾動法辨識 S (PI-CFG；fw perturb：W 停住，狀態 A 送出 W * u、狀態 B 送出 beta W * u，各 T 秒，"
          f"各狀態前 {1000 * PERT_SETTLE_S:g} ms 不算；S = (H_A - H_B) / (G_A - G_B)，H = E/U、G = Y/U)"
          + ('' if trip is None else f"；發散保護判定：{FwGuards.NAMES[trip[0]]}，ANC 開始後 {trip[1]:.2f} 秒"))
    head(f"各階：估計的 S 對真實 S (dB/度，0/0 = 完全準)；f0 {res[0]['f0']:.1f} Hz")
    print("      給的 Ŝ 對真實 S      " + ''.join(c_db_deg(res[0]['orders'][k]['hat']) for k in ks))
    rows(lambda o: c_db_deg(o['est']))
    head(f"各階的相干 (參考 u 對 Err，每個狀態切 {PERT_COH_BLOCKS} 段；狀態 A、B 中較小的)")
    rows(lambda o: f"{o['coh']:>13.3f}")
    head("各階 ANC 關 - 開 (dB，正值 = 變小聲，同樣的鎖相)：狀態 A / 狀態 B")
    rows(lambda o: f"{o['red'][0]:>+7.1f}/{o['red'][1]:<+5.1f}")
    if np.isfinite(res[0]['orders'][ks[0]]['red_ref'][0]):
        head("同兩段時間沒有擾動的 fw (W 一直更新)：狀態 A / 狀態 B 的時段；和上表的差 = W 停住 (與乘上 beta) 的代價")
        rows(lambda o: f"{o['red_ref'][0]:>+7.1f}/{o['red_ref'][1]:<+5.1f}")
    g0, g1 = PERT_GAP_HZ
    print(f"    寬頻 (論文的式 7，{PERT_NPERSEG} 點 = {FW_FS / PERT_NPERSEG:.1f} Hz 一格；離 k f0 超過 {PERT_TONE_HW:g} Hz "
          f"的頻點)：相位誤差的中位數 (度)、超過 90 度的比例、|dB 誤差| 的中位數、相干的中位數")
    for name, label in (('gap', f'{g0:g}-{g1:g} Hz'), ('between', '帶通內音調之間')):
        b = res[0]['bb'][name]
        print(f"      {label} ({b['n']} 格)；給的 Ŝ：相位誤差中位數 {b['hat_ph']:.0f} 度、超過 90 度 {b['hat_over']:.0f}%")
        for r in res:
            b = r['bb'][name]
            print(f"      {r['beta']:5.3f} {r['obs']:5.2f} {r['n0'] / FW_FS:9.1f}    相位 {b['ph']:5.0f} 度、"
                  f"超過 90 度 {b['over']:3.0f}%、|dB| {b['db']:5.1f}、相干 {b['coh']:.2f}")


def s_response(s_hat, floor_db=FLOOR_DB, floor_hz=FLOOR_HZ, band=None):
    """
    Ŝ 的頻率響應 (0.37 Hz 一點，用時線性內插) 與步長正規化的底：floor_hz > 0 時是每個頻率 +/-floor_hz 內最大的 |Ŝ|^2
    再低 floor_db，否則是 band 內最大的 |Ŝ|^2 再低 floor_db。

    Returns:
        tuple: (H, 頻率軸 Hz, 底)
    """
    NF = 1 << 17
    H = np.fft.rfft(s_hat, NF)
    fg = np.arange(len(H)) * FW_FS / NF
    P = np.abs(H) ** 2
    if floor_hz > 0:
        floor = maximum_filter1d(P, 2 * int(floor_hz / fg[1]) + 1, mode='nearest')
    else:
        floor = np.full_like(P, P[(fg >= band[0]) & (fg <= band[1])].max())
    return H, fg, 10 ** (floor_db / 10) * floor


def interp_c(f, fg, H):
    return np.interp(f, fg, H.real) + 1j * np.interp(f, fg, H.imag)


def sensitivity_peak(H, fg, f0, ks, Sk, g, fmax=6000.0):
    """
    轉速固定時，每階一個複數權重的窄頻 FxLMS 等於一個線性回授控制器 (Glover 1977)：
        E = D / (1 - S C)，C(z) = -sum_k g_k / 2 [conj(Ŝ_k) / (z e^{-j w_k} - 1) + Ŝ_k / (z e^{j w_k} - 1)]
    (g_k = 這一階的步長，w_k = 2 pi k f0 / fs)。在 k f0 上 |1/(1 - SC)| = 0 (消掉)；離開各階的地方會放大，
    放大最多的地方就是迴路最接近發散的地方。2026-11-26 對照逐點模擬：預測 +12 dB 以上的設定都發散，6 dB 以下都穩。
    這裡 S 用 Ŝ (沒有模型誤差)。

    Returns:
        tuple: (最大放大 dB, 在哪個頻率 Hz)；只看 20 Hz-fmax、離各階 2 Hz 以外
    """
    sel = (fg > 20) & (fg < fmax)
    z = np.exp(2j * np.pi * fg[sel] / FW_FS)[:, None]
    wk = (2 * np.pi * f0 / FW_FS) * ks[None, :]
    C = -np.sum(g / 2 * (np.conj(Sk) / (z * np.exp(-1j * wk) - 1) + Sk / (z * np.exp(1j * wk) - 1)), axis=1)
    sens = np.abs(1 / (1 - H[sel] * C))
    sens *= np.min(np.abs(fg[sel][:, None] - f0 * ks[None, :]), axis=1) > 2.0
    i = int(np.argmax(sens))
    return 20 * np.log10(sens[i]), float(fg[sel][i])


def step_schedule(H, fg, floor, f0_grid, K, band, mu, max_db):
    """
    每個 f0 (格點) 的步長縮放：各階步長 mu / (|Ŝ_k|^2 + 底) 一起乘上 s (0 < s <= 1)，取 sensitivity_peak 不超過
    max_db 的最大 s。max_db 為 None 時不縮。

    Returns:
        tuple: (s, 縮放後的最大放大 dB, 在哪個頻率 Hz)，各為 f0_grid 長度的陣列
    """
    out = []
    for f in f0_grid:
        ks = K[(K * f >= band[0]) & (K * f <= band[1])]
        if not len(ks):
            out.append((1.0, 0.0, 0.0))
            continue
        Sk = interp_c(ks * f, fg, H)[None, :]
        g = (mu / (np.abs(Sk) ** 2 + np.interp(ks * f, fg, floor)))
        p, fp = sensitivity_peak(H, fg, f, ks, Sk, g)
        s = 1.0
        if max_db is not None and p > max_db:
            lo, hi = 1e-4, 1.0
            for _ in range(16):
                mid = np.sqrt(lo * hi)
                if sensitivity_peak(H, fg, f, ks, Sk, g * mid)[0] > max_db:
                    hi = mid
                else:
                    lo = mid
            s = lo
            p, fp = sensitivity_peak(H, fg, f, ks, Sk, g * s)
        out.append((s, p, fp))
    return tuple(np.array(v) for v in zip(*out))


def run_tach(d, s_hat, s_true, phi, f0, ok, start_n, orders, tau, band, limit=FW_OUTPUT_LIMIT, leak=FW_LEAK,
             rescale=True, table=None, floor_db=FLOOR_DB, floor_hz=FLOOR_HZ, max_db=SENS_MAX_DB, guard=True,
             fw_guard=True, gate=True, guard_band=FW_REF_BAND, restart_s=FW_AUTO_RESTART_S, base_exp=0.0,
             base_up=False):
    """
    tach 參考的窄頻 FxLMS (見檔頭)。table：None = 不存權重；dict(w=, trained=) = 依轉速存權重，會就地更新。

    fw_guard (2026-12-11)：韌體 Tach 版的發散保護 (FwGuards 的之一到之三；之四看 2048 階的 W，Tach 版沒有)，之二與閘門
    看 guard_band (韌體 ANC_REF_BAND，Tach 版也是 400-4000 Hz) 帶通後的 Err。和韌體一樣只在輸出完全打開時累計、
    防飽和、更新；判定後 y 在 FW_TRIP_FADE_S 內淡出、w 停住。gate：突發聲閘門，關著時 w 不更新 (韌體 ANC_GATE_W)。
    restart_s > 0：判定後 (淡出完、FW_TRIP_QUIET_S 後) 靜音這麼多秒再從 w = 0 重來，輸出 FW_SWITCH_FADE_S 淡入，連續
    最多 FW_AUTO_RESTART_MAX 次 (判定時這一輪已經跑了 FW_AUTO_RESTART_GOOD_S 以上就重新算)；靜音期間之二的基準照常
    更新 (韌體 4d)。韌體在除錯器接著時每次判定印 [DIAG] 約 14 秒，核心停住，實際靜音約 20 秒；這裡是沒有除錯器的 5 秒。
    base_exp > 0：之二的基準跟著轉速縮放，x (f0 / 量基準時的 f0)^base_exp (FwGuards 的 q，提議的韌體改法)；
    base_up：只往上縮放 (轉速比量基準時低就用原來的基準)。2026-12-11：11/25 錄音的帶通內 Err 在 100%<->50% 約 f0^5，
    50%<->30% 約 f0^2.3 (低轉速時房間的底噪佔一部分)，同一個次方往下縮放到 30% 會比實際小 5 dB 而判定。
    w 的漏洩只在更新時套用 (韌體 anc_tach_update)；沒有判定、閘門沒關時和 2026-12-10 以前的結果逐位元相同。

    步長：每一階 mu / (|Ŝ(k f0)|^2 + 底) (s_response)，再依轉速乘上 step_schedule 的縮放 s，讓等效迴路的最大放大量
    不超過 max_db。只照 1/|Ŝ|^2 正規化會發散 (2026-11-26 模擬)：落在 Ŝ 凹陷裡的階 (demo1646 的 925 Hz 比 600 Hz 低
    30 dB) 步長被放大，迴路在 Ŝ 大的頻率 (175 Hz 的箱體共振、600 Hz) 增益太高，加上那裡 3-12 ms 的群延遲；
    30%、50% 在 tau 5-10 ms 發散。

    guard：逐階的發散保護。每一階的殘差 (e 在 k f0 的窄頻成分，GUARD_TAU 平均) 比同一時間 ANC 關的 d 大 GUARD_DB
    以上、持續 GUARD_HOLD 秒，就把這一階關掉 (w_k = 0)；轉速在變時不判定，轉速離關掉時的轉速超過 GUARD_RESET 就重新開。
    為什麼要逐階：S 與 Ŝ 在某一階差超過 90 度時那一階會發散，輸出撞到限幅後，防飽和把整組 w 一起縮，所有階都消不好
    (2026-11-26 模擬：11/5 量的坐姿 A 讓 100% 的 4 f0 差 101 度，f0 從 +26 dB 掉到 +12 dB)。判定只能看實際的 Err：
    用 Ŝ 算的指標 (例如 Ŝ w 與殘差的夾角) 在相位差超過 90 度時正好算反。
    模擬直接拿 d 當 ANC 關的準位；韌體沒有 d，要用事先量好的各轉速 ANC 關準位 (例如量 S 時順便量)。

    Returns:
        tuple: (e, y, 統計 dict：capped、schedule = (f0 格點, s, 最大放大 dB, 頻率)、trips = [(階, 秒, f0)]、
               fw_trips = [[原因, ANC 開始後幾秒, 之二的量 dB, 重來的秒數或 None], ...]、gate (FwGuards.gate_stats))
    """
    N, Ls = len(d), len(s_true)
    K = np.asarray(orders, dtype=np.float64)
    mu = 2.0 / (tau * FW_FS)                # w 以 tau 秒的時間常數趨近 -D_k / S(k f0)
    H, fg, floor = s_response(s_hat, floor_db, floor_hz, band)
    lo, hi = np.min(f0[ok]), np.max(f0[ok])
    f0_grid = np.arange(np.floor(lo / 4) * 4, hi + 4, 4.0)
    s_grid, p_grid, fp_grid = step_schedule(H, fg, floor, f0_grid, K, band, mu, max_db)
    yp = np.zeros(N + Ls - 1)
    sr = np.ascontiguousarray(s_true[::-1])
    e = np.array(d, dtype=np.float64)
    w = np.zeros(len(K), dtype=np.complex128)
    lk16 = (1.0 - leak) ** 16
    n_cap = 0
    if table is not None:
        bins = np.round(f0 / TABLE_BIN_HZ).astype(np.int64)
        tw, tt = table['w'], table['trained']
        b_prev = bins[start_n]
        if tt[b_prev]:
            w = tw[b_prev].copy()
    ga = 1.0 / (GUARD_TAU * FW_FS)                       # 逐階保護：殘差與 ANC 關的窄頻平均
    ze, zd = np.zeros(len(K), dtype=np.complex128), np.zeros(len(K), dtype=np.complex128)
    over, off, off_f0 = np.zeros(len(K)), np.zeros(len(K), dtype=bool), np.zeros(len(K))
    lim, hold, lag, trips = 10 ** (GUARD_DB / 10), GUARD_HOLD * FW_FS, int(0.2 * FW_FS), []
    gd = eband = q = None                                # 韌體的發散保護 (fw_guard) 與自動重來
    if fw_guard:
        eband = CausalBand(guard_band)
        if base_exp:
            f0v = np.where(ok, f0, f0[np.argmax(ok)] if ok.any() else BASE_F0_REF)
            q = (f0v / BASE_F0_REF) ** base_exp
        gd = FwGuards(eband.prime(d[:start_n]), gate, q_pre=None if q is None else q[:start_n], q_up=base_up)
    ftrip, og, quiet, sw, restart_at, run0, tries, fw_trips = None, 1.0, 0, 1.0, None, start_n, 0, []
    fade, sw_step = 1.0 / (FW_TRIP_FADE_S * FW_FS), 1.0 / (FW_SWITCH_FADE_S * FW_FS)
    quiet_n, fade_n = int(round(FW_TRIP_QUIET_S * FW_FS)), int(np.ceil(FW_TRIP_FADE_S * FW_FS))
    B = 4800
    for b0 in range(start_n, N, B):
        b1 = min(b0 + B, N)
        m = b1 - b0
        if guard and off.any():                          # 轉速變了：關掉的階重新開 (w_k 從 0 開始)
            off &= np.abs(f0[b0] / np.maximum(off_f0, 1e-9) - 1) <= GUARD_RESET
        fk = f0[b0:b1, None] * K[None, :]
        Sk = interp_c(fk, fg, H)
        act = (fk >= band[0]) & (fk <= band[1]) & ok[b0:b1, None] & ~off[None, :]
        R = np.where(act, np.exp(1j * phi[b0:b1, None] * K[None, :]), 0.0)
        s = np.interp(f0[b0:b1], f0_grid, s_grid)[:, None]
        Rf = np.conj(Sk * R) * (s * mu / (np.abs(Sk) ** 2 + np.interp(fk, fg, floor)))
        for j in range(m):
            n = b0 + j
            if table is not None and bins[n] != b_prev:
                tw[b_prev] = w
                tt[b_prev] = True
                b_prev = bins[n]
                if tt[b_prev]:
                    w = tw[b_prev].copy()
            full = ftrip is None and sw >= 1.0           # 韌體：輸出完全打開 (防飽和、保護累計、更新都只在這時)
            yn = (w @ R[j]).real if (ftrip is None or og > 0.0) else 0.0
            ay = abs(yn)
            clipped = False
            if ay > limit:
                n_cap += 1
                if rescale and full:
                    g = limit / ay
                    w *= g
                    yn *= g
                else:
                    yn = limit if yn > 0 else -limit
                    clipped = True
            if ftrip is not None:                        # 判定後淡出，淡出完再等 FW_TRIP_QUIET_S (韌體 4b 之後)
                yn *= og
                if og > 0.0:
                    og = max(og - fade, 0.0)
                elif quiet < quiet_n:
                    quiet += 1
            if sw < 1.0:                                 # 重來後淡入 (韌體 4c)
                yn *= sw
                sw = min(sw + sw_step, 1.0)
            yp[n + Ls - 1] = yn
            en = d[n] + sr @ yp[n:n + Ls]
            e[n] = en
            learn = full
            if gd is not None:
                eb = eband.step(en)
                qn = None if q is None else q[n]
                if full:
                    if gd.step(clipped, eb * eb, yn, qn):
                        if (n - run0) / FW_FS >= FW_AUTO_RESTART_GOOD_S:
                            tries = 0
                        restart_at = None                # 連續重來到上限後一直靜音 (韌體等 SW3)
                        if restart_s > 0 and tries < FW_AUTO_RESTART_MAX:
                            tries += 1
                            restart_at = n + fade_n + quiet_n + int(round(restart_s * FW_FS))
                        ftrip, og, quiet = gd.reason, 1.0, 0
                        fw_trips.append([gd.reason, (n - start_n) / FW_FS, gd.err_db(), None])
                        learn = False
                    elif gd.gated:
                        learn = False
                else:
                    gd.idle(eb * eb, yn, ftrip is not None and og <= 0.0 and quiet >= quiet_n, qn)
                    if restart_at is not None and n >= restart_at:   # 自動重來 (韌體 anc_restart)
                        w[:] = 0
                        gd.restart()
                        ftrip, og, quiet, sw, restart_at, run0 = None, 1.0, 0, 0.0, None, n
                        fw_trips[-1][3] = (n - start_n) / FW_FS
            if learn:
                w -= en * Rf[j]
                if not (n & 15):
                    w *= lk16
            if guard:
                cr = np.conj(R[j])
                ze += ga * (en * cr - ze)
                zd += ga * (d[n] * cr - zd)
                if not (n % 48):                         # 每 1 ms 判定一次
                    steady = abs(f0[n] / f0[max(n - lag, 0)] - 1) < GUARD_STEADY
                    bad = (np.abs(ze) ** 2 > lim * np.abs(zd) ** 2) & ~off & steady & (R[j] != 0)   # 只判定開著的階
                    over = np.where(bad, over + 48, 0.0)
                    trip = over >= hold
                    if trip.any():
                        w[trip] = 0
                        off |= trip
                        off_f0[trip] = f0[n]
                        over[trip] = 0
                        Rf[j + 1:, trip] = 0
                        R[j + 1:, trip] = 0
                        trips += [(int(K[i]), n / FW_FS, float(f0[n])) for i in np.flatnonzero(trip)]
    if table is not None:
        tw[b_prev] = w
        tt[b_prev] = True
    return e, yp[Ls - 1:], {'capped': n_cap / max(N - start_n, 1),
                            'schedule': (f0_grid, s_grid, p_grid, fp_grid), 'trips': trips,
                            'fw_trips': fw_trips if gd is not None else None,
                            'gate': gd.gate_stats() if gd is not None else None,
                            'err_peak': gd.err_peak() if gd is not None else None}


def a_weight(f):
    """A 加權 (IEC 61672) 的功率增益，與 anc_labtest.py 相同。"""
    fa = np.maximum(f, 1.0)
    ra = (12194 ** 2 * fa ** 4) / ((fa ** 2 + 20.6 ** 2) * np.sqrt((fa ** 2 + 107.7 ** 2) * (fa ** 2 + 737.9 ** 2))
                                  * (fa ** 2 + 12194 ** 2))
    return (ra * 10 ** (2.0 / 20)) ** 2


def psd(s):
    n = int(PSD_SEG * FW_FS)
    return signal.welch(s, fs=FW_FS, window='hann', nperseg=n, noverlap=n // 2, detrend=False)


def critical_band(fc):
    """臨界頻寬 (Hz)，Zwicker 公式 (ECMA-74 的 tone-to-noise ratio 用)，與 anc_labtest.py 相同。"""
    return 25 + 75 * (1 + 1.4 * (fc / 1000) ** 2) ** 0.69


def prominence_limit(fc):
    """ECMA-74：tone-to-noise ratio 到這麼多 dB 就算突出的音。"""
    return 8.0 + 8.33 * np.log10(1000 / fc) if fc < 1000 else 8.0


def tone_to_noise(f, p, fc, f0):
    """音 (fc +/-TONE_HW) 對臨界頻帶內噪音 (去掉所有 k f0 +/-TONE_HW 的平均功率譜 x 頻寬) 的比值 (dB)。"""
    cb = critical_band(fc)
    far = np.abs(f - np.round(f / f0) * f0) > TONE_HW
    noise = float(np.mean(p[(f >= fc - cb / 2) & (f < fc + cb / 2) & far])) * cb
    tone = float(np.sum(p[np.abs(f - fc) <= TONE_HW + 1e-9])) * (f[1] - f[0])
    return 10 * np.log10(tone / noise)


def segment_metrics(d, sims, fs, a, b, f0_seg, t_e, ph_e, orders):
    """一段時間 [a, b) 秒的各項降量 (dB，正值 = 變小聲)。sims = {名稱: e}。f0_seg：這段時間每個核心取樣的 f0。"""
    sl = slice(int(a * fs), int(b * fs))
    blk = int(0.1 * fs)                                                        # 轉速穩不穩看 0.1 秒平均
    f0_blk = f0_seg[:len(f0_seg) // blk * blk].reshape(-1, blk).mean(axis=1)
    lo, hi = np.percentile(f0_blk, [1, 99])
    f0 = float(np.median(f0_seg))
    steady = (hi - lo) / f0 <= STEADY_SPREAD
    f, pd = psd(d[sl])
    df = f[1] - f[0]
    band = lambda p, l, h: float(np.sum(p[(f >= l) & (f < h)]) * df)          # noqa: E731
    wa = a_weight(f)
    centres = 1000 * 2.0 ** (np.arange(-3, 11) / 3)                            # 500 Hz - 10 kHz
    out = {'f0': f0, 'spread': (hi - lo) / f0, 'steady': steady, 'rows': {}}
    if steady:
        # 所有 k f0 (到 20 kHz) +/-TONE_HW 佔 ANC 關的總量與 A 加權總量多少：全部拿掉時總量最多降多少
        near = np.abs(f - np.round(f / f0) * f0) <= TONE_HW
        near &= (f >= 0.5 * f0) & (f < 20000)
        tot = (f >= 60) & (f < 20000)
        out['share'] = (float(np.sum(pd[near & tot]) / np.sum(pd[tot])),
                        float(np.sum((pd * wa)[near & tot]) / np.sum((pd * wa)[tot])))
        out['tnr_off'] = {k: tone_to_noise(f, pd, k * f0, f0) for k in (1, 6)}
    if not steady:
        sel_e = (t_e >= a) & (t_e < b)
        t_c, Ad = tach_lock.order_amplitudes(d, fs, t_e[sel_e], ph_e[sel_e], orders)
    for name, e in sims.items():
        _, pe = psd(e[sl])
        r = {}
        if steady:
            for k in orders:
                r[k] = 10 * np.log10(band(pd, k * f0 - TONE_HW, k * f0 + TONE_HW + 1e-9)
                                     / band(pe, k * f0 - TONE_HW, k * f0 + TONE_HW + 1e-9))
        else:
            _, Ae = tach_lock.order_amplitudes(e, fs, t_e[sel_e], ph_e[sel_e], orders)
            for k in orders:
                r[k] = 10 * np.log10(np.mean(np.abs(Ad[k]) ** 2) / np.mean(np.abs(Ae[k]) ** 2))
        r['total'] = 10 * np.log10(band(pd, 60, 20000) / band(pe, 60, 20000))
        r['A'] = 10 * np.log10(band(pd * wa, 20, 20000) / band(pe * wa, 20, 20000))
        r['400-4000'] = 10 * np.log10(band(pd, 400, 4000) / band(pe, 400, 4000))
        oct3 = [(10 * np.log10(band(pd, c * 2 ** (-1 / 6), c * 2 ** (1 / 6)) / band(pe, c * 2 ** (-1 / 6), c * 2 ** (1 / 6))), c)
                for c in centres]
        r['worst'] = min(oct3)
        if steady:
            r['tnr'] = {k: tone_to_noise(f, pe, k * f0, f0) for k in (1, 6)}
        out['rows'][name] = r
    return out


def line_skirt(d, sims, fs, a, b, t_e, ph_e, ks=(1, 6)):
    """穩態段落：階次頻譜上線 (+/-0.05 Hz) 與裙邊 (0.05-2 Hz) 各降多少 (dB)。"""
    sel = (t_e >= a) & (t_e < b)
    te, pe_ = t_e[sel], ph_e[sel]
    f0 = (len(te) - 1) / (te[-1] - te[0]) / NIDAQ.PULSES_PER_REV
    od, Ud, _ = tach_lock.order_spectrum(d, fs, te, pe_)
    out = {}
    for name, e in sims.items():
        oe, Ue, _ = tach_lock.order_spectrum(e, fs, te, pe_)
        out[name] = {k: (tach_lock.band_dbv(od, Ud, k, 0, 0.05, f0) - tach_lock.band_dbv(oe, Ue, k, 0, 0.05, f0),
                         tach_lock.band_dbv(od, Ud, k, 0.05, 2.0, f0) - tach_lock.band_dbv(oe, Ue, k, 0.05, 2.0, f0))
                     for k in ks}
    return out


def print_segment(name_list, m, orders, ls=None):
    hdr = '  '.join(f'{n:>9}' for n in name_list)
    how = '音調 = k f0 +/-6 Hz (功率譜)' if m['steady'] else '音調 = 階次追蹤 +/-7.5 Hz (轉速在變)'
    print(f"    f0 {m['f0']:.1f} Hz (0.1 秒平均的 1-99 百分位差 {100 * m['spread']:.2f}%)；{how}")
    if 'share' in m:
        s_tot, s_a = m['share']
        print(f"    ANC 關時所有 k f0 +/-{TONE_HW:g} Hz 佔總量 {100 * s_tot:.0f}%、A 加權 {100 * s_a:.0f}%："
              f"音全部拿掉，總量最多降 {-10 * np.log10(1 - s_tot):.1f} dB、A 加權 {-10 * np.log10(1 - s_a):.1f} dB")
    print(f"    {'':>12}  {hdr}")
    for k in orders:
        lab = f'{k} f0' if k > 1 else 'f0'
        lab = f"{lab} {k * m['f0']:.0f}"
        print(f"    {lab:>12}  " + '  '.join(f"{m['rows'][n][k]:+9.1f}" for n in name_list))
    for key, lab in (('total', '總量'), ('A', 'A 加權'), ('400-4000', '400-4000 Hz')):
        print(f"    {lab:>12}  " + '  '.join(f"{m['rows'][n][key]:+9.1f}" for n in name_list))
    print(f"    {'最差 1/3 oct':>12}  " + '  '.join(
        f"{m['rows'][n]['worst'][0]:+5.1f}@{m['rows'][n]['worst'][1] / 1000:.1f}k".rjust(9) for n in name_list))
    if 'tnr_off' in m:
        for k in (1, 6):
            lab = f'{k} f0' if k > 1 else 'f0'
            print(f"    {lab + ' TNR':>12}  " + '  '.join(f"{m['rows'][n]['tnr'][k]:+9.1f}" for n in name_list)
                  + f"   (ANC 關 {m['tnr_off'][k]:+.1f}，突出門檻 {prominence_limit(k * m['f0']):.1f} dB)")
    if ls:
        for k in next(iter(ls.values())):
            lab = f'{k} f0' if k > 1 else 'f0'
            print(f"    {lab + ' 線/裙邊':>12}  " + '  '.join(f"{ls[n][k][0]:+4.0f}/{ls[n][k][1]:+3.0f}".rjust(9)
                                                         for n in name_list))


def plot(fn, d, sims, fs, t_e, ph_e, f0_core, start_s, xlim=None, suffix='_sim'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    SMOOTH = 10                     # 0.05 秒一點 x 10 = 0.5 秒的功率平均，讀得出趨勢
    t_c, Ad = tach_lock.order_amplitudes(d, fs, t_e, ph_e, [1, 6])
    H = int(round(tach_lock.HOP * fs))
    nb = len(d) // H
    sos = signal.butter(4, [60, 20000], 'bandpass', fs=fs, output='sos')
    kern = np.ones(SMOOTH) / SMOOTH

    def smooth_db(pw):
        return 10 * np.log10(np.convolve(pw, kern, 'same') + 1e-30)

    def total(s):
        v = signal.sosfiltfilt(sos, s)[:nb * H].reshape(nb, H)
        return (np.arange(nb) + 0.5) * H / fs, smooth_db(np.mean(v ** 2, axis=1))

    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True,
                             gridspec_kw={'height_ratios': [3, 3, 3, 1.4]})
    series = [('ANC off', d)] + list(sims.items())
    tach_names = [n for n in sims if n.startswith('tach')]
    ospm_names = [n for n in sims if n.startswith('fw ')]
    for name, s in series:
        color = COLORS.get(name) or (OSPM_COLORS[ospm_names.index(name) % len(OSPM_COLORS)] if name in ospm_names
                                     else TACH_COLORS[tach_names.index(name) % len(TACH_COLORS)])
        A = Ad if name == 'ANC off' else tach_lock.order_amplitudes(s, fs, t_e, ph_e, [1, 6])[1]
        for ax, k in zip(axes[:2], (1, 6)):
            ax.plot(t_c, smooth_db(np.abs(A[k]) ** 2 / 2), lw=1.1, color=color, label=name)
        tt, lv = total(s)
        axes[2].plot(tt, lv, lw=1.1, color=color, label=name)
    blk = int(0.1 * fs)
    nf = len(f0_core) // blk
    axes[3].plot((np.arange(nf) + 0.5) * 0.1, f0_core[:nf * blk].reshape(nf, blk).mean(axis=1), lw=1.0, color='0.3')
    axes[0].set_ylabel('Err f0 (dBFS rms)')
    axes[1].set_ylabel('Err 6 f0 (dBFS rms)')
    axes[2].set_ylabel('Err 60 Hz-20 kHz\n(dBFS rms)')
    axes[3].set_ylabel('f0 (Hz, 0.1 s)')
    axes[3].set_xlabel('time in the recording (s)')
    axes[0].set_title(f'{os.path.basename(fn)}: simulated Err, ANC from {start_s:g} s (dashed); '
                      f'tones tracked with the tach, 0.5 s power means', fontsize=10)
    for ax in axes:
        ax.grid(True, color='0.9', lw=0.5)
        ax.axvline(start_s, color='0.5', lw=0.6, ls='--')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, ncol=len(series), fontsize=8, loc='lower left')
    if xlim:
        axes[-1].set_xlim(*xlim)
        for ax, ys in zip(axes, ([l.get_xydata() for l in ax.get_lines()] for ax in axes)):
            vis = np.concatenate([p[(p[:, 0] >= xlim[0]) & (p[:, 0] <= xlim[1]), 1] for p in ys if len(p) > 1])
            vis = vis[np.isfinite(vis)]
            if len(vis):
                pad = 0.05 * (vis.max() - vis.min() + 1e-9)
                ax.set_ylim(vis.min() - pad, vis.max() + pad)
    fig.tight_layout()
    png = os.path.splitext(fn)[0] + suffix + ('.png' if not xlim else f'_{xlim[0]:g}-{xlim[1]:g}s.png')
    fig.savefig(png, dpi=110)
    plt.close(fig)
    return png


def make_claps(d, times, level_db, band, seed=CLAP_SEED):
    """
    --clap：在 times (秒) 各放一下合成拍手 = 白雜訊乘 CLAP_TAU_S 的指數衰減、長 CLAP_LEN_S (每一下的雜訊不同，seed 固定)。
    每一下經參考帶通 (band) 後開頭 CLAP_MEAS_S 的 rms 比沒有 ANC 時 (d) 前 1 秒的帶通內 rms 大 level_db。
    回傳要加到 Err 的訊號 (參考麥要聽到時，呼叫端另外乘上 --clap-ref 加到 x)。
    """
    rng = np.random.default_rng(seed)
    n_c, n_m = int(round(CLAP_LEN_S * FW_FS)), int(round(CLAP_MEAS_S * FW_FS))
    env = np.exp(-np.arange(n_c) / (CLAP_TAU_S * FW_FS))
    db = band_filter(d, band)
    out = np.zeros(len(d))
    for t in times:
        i = int(round(t * FW_FS))
        burst = rng.standard_normal(n_c) * env
        bb = band_filter(np.r_[burst, np.zeros(FW_FS // 10)], band)
        ref = np.sqrt(np.mean(db[max(i - FW_FS, 0):i] ** 2))
        out[i:i + n_c] += burst * ref * 10 ** (level_db / 20) / np.sqrt(np.mean(bb[:n_m] ** 2))
    return out


def print_claps(sims, d, phi, times):
    """
    --clap：每一下拍手前 (CLAP_BEFORE) 與拍手後 CLAP_WIN 各時段，CLAP_ORDERS 各階 ANC 關 (d) 對開 (e) 的 dB (階次鎖相：
    乘 exp(-j k phi)、Hann 窗；正值 = 變小聲)。d 也含拍手，但拍手在 CLAP_LEN_S 內結束，之後的時段只剩風扇音。拍手後
    比拍手前小 = 消得比較差 (閘門停住 W、W 學到拍手，或發散保護判定後 y = 0，這時是 0 附近)。0.1 秒的窗只看線，
    ANC 開著時殘差本身就會起伏幾 dB。
    """
    def lock(e, t0, t1, k):
        i0, i1 = int(round(t0 * FW_FS)), int(round(t1 * FW_FS))
        w = np.hanning(i1 - i0)
        return abs(np.sum(e[i0:i1] * w * np.exp(-1j * k * phi[i0:i1]))) / np.sum(w)

    wins = (CLAP_BEFORE,) + CLAP_WIN
    cols = [(k, a, b) for k in CLAP_ORDERS for a, b in wins]
    print(f"\n  合成拍手 (--clap)：拍手前後各時段 (秒，相對於拍手) 各音調 ANC 關 - 開 (dB，正值 = 變小聲；"
          f"階次鎖相；拍手前 = {CLAP_BEFORE[0]:+g} 到 {CLAP_BEFORE[1]:+g} 秒)")
    print(f"    {'拍手(秒)':>8} {'':>13}"
          + ''.join(f"{('f0' if k == 1 else f'{k} f0') + (' 拍手前' if (a, b) == CLAP_BEFORE else f' {a:g}-{b:g}'):>16}"
                    for k, a, b in cols))
    for t in times:
        for name, e in sims.items():
            vals = [20 * np.log10((lock(d, t + a, t + b, k) + 1e-30) / (lock(e, t + a, t + b, k) + 1e-30))
                    for k, a, b in cols]
            print(f"    {t:8.2f} {name:>13}" + ''.join(f"{v:16.1f}" for v in vals))


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('file', help='有 tach 的 NIDAQ 錄音 (.npz)')
    ap.add_argument('--tau', default='0.02', help='tach 窄頻 FxLMS 的收斂時間常數 (秒)，可給多個，預設 0.02')
    ap.add_argument('--table', action='store_true', help='另跑依轉速存權重 (表先用同一段錄音建立，見檔頭)')
    ap.add_argument('--table-tau', type=float, default=0.02, help='依轉速存權重那次的 tau (秒)，預設 0.02')
    ap.add_argument('--no-fw', action='store_true', help='不跑韌體的 FxNLMS')
    ap.add_argument('--band', default=f'{FW_REF_BAND[0]}-{FW_REF_BAND[1]}',
                    help='韌體的參考帶通 (Hz)，預設 400-4000；多段用 + 連接、@dB 給該段增益，例如 280-330@-15+1780-1880 '
                         '(並聯相加，見 band_filter)')
    ap.add_argument('--fw-mu', type=float, default=FW_MU, help=f'韌體 FxNLMS 的步長，預設 {FW_MU:g} (ANC_MU)')
    ap.add_argument('--no-update-band', action='store_true',
                    help='fw 用 2026-12-03 以前的更新：e 不濾波 (韌體 ANC_UPDATE_BAND 0)')
    ap.add_argument('--no-fw-guard', action='store_true',
                    help='fw 與 tach 都不模擬韌體的發散保護 (判定後淡出、W 停住；fw 2026-12-03、tach 2026-12-11 以前的模擬'
                         '沒有)，也沒有突發聲閘門')
    ap.add_argument('--no-gate', action='store_true',
                    help='fw 與 tach 都不模擬突發聲閘門 (韌體 ANC_GATE 0，2026-12-09 以前)：拍手之類的突發聲照常進之二的平均'
                         '與 W 的更新')
    ap.add_argument('--tach-restart', type=float, default=FW_AUTO_RESTART_S,
                    help=f'tach：韌體保護判定後靜音幾秒自動重來 (韌體 ANC_AUTO_RESTART_S，連續最多 {FW_AUTO_RESTART_MAX} 次)，'
                         f'預設 {FW_AUTO_RESTART_S:g}；0 = 一直靜音。fw 沒有模擬重來')
    ap.add_argument('--base-f0-exp', type=float, default=0.0,
                    help='tach：之二的基準跟著轉速縮放，x (f0 / 量基準時的 f0)^P (提議的韌體改法，見 FwGuards)；'
                         '預設 0 = 現在的韌體。11/25 錄音的帶通內 Err：100%%->50%% 約 f0^5，50%%->30%% 約 f0^2.3')
    ap.add_argument('--base-f0-up', action='store_true',
                    help='tach：--base-f0-exp 只往上縮放 (轉速比量基準時高才放大基準，轉速較低時用原來的基準 = 現在的韌體)')
    ap.add_argument('--tach-band', default='150-4000', help='tach 開哪些階：k f0 在這個範圍內 (Hz)，預設 150-4000')
    ap.add_argument('--orders', default=None, help='tach 只開這些階 (仍要在 --tach-band 內)，例如 1,6；預設全部')
    ap.add_argument('--no-guard', action='store_true', help='tach 不加逐階發散保護 (見 run_tach)')
    ap.add_argument('--floor-db', type=float, default=FLOOR_DB,
                    help=f'tach 步長正規化的底 (dB，相對於 --floor-hz 內最大的 |Ŝ|^2)，預設 {FLOOR_DB:g}')
    ap.add_argument('--floor-hz', type=float, default=FLOOR_HZ,
                    help=f'底取每一階 +/-這麼多 Hz 內的最大 |Ŝ|^2，預設 {FLOOR_HZ:g}；0 = 用 --tach-band 內的最大值')
    ap.add_argument('--max-db', type=float, default=SENS_MAX_DB,
                    help=f'tach 步長依轉速縮放，讓等效迴路預測的最大放大量不超過這個值 (dB)，預設 {SENS_MAX_DB:g}；'
                         f'給負值 = 不縮放')
    ap.add_argument('--s-hat', default=None, help='Ŝ (.bin、.h 或 pathmeas 的 .npz)，預設韌體現在讀的 anc_paths/second_path.bin')
    ap.add_argument('--s-true', default=None, help='真實的 S (.bin、.h 或 .npz)，預設與 Ŝ 相同')
    ap.add_argument('--start', type=float, default=1.0, help='ANC 開始的時間 (秒)，預設 1')
    ap.add_argument('--seconds', type=float, default=None, help='只模擬錄音的前幾秒')
    ap.add_argument('--segments', default=None, help='評估的時間段，例如 20-31,40-90 (秒)；預設 20 秒到結束')
    ap.add_argument('--xlim', default=None, help='另存只畫這段時間的圖，例如 28-40 (秒) -> <錄音名>_sim_28-40s.png')
    ap.add_argument('--save', action='store_true',
                    help='另存 48 kHz 的 d (沒有 ANC) 與每個模擬的 e (float32) 到 <錄音名>_sim_<tag>.npz，'
                         '給韌體 repo 的 tools/anc_labtest.py speed --sim，用和實驗室一樣的方法分析')
    ap.add_argument('--s-delta', default=None,
                    help='真實 S 再加上兩個量測的差 A,B (.npz/.bin/.h)，例如出風口前有人 - 沒人，模擬 S 跟著環境改變')
    ap.add_argument('--tag', default='', help='輸出檔名的標籤：<錄音名>_sim_<tag>.png/.txt (不同條件不互相覆蓋)')
    ap.add_argument('--f-hat', default=None, help='F̂ (.bin、.h 或 .npz)，預設韌體現在讀的 anc_paths/feedback_path.bin')
    ap.add_argument('--f-true', default=None, help='真實的回授路徑 F (.bin、.h 或 .npz)：fw 的回授中和留下 F - F̂')
    ap.add_argument('--f-error', default=None,
                    help='真實的 F = F̂ 乘上 G dB、延遲 T 微秒，例如 0,3 或 0.5,0 (給 G,T)；tach 不用參考麥，不受影響')
    ap.add_argument('--boost', default=None,
                    help='把錄音裡第 k 階 (k f0 +/-15 Hz，f0 用中位數) 放大：k:Err dB[:Ref dB]，可給多個，例如 6:7:7。'
                         '實驗室 Err 上的 6 f0 比 11/25 的錄音大約 7 dB，輸出上限就是被它用掉的。只適用轉速穩定的錄音')
    ap.add_argument('--s-hat-gain', type=float, default=0.0,
                    help='Ŝ 乘上 G dB，例如舊旋鈕 (11/30 以前) 量的 Ŝ 換到新旋鈕：+7.5')
    ap.add_argument('--ospm', default=None,
                    help='另跑韌體 FxNLMS 加線上 Ŝ (run_fw_ospm)，逗號分隔：probe:<dBFS> = 探測雜訊 rms 固定 (y 的單位)，'
                         '後面加 +notch = Ŝ 的更新先用 tach 的 k f0 陷波器拿掉殘留的風扇音，'
                         'scaled:<dB> = 探測在 Err 上維持在帶通內殘差的 <dB>；例如 probe:-30,scaled:-10')
    ap.add_argument('--ospm-mu', type=float, default=OSPM_MU, help=f'線上 Ŝ 的 NLMS 步長，預設 {OSPM_MU:g}')
    ap.add_argument('--no-tach', action='store_true', help='不跑 tach (只比較韌體的做法)')
    ap.add_argument('--perturb', default=None,
                    help='另跑韌體 FxNLMS 加擾動法辨識 S (PI-CFG，fw perturb)：W 停住，送出 W * u 再送出 beta W * u，各 T 秒，'
                         '事後解 S、不改 Ŝ。給 beta，逗號分隔，例如 0.75,0.875,0.95')
    ap.add_argument('--perturb-obs', default='0.25',
                    help='擾動法每個狀態的秒數 T，逗號分隔，和 --perturb 的每個 beta 組合；預設 0.25 (論文的 T_obs)')
    ap.add_argument('--perturb-at', type=float, default=10.0, help='第一次擾動的時間 (錄音的秒數)，預設 10')
    ap.add_argument('--perturb-every', type=float, default=4.0, help='每次擾動相隔的秒數，預設 4')
    ap.add_argument('--perturb-avg', type=float, default=0.0,
                    help='擾動時停住的 W 改用停住前這麼多秒的平均 (秒)；預設 0 = 當下的 W (見 run_fw)')
    ap.add_argument('--clap', default=None,
                    help='在這些時間 (錄音的秒數，逗號分隔) 的 Err 加上合成拍手 (make_claps)，例如 20,30,45；'
                         '看發散保護之二會不會誤判、閘門關多久、音調多久回來 (和 --no-gate 比)')
    ap.add_argument('--clap-db', type=float, default=22.0,
                    help='拍手經參考帶通後開頭 15 ms 的 rms 比沒有 ANC 時前 1 秒的帶通內 Err 大幾 dB；預設 22 '
                         '(約 12/09 實驗室第一下拍手：比 ANC 開著的 Err 大 28 dB)')
    ap.add_argument('--clap-ref', type=float, default=None,
                    help='參考麥也聽到同一個拍手，比 Err 上的大/小幾 dB (同一個波形，不另加延遲)；預設參考麥聽不到')
    a = ap.parse_args()
    if a.ospm and (a.f_true or a.f_error):
        ap.error('--ospm 不能和 --f-true / --f-error 一起用 (線上 Ŝ 假設回授中和完全)')
    if a.perturb and (a.f_true or a.f_error):
        ap.error('--perturb 不能和 --f-true / --f-error 一起用')

    suffix = '_sim' + (f'_{a.tag}' if a.tag else '')
    out_txt = os.path.splitext(a.file)[0] + suffix + '.txt'
    buf = io.StringIO()
    sys.stdout = Tee(sys.__stdout__, buf)
    t_run = time.time()

    z = np.load(a.file)
    fs_rec = float(z['fs'])
    tach = z['tach']
    x = z['x'] / J17_FULL_SCALE_VPEAK
    d = z['d'] / J17_FULL_SCALE_VPEAK
    if a.seconds:
        n = int(a.seconds * fs_rec)
        x, d, tach = x[:n], d[:n], tach[:n]
    t_e, ph_e = tach_lock.rotation_phase(tach, fs_rec)
    g = np.gcd(int(fs_rec), FW_FS)
    x = signal.resample_poly(x, FW_FS // g, int(fs_rec) // g)
    d = signal.resample_poly(d, FW_FS // g, int(fs_rec) // g)
    N = len(d)
    phi, f0, ok = causal_rotor(t_e, ph_e, np.arange(N) / FW_FS)

    s_hat_fn = a.s_hat or (RUNTIME_S if os.path.exists(RUNTIME_S) else HEADER_S)
    s_hat, fs_s, note = load_path(s_hat_fn)
    s_true, note_true = s_hat, '與 Ŝ 相同'
    if a.s_true:
        s_true, fs_t, note_true = load_path(a.s_true)
        if fs_t != FW_FS:
            raise ValueError(f'{a.s_true}: {fs_t} Hz，不是 {FW_FS} Hz 核心')
    if a.s_delta:
        fa, fb = (v.strip() for v in a.s_delta.split(','))
        (ha, fsa, na), (hb, fsb, nb) = load_path(fa), load_path(fb)
        if fsa != FW_FS or fsb != FW_FS:
            raise ValueError(f'--s-delta 要 {FW_FS} Hz 核心的路徑')
        s_true = s_true + ha - hb
        note_true = ('Ŝ' if not a.s_true else note_true) + f' + ({na} - {nb})'
    if a.s_hat_gain:                    # 只改 Ŝ；沒給 --s-true 時真實的 S 仍是檔案裡的值
        s_hat = s_hat * 10 ** (a.s_hat_gain / 20)
        note += f'，乘上 {a.s_hat_gain:+g} dB'
    if fs_s != FW_FS:
        raise ValueError(f'{s_hat_fn}: {fs_s} Hz，不是 {FW_FS} Hz 核心')
    start_n = int(a.start * FW_FS)
    fw_band = parse_band(a.band)
    tach_band = tuple(float(v) for v in a.tach_band.split('-'))
    taus = [] if a.no_tach else [float(v) for v in a.tau.split(',') if v]

    f0_med = float(np.median(f0[ok]))
    boost_txt = []
    if a.boost:
        spread = np.percentile(f0[ok], 99) / np.percentile(f0[ok], 1) - 1
        if spread > 0.01:
            raise ValueError(f'--boost 只適用轉速穩定的錄音：f0 的 1-99 百分位差 {100 * spread:.1f}%')
        for spec in a.boost.split(','):
            v = [float(u) for u in spec.split(':')]
            k, be, br = int(v[0]), v[1], (v[2] if len(v) > 2 else 0.0)
            sos = signal.butter(4, [k * f0_med - 15, k * f0_med + 15], 'bandpass', fs=FW_FS, output='sos')
            d = d + (10 ** (be / 20) - 1) * signal.sosfiltfilt(sos, d)
            x = x + (10 ** (br / 20) - 1) * signal.sosfiltfilt(sos, x)
            boost_txt.append(f"{k} f0 ({k * f0_med:.0f} Hz +/-15) Err {be:+g} dB、Ref {br:+g} dB")
    claps, clap_txt = [], ''
    if a.clap:
        claps = [float(v) for v in a.clap.split(',') if v]
        lo, hi = a.start - CLAP_BEFORE[0], N / FW_FS - CLAP_WIN[-1][1]
        bad = [t for t in claps if not lo <= t <= hi]
        if bad:
            ap.error(f'--clap {bad}：要在 {lo:g}-{hi:.1f} 秒之間 (ANC 開始後 {-CLAP_BEFORE[0]:g} 秒起，'
                     f'錄音結束前 {CLAP_WIN[-1][1]:g} 秒)')
        cl = make_claps(d, claps, a.clap_db, fw_band)
        d = d + cl
        if a.clap_ref is not None:
            x = x + cl * 10 ** (a.clap_ref / 20)
        clap_txt = (f"  合成拍手 (--clap)：{a.clap} 秒，各 {1000 * CLAP_LEN_S:g} ms (白雜訊乘 {1000 * CLAP_TAU_S:g} ms "
                    f"衰減)，帶通內開頭 {1000 * CLAP_MEAS_S:g} ms 比沒有 ANC 時前 1 秒大 {a.clap_db:g} dB；參考麥"
                    + (f"也聽到 ({a.clap_ref:+g} dB)" if a.clap_ref is not None else "聽不到"))
    orders = [k for k in range(1, int(tach_band[1] / (0.98 * f0.min())) + 2)]   # 轉速變動時各階進出頻帶由 act 決定
    if a.orders:
        orders = [int(k) for k in a.orders.split(',')]
    rep = [k for k in REPORT_ORDERS if k * f0_med < 0.45 * FW_FS]
    print(f"{os.path.basename(a.file)}：{N / FW_FS:.1f} 秒，f0 中位數 {f0_med:.2f} Hz (tach 因果外插)，"
          f"板子單位 = J17 電壓 / {J17_FULL_SCALE_VPEAK} V")
    print(f"  Ref 寬頻 {10 * np.log10(np.mean(x ** 2)):.1f} dB、Err {10 * np.log10(np.mean(d ** 2)):.1f} dB (板子單位；"
          f"韌體狀態列 100% 時 Ref 約 -44.4)")
    print(f"  Ŝ：{os.path.relpath(s_hat_fn, os.path.dirname(os.path.abspath(__file__)))} ({note})；S：{note_true}")
    if boost_txt:
        print("  錄音放大 (上面的寬頻準位已含)：" + '；'.join(boost_txt))
    if clap_txt:
        print(clap_txt)
    if not np.array_equal(s_true, s_hat):
        # 兩種做法都用 Ŝ 算梯度：某個頻率 S 與 Ŝ 差超過 90 度，那裡的調整方向就是錯的
        Hs, fgs, _ = s_response(s_hat)
        Ht = np.fft.rfft(s_true, 2 * (len(fgs) - 1))
        ks = [k for k in orders if tach_band[0] <= k * f0_med <= tach_band[1]]
        err = [np.degrees(np.angle(interp_c(k * f0_med, fgs, Ht) / interp_c(k * f0_med, fgs, Hs))) for k in ks]
        inb = np.zeros(len(fgs), dtype=bool)
        for b in fw_band:
            inb |= (fgs >= b[0]) & (fgs <= b[1])
        over = 100 * np.mean(np.abs(np.angle(Ht[inb] / Hs[inb])) > np.pi / 2)
        mag = 10 * np.log10(np.sum(np.abs(Ht[inb] - Hs[inb]) ** 2) / np.sum(np.abs(Hs[inb]) ** 2))
        print(f"  S 與 Ŝ 在各階的相位差 (度，! = 超過 90)：" + ' '.join(
            f"{k}:{v:+.0f}" + ('!' if abs(v) > 90 else '') for k, v in zip(ks, err)))
        print(f"  {a.band} Hz：S - Ŝ 的能量為 Ŝ 的 {mag:+.1f} dB，相位差超過 90 度的頻率佔 {over:.1f}%")
    f_delta = None
    if a.f_true or a.f_error:
        f_hat_fn = a.f_hat or (RUNTIME_F if os.path.exists(RUNTIME_F) else HEADER_F)
        f_hat, fs_f, nf = load_path(f_hat_fn)
        if a.f_true:
            f_true, fs_t, nft = load_path(a.f_true)
            if fs_t != FW_FS:
                raise ValueError(f'{a.f_true}: {fs_t} Hz，不是 {FW_FS} Hz 核心')
        else:
            g_db, t_us = (float(v) for v in a.f_error.split(','))
            NFf = 1 << 16
            Hf = np.fft.rfft(f_hat, NFf)
            ff = np.arange(len(Hf)) * FW_FS / NFf
            f_true = np.fft.irfft(Hf * 10 ** (g_db / 20) * np.exp(-2j * np.pi * ff * t_us * 1e-6), NFf)[:len(f_hat) + 64]
            nft = f'F̂ 乘上 {g_db:+g} dB、延遲 {t_us:+g} 微秒'
        n = max(len(f_true), len(f_hat))
        f_delta = np.pad(f_true, (0, n - len(f_true))) - np.pad(f_hat, (0, n - len(f_hat)))
        NFf = 1 << 17
        Ht, Hh = np.fft.rfft(f_true, NFf), np.fft.rfft(f_hat, NFf)
        ffg = np.arange(len(Ht)) * FW_FS / NFf
        errs = []
        for k in (1, 2, 6):
            r = interp_c(k * f0_med, ffg, Ht) / interp_c(k * f0_med, ffg, Hh)
            errs.append(f"{k} f0 {20 * np.log10(abs(r)):+.2f} dB {np.degrees(np.angle(r)):+.1f} 度 "
                        f"(F - F̂ 為 F̂ 的 {20 * np.log10(abs(r - 1)):+.1f} dB)")
        print(f"  F̂：{os.path.relpath(f_hat_fn, os.path.dirname(os.path.abspath(__file__)))} ({nf})；真實的 F：{nft}")
        print(f"  F 對 F̂：" + '；'.join(errs) + "。fw 的參考多出 (F - F̂) * y，tach 不受影響")
    max_db = a.max_db if a.max_db >= 0 else None
    floor_txt = (f'每一階 +/-{a.floor_hz:g} Hz 內' if a.floor_hz > 0 else '頻帶內') + f'最大 |Ŝ|^2 的 {a.floor_db:g} dB'
    print(f"  ANC 從 {a.start:g} 秒開始；fw = 韌體 FxNLMS (參考帶通 {a.band} Hz，mu {a.fw_mu:g}，"
          + ("e 不濾波 (舊)" if a.no_update_band else "W 只學帶通內") + "，"
          + ("不模擬發散保護" if a.no_fw_guard else
             "四項發散保護" + ("" if a.no_gate else f"與突發聲閘門 ({FW_GATE_DB:g} dB)")
             + ("；ANC 開始前不到 1.4 秒，之二不判定" if a.start < 1.4 else "")) + ")；"
          f"tach = 窄頻 FxLMS，k f0 在 {tach_band[0]:g}-{tach_band[1]:g} Hz 的"
          + (f"第 {a.orders} 階" if a.orders else "階") + f"，步長正規化的底 = {floor_txt}，"
          + (f"步長依轉速縮放到預測最大放大 {max_db:g} dB 以下" if max_db is not None else "步長不縮放"))
    tach_kw = dict(floor_db=a.floor_db, floor_hz=a.floor_hz, max_db=max_db, guard=not a.no_guard,
                   fw_guard=not a.no_fw_guard, gate=not a.no_gate, restart_s=a.tach_restart, base_exp=a.base_f0_exp,
                   base_up=a.base_f0_up)
    print("  tach 逐階發散保護：" + ("關" if a.no_guard else
                                 f"殘差比 ANC 關大 {GUARD_DB:g} dB、持續 {GUARD_HOLD:g} 秒就關掉那一階"))
    print("  tach 的韌體保護：" + ("不模擬" if a.no_fw_guard else
                               f"之一到之三 (Tach 版沒有之四)" + ("" if a.no_gate else "與突發聲閘門")
                               + f"，之二與閘門看 {FW_REF_BAND[0]:g}-{FW_REF_BAND[1]:g} Hz 的 Err；判定後 "
                               + (f"{a.tach_restart:g} 秒自動重來 (連續最多 {FW_AUTO_RESTART_MAX} 次)" if a.tach_restart > 0
                                  else "一直靜音")
                               + ("；之二的基準 x (f0 / 量基準時的 f0)^" + f"{a.base_f0_exp:g}"
                                  + ("，只往上" if a.base_f0_up else "") + " (提議的改法)" if a.base_f0_exp else "")
                               + ("；ANC 開始前不到 1.4 秒，之二不判定" if a.start < 1.4 else "")))

    sims, stats = {}, {}
    if not a.no_fw:
        t0 = time.time()
        e, y, st = run_fw(x, d, s_hat, s_true, start_n, band=fw_band, mu=a.fw_mu, f_delta=f_delta,
                          update_band=not a.no_update_band, guard=not a.no_fw_guard, gate=not a.no_gate)
        sims['fw'], stats['fw'] = e, dict(st, y=y, sec=time.time() - t0)
    if a.ospm and not a.no_fw:
        print(f"  線上 Ŝ：探測雜訊在 {a.band} Hz，Ŝ 的 NLMS 步長 {a.ospm_mu:g}；W 的更新與之二用扣掉估計探測聲的 f")
        f0_notch = np.where(ok, f0, f0_med)
        for spec in a.ospm.split(','):
            mode, _, lv = spec.strip().partition(':')
            lv, notch = (lv[:-len('+notch')], True) if lv.endswith('+notch') else (lv, False)
            if mode not in ('probe', 'scaled') or not lv:
                ap.error(f'--ospm {spec}：要 probe:<dBFS> 或 scaled:<dB>，可加 +notch')
            t0 = time.time()
            name = f'fw {mode}{float(lv):+g}dB' + (' notch' if notch else '')
            e, y, st = run_fw_ospm(x, d, s_hat, s_true, start_n, mode, float(lv), band=fw_band, mu=a.fw_mu,
                                   update_band=not a.no_update_band, guard=not a.no_fw_guard, gate=not a.no_gate,
                                   ospm_mu=a.ospm_mu,
                                   track_f=(f0_med, 6 * f0_med), notch_f0=f0_notch if notch else None)
            sims[name], stats[name] = e, dict(st, y=y, sec=time.time() - t0)
    pert = None
    if a.perturb:
        betas = [float(v) for v in a.perturb.split(',') if v]
        obs = [float(v) for v in a.perturb_obs.split(',') if v]
        if min(obs) - PERT_SETTLE_S < PERT_NPERSEG / FW_FS:
            ap.error(f'--perturb-obs 至少要 {PERT_SETTLE_S + PERT_NPERSEG / FW_FS:.3f} 秒 (寬頻的一段 + 開頭不算的時間)')
        if 2 * max(obs) + a.perturb_avg >= a.perturb_every:
            ap.error('--perturb-every 要大於 2 倍的 --perturb-obs 加 --perturb-avg')
        ev = [(int(round((a.perturb_at + i * a.perturb_every) * FW_FS)), int(round(T * FW_FS)), b)
              for i, (T, b) in enumerate((T, b) for T in obs for b in betas)]
        if ev[0][0] <= start_n or ev[-1][0] + 2 * ev[-1][1] > N:
            ap.error(f'擾動排在 {ev[0][0] / FW_FS:g}-{(ev[-1][0] + 2 * ev[-1][1]) / FW_FS:g} 秒，要在 ANC 開始後、'
                     f'錄音結束 ({N / FW_FS:.1f} 秒) 前')
        print(f"  擾動法：beta {a.perturb}、T {a.perturb_obs} 秒的每個組合，從 {a.perturb_at:g} 秒起每 "
              f"{a.perturb_every:g} 秒一次 (共 {len(ev)} 次)；停住的 W = "
              + (f"停住前 {a.perturb_avg:g} 秒的平均" if a.perturb_avg > 0 else "當下的 W"))
        t0 = time.time()
        e, y, st = run_fw(x, d, s_hat, s_true, start_n, band=fw_band, mu=a.fw_mu,
                          update_band=not a.no_update_band, guard=not a.no_fw_guard, gate=not a.no_gate, perturb=ev,
                          perturb_avg=a.perturb_avg)
        sims['fw perturb'], stats['fw perturb'] = e, dict(st, y=y, sec=time.time() - t0)
        hi = max(b[1] for b in fw_band)
        ks = [k for k in range(1, int(hi / f0_med) + 1) if any(b[0] <= k * f0_med <= b[1] for b in fw_band)]
        pert = (perturb_estimate(band_filter(x, fw_band), y, e, d, phi, f0, ev, ks, s_true, s_hat, fw_band,
                                 e_ref=sims.get('fw')), st['trip'])
    for tau in taus:
        t0 = time.time()
        name = f'tach {1000 * tau:g}ms'
        e, y, st = run_tach(d, s_hat, s_true, phi, f0, ok, start_n, orders, tau, tach_band, **tach_kw)
        sims[name], stats[name] = e, dict(st, y=y, sec=time.time() - t0)
    if a.table:
        t0 = time.time()
        nb = int(np.max(np.round(f0 / TABLE_BIN_HZ))) + 2
        table = {'w': np.zeros((nb, len(orders)), dtype=np.complex128), 'trained': np.zeros(nb, dtype=bool)}
        for _ in range(2):              # 第一遍建表，第二遍評估
            e, y, st = run_tach(d, s_hat, s_true, phi, f0, ok, start_n, orders, a.table_tau, tach_band,
                                table=table, **tach_kw)
        sims['table'], stats['table'] = e, dict(st, y=y, sec=time.time() - t0, bins=int(table['trained'].sum()))

    print('\n  輸出 (穩態 = 最後 20 秒)：')
    for name, st in stats.items():
        y = st['y']
        ys = y[max(start_n, N - 20 * FW_FS):]
        extra = f"，表 {st['bins']} 格" if 'bins' in st else ''
        if 'schedule' in st:
            fgd, sg, pg, fpg = st['schedule']
            i = int(np.argmin(sg))
            extra += (f"；步長縮放 x{sg.min():.2f}-{sg.max():.2f} (最小在 f0 {fgd[i]:.0f} Hz)，"
                      f"預測最大放大 {pg.max():+.1f} dB (@ {fpg[int(np.argmax(pg))]:.0f} Hz)")
        if 'trip' in st and not a.no_fw_guard:
            extra += ('；發散保護沒有判定' if st['trip'] is None else
                      f"；發散保護判定：{FwGuards.NAMES[st['trip'][0]]}，ANC 開始後 {st['trip'][1]:.2f} 秒 (之後 y = 0)")
        if st.get('gate'):
            gn, gms, gmax, gt = st['gate']
            extra += (f"；閘門關 {gn} 次、共 {gms:.0f} ms (最長 {gmax:.0f} ms；ANC 開始後 "
                      + '、'.join(f"{t:.2f}" for t in gt[:6]) + (' 等' if gn > 6 else '') + " 秒)"
                      if gn else '；閘門沒有關')
        if 'trips' in st and not a.no_guard:
            extra += '；保護關掉：' + ('、'.join(f"{k} f0 ({t:.2f} 秒，f0 {f:.0f} Hz)" for k, t, f in st['trips'][:8])
                                    + (f" 等 {len(st['trips'])} 次" if len(st['trips']) > 8 else '')
                                    if st['trips'] else '沒有')
        if st.get('err_peak') is not None and not np.isnan(st['err_peak'][0]):
            extra += f"；之二最高 {st['err_peak'][0]:+.1f} dB (ANC 開始後 {st['err_peak'][1]:.2f} 秒，門檻 {FW_TRIP_ERR_DB:+g})"
        if st.get('fw_trips') is not None:
            ft = st['fw_trips']
            extra += ('；韌體保護沒有判定' if not ft else '；韌體保護判定 (ANC 開始後秒數)：' + '、'.join(
                f"{FwGuards.NAMES[r]} {t:.2f}" + (f" ({db:+.1f} dB)" if r == 'err' else '')
                + (f" -> {tr:.2f} 重來" if tr is not None else " -> 一直靜音") for r, t, db, tr in ft[:6])
                + (f" 等 {len(ft)} 次" if len(ft) > 6 else ''))
        if 'probe_rms' in st:
            extra += f"；最後 20 秒的探測雜訊 rms {20 * np.log10(st['probe_rms'] + 1e-30):.1f} dBFS (y 含探測)"
        print(f"    {name:>11}: y rms {np.sqrt(np.mean(ys ** 2)):.3f}、峰值 {np.max(np.abs(ys)):.3f}，到限幅的取樣 "
              f"{100 * st['capped']:.2f}%，模擬 {st['sec']:.0f} 秒{extra}")
    if pert:
        print_perturb(*pert)
    if claps:
        print_claps(sims, d, phi, claps)
    trk_names = [n for n in stats if 'track' in stats[n]]
    if trk_names:
        marks = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0]
        print(f"\n  線上 Ŝ 對真實 S (ANC 開始後的秒數)：誤差 = {a.band} Hz 內 |Ŝ - S|^2 / |S|^2 (dB)，"
              f"相位 = S 對 Ŝ 在 f0 {f0_med:.0f} Hz / 6 f0 {6 * f0_med:.0f} Hz (度)，探測 = rms (dBFS)")
        for n_ in trk_names:
            tr = stats[n_]['track']
            idx = [int(np.argmin(np.abs(tr['t'] - m))) for m in marks if m <= tr['t'][-1]] + [len(tr['t']) - 1]
            print(f"    {n_}")
            print("      秒     " + ''.join(f"{tr['t'][i]:>13.1f}" for i in idx))
            print("      誤差   " + ''.join(f"{tr['err_db'][i]:>13.1f}" for i in idx))
            print("      相位   " + ''.join(f"{tr['ph'][i][0]:>+6.0f}/{tr['ph'][i][1]:<+6.0f}" for i in idx))
            print("      探測   " + ''.join(f"{tr['probe_db'][i]:>13.1f}" for i in idx))

    if a.segments:
        segs = [tuple(float(v) for v in s.split('-')) for s in a.segments.split(',') if s]
    else:
        segs = [(20.0, N / FW_FS)]
    names = list(sims)
    for s0, s1 in segs:
        s1 = min(s1, N / FW_FS)
        sel = (np.arange(N) >= s0 * FW_FS) & (np.arange(N) < s1 * FW_FS) & ok
        m = segment_metrics(d, sims, FW_FS, s0, s1, f0[sel], t_e, ph_e, rep)
        # 線 (+/-0.05 Hz) 至少要有兩格：階次頻譜的解析度 = 1 / 段落秒數，所以段落要 20 秒以上
        ls = line_skirt(d, sims, FW_FS, s0, s1, t_e, ph_e) if m['steady'] and s1 - s0 >= 20 else None
        print(f"\n  {s0:g}-{s1:g} 秒，ANC 關 - 開 (dB，正值 = 變小聲)：")
        print_segment(names, m, rep, ls)

    pngs = [plot(a.file, d, sims, FW_FS, t_e, ph_e, f0, a.start, suffix=suffix)]
    if a.xlim:
        pngs.append(plot(a.file, d, sims, FW_FS, t_e, ph_e, f0, a.start, tuple(float(v) for v in a.xlim.split('-')),
                          suffix))
    if a.save:
        out_npz = os.path.splitext(a.file)[0] + suffix + '.npz'
        np.savez(out_npz, fs=FW_FS, start=a.start, d=d.astype(np.float32),
                 **{'e_' + k.replace(' ', '_'): v.astype(np.float32) for k, v in sims.items()})
        print(f"\n  訊號：{out_npz} (d 與 " + '、'.join('e_' + k.replace(' ', '_') for k in sims) + ')')
    print(f"\n  圖：{'、'.join(pngs)}\n  表：{out_txt}\n  (共 {time.time() - t_run:.0f} 秒)")
    sys.stdout = sys.__stdout__
    with open(out_txt, 'w', encoding='utf-8') as fo:
        fo.write(buf.getvalue())


if __name__ == '__main__':
    main()
