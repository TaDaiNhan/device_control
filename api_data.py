import json
import threading
import urllib.request
from datetime import datetime
from PyQt5.QtCore import QThread, pyqtSignal

# Điền URL Firebase Realtime Database nếu muốn đồng bộ với mạch ESP32 thật
FIREBASE_URL = "https://giao-7dd7d-default-rtdb.asia-southeast1.firebasedatabase.app/"

OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=10.8231&longitude=106.6297"
    "&hourly=temperature_2m,relative_humidity_2m,shortwave_radiation"
    "&current=temperature_2m,relative_humidity_2m,shortwave_radiation"
    "&timezone=Asia%2FHo_Chi_Minh&past_days=1&forecast_days=1"
)


def _patch_firebase(nhanh, payload, chay_ngam=True):
    if not FIREBASE_URL.strip():
        return False
    url = FIREBASE_URL.strip().rstrip("/") + f"/{nhanh.strip('/')}.json"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="PATCH", headers={"Content-Type": "application/json"}
    )

    def _gui():
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return 200 <= resp.status < 300
        except Exception as e:
            print(f"Lỗi Firebase ({nhanh}):", e)
            return False

    if chay_ngam:
        threading.Thread(target=_gui, daemon=True).start()
        return True
    return _gui()


def gui_lenh_firebase(ma_tb, dang_bat, chay_ngam=True):
    return _patch_firebase("devices", {ma_tb: bool(dang_bat)}, chay_ngam=chay_ngam)


def gui_thong_so_firebase(temp, humid, light, du_bao=None, gio_cap_nhat="", chay_ngam=True):
    payload = {
        "nhiet_do": round(float(temp), 1),
        "do_am": round(float(humid), 1),
        "anh_sang": round(float(light)),
        "gio_cap_nhat": gio_cap_nhat or datetime.now().strftime("%H:%M:%S"),
    }
    if du_bao:
        payload["du_bao_1h"] = {
            "nhiet_do": round(float(du_bao["temp"][0]), 1),
            "do_am": round(float(du_bao["humid"][0]), 1),
            "anh_sang": round(float(du_bao["light"][0])),
        }
    return _patch_firebase("sensors", payload, chay_ngam=chay_ngam)


def lay_du_lieu_api(so_moc=12):
    req = urllib.request.Request(OPEN_METEO_URL, headers={"User-Agent": "PyQt5-IoT"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    hourly = data["hourly"]
    times = hourly["time"]
    current = data.get("current", {})
    cur_time = current.get("time", "")

    end_idx = len(times)
    if cur_time:
        for i, t in enumerate(times):
            if t.startswith(cur_time[:13]):
                end_idx = i + 1
                break
    start_idx = max(0, end_idx - so_moc)

    labels = [t[11:16] for t in times[start_idx:end_idx]]
    temp = [round(float(v), 1) for v in hourly["temperature_2m"][start_idx:end_idx]]
    humid = [round(float(v), 1) for v in hourly["relative_humidity_2m"][start_idx:end_idx]]
    light = [
        round(max(20, min(1200, float(v) * 1.4 + 40)))
        for v in hourly["shortwave_radiation"][start_idx:end_idx]
    ]

    if temp and "temperature_2m" in current:
        temp[-1] = round(float(current["temperature_2m"]), 1)
    if humid and "relative_humidity_2m" in current:
        humid[-1] = round(float(current["relative_humidity_2m"]), 1)
    if light and "shortwave_radiation" in current:
        light[-1] = round(max(20, min(1200, float(current["shortwave_radiation"]) * 1.4 + 40)))

    return {
        "labels": labels,
        "temp": temp,
        "humid": humid,
        "light": light,
        "gio_cap_nhat": datetime.now().strftime("%H:%M:%S"),
    }


def du_lieu_mau():
    return {
        "labels": [
            "01:00", "02:00", "03:00", "04:00", "05:00", "06:00",
            "07:00", "08:00", "09:00", "10:00", "11:00", "12:00",
        ],
        "temp": [27.4, 27.1, 26.9, 26.8, 26.7, 27.2, 28.1, 29.3, 30.6, 31.7, 32.4, 32.8],
        "humid": [76.0, 77.0, 78.0, 79.0, 79.0, 76.0, 71.0, 66.0, 61.0, 57.0, 54.0, 52.0],
        "light": [40, 40, 40, 40, 45, 110, 290, 480, 640, 760, 820, 860],
        "gio_cap_nhat": datetime.now().strftime("%H:%M:%S"),
    }


class ApiWorker(QThread):
    du_lieu_xong = pyqtSignal(dict)
    bi_loi = pyqtSignal(str)

    def run(self):
        try:
            self.du_lieu_xong.emit(lay_du_lieu_api())
        except Exception as e:
            self.bi_loi.emit(str(e))
