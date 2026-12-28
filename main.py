import sys
from PyQt5 import QtWidgets
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QPixmap
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from ai_models import BoDieuKhienML, DuBaoLSTM
from api_data import ApiWorker, du_lieu_mau, gui_lenh_firebase, gui_thong_so_firebase
from device_control import Ui_MainWindow


class BieuDo(FigureCanvas):
    def __init__(self, tieu_de, mau, don_vi):
        self.fig = Figure(figsize=(4.8, 1.8), dpi=90, facecolor="#F0F0F0")
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.tieu_de = tieu_de
        self.mau = mau
        self.don_vi = don_vi
        self.du_bao_cuoi = []

    def ve(self, nhan_x, gia_tri, du_bao=None):
        self.ax.clear()
        self.ax.set_facecolor("white")
        self.du_bao_cuoi = list(du_bao) if du_bao else []
        x = list(range(len(nhan_x)))
        self.ax.plot(x, gia_tri, color=self.mau, marker="o", linewidth=1.9, markersize=3.5, label="Thực tế")

        nhan_tong = list(nhan_x)
        tat_ca = list(gia_tri)
        if self.du_bao_cuoi:
            x_db = [len(nhan_x) - 1] + list(range(len(nhan_x), len(nhan_x) + len(self.du_bao_cuoi)))
            y_db = [gia_tri[-1]] + self.du_bao_cuoi
            self.ax.plot(
                x_db, y_db, color="#555555", linestyle="--",
                marker="o", markerfacecolor="white", linewidth=1.6, markersize=3.5, label="LSTM"
            )
            nhan_tong += [f"+{i}h" for i in range(1, len(self.du_bao_cuoi) + 1)]
            tat_ca += self.du_bao_cuoi

        ymin, ymax = min(tat_ca), max(tat_ca)
        pad = (ymax - ymin) * 0.16 if ymax > ymin else 1.0
        lo = max(0, ymin - pad) if ymin >= 0 else ymin - pad
        self.ax.set_ylim(lo, ymax + pad)

        self.ax.set_title(f"{self.tieu_de} ({self.don_vi})", fontsize=9.5, fontweight="bold", color="#000000", loc="left", pad=8)
        self.ax.grid(True, linestyle="--", alpha=0.45)
        self.ax.tick_params(axis="both", labelsize=7.5, colors="#222222")

        x_tong = list(range(len(nhan_tong)))
        buoc = max(1, len(nhan_tong) // 5)
        vi_tri = x_tong[::buoc]
        if x_tong[-1] not in vi_tri:
            vi_tri.append(x_tong[-1])
        self.ax.set_xticks(vi_tri)
        self.ax.set_xticklabels([nhan_tong[i] for i in vi_tri])

        self.ax.legend(fontsize=7.2, loc="lower right", bbox_to_anchor=(1.0, 1.01), frameon=False, ncol=2)
        self.fig.subplots_adjust(left=0.11, right=0.97, top=0.78, bottom=0.22)
        self.draw()


class MainApp(QtWidgets.QMainWindow):
    def __init__(self, start_api=True):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        # Khởi tạo mô hình ML và LSTM chạy ngầm
        self.ml = BoDieuKhienML()
        self.lstm = DuBaoLSTM()
        self.thu_cong = set()
        self.trang_thai = {}
        self.worker = None

        self.thiet_bi = {
            "dev1": (self.ui.lbl_icon_1, self.ui.btn_on_1, self.ui.btn_off_1, "lamp_on.png", "lamp_off.png"),
            "dev2": (self.ui.lbl_icon_2, self.ui.btn_on_2, self.ui.btn_off_2, "fan_on.png", "fan_off.png"),
            "dev3": (self.ui.lbl_icon_3, self.ui.btn_on_3, self.ui.btn_off_3, "ac_on.png", "ac_off.png"),
            "dev4": (self.ui.lbl_icon_4, self.ui.btn_on_4, self.ui.btn_off_4, "pump_on.png", "pump_off.png"),
        }

        for ma_tb, info in self.thiet_bi.items():
            btn_on, btn_off = info[1], info[2]
            btn_on.clicked.connect(lambda _c=False, m=ma_tb: self.bam_tay(m, True))
            btn_off.clicked.connect(lambda _c=False, m=ma_tb: self.bam_tay(m, False))
            self.dat_trang_thai(ma_tb, False, dong_bo=False)

        # Gắn 3 biểu đồ matplotlib
        self.bd_temp = self.gan_bieu_do(self.ui.chart_temp, self.ui.lbl_ph_temp, "Nhiệt độ", "#D95F02", "°C")
        self.bd_humid = self.gan_bieu_do(self.ui.chart_humid, self.ui.lbl_ph_humid, "Độ ẩm", "#1F77B4", "%")
        self.bd_light = self.gan_bieu_do(self.ui.chart_light, self.ui.lbl_ph_light, "Ánh sáng", "#2CA02C", "lx")

        # Hiển thị dữ liệu ban đầu để app không bị trống lúc chờ API
        self.cap_nhat_giao_dien(du_lieu_mau(), dong_bo=False)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tai_api)
        if start_api:
            self.timer.start(300000)  # Tự lấy lại dữ liệu mỗi 5 phút
            self.tai_api()

    def gan_bieu_do(self, khung, placeholder, tieu_de, mau, don_vi):
        placeholder.hide()
        bd = BieuDo(tieu_de, mau, don_vi)
        layout = khung.layout()
        if layout is None:
            layout = QtWidgets.QVBoxLayout(khung)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
        layout.addWidget(bd)
        return bd

    def dat_trang_thai(self, ma_tb, dang_bat, dong_bo=True):
        icon_lbl, btn_on, btn_off, anh_on, anh_off = self.thiet_bi[ma_tb]
        self.trang_thai[ma_tb] = dang_bat

        ten_anh = anh_on if dang_bat else anh_off
        icon_lbl.setStyleSheet(f"image: url(:/myimage/image/{ten_anh});")
        btn_on.setChecked(dang_bat)
        btn_off.setChecked(not dang_bat)

        if dong_bo:
            gui_lenh_firebase(ma_tb, dang_bat)

    def bam_tay(self, ma_tb, dang_bat):
        # Ưu tiên lựa chọn tay của người dùng, ML không tự ghi đè thiết bị này
        self.thu_cong.add(ma_tb)
        self.dat_trang_thai(ma_tb, dang_bat)

    def tai_api(self):
        if self.worker is not None and self.worker.isRunning():
            return
        self.worker = ApiWorker(self)
        self.worker.du_lieu_xong.connect(self.cap_nhat_giao_dien)
        self.worker.bi_loi.connect(lambda err: print("Lỗi API:", err))
        self.worker.start()

    def cap_nhat_giao_dien(self, data, dong_bo=True):
        labels = data["labels"]
        temp, humid, light = data["temp"], data["humid"], data["light"]
        self.gio_hien_tai = data.get("gio_cap_nhat", "--:--")

        du_bao = self.lstm.du_bao(data, buoc=3)

        t_now, h_now, l_now = temp[-1], humid[-1], light[-1]
        if dong_bo:
            gui_thong_so_firebase(t_now, h_now, l_now, du_bao, self.gio_hien_tai)

        self.ui.lbl_temp_val.setText(f"{t_now:.1f} °C")
        self.ui.lbl_temp_sub.setText(f"Min {min(temp):.1f} | Max {max(temp):.1f}\nDự báo (+1h): {du_bao['temp'][0]:.1f} °C")

        self.ui.lbl_humid_val.setText(f"{h_now:.1f} %")
        self.ui.lbl_humid_sub.setText(f"Min {min(humid):.1f} | Max {max(humid):.1f}\nDự báo (+1h): {du_bao['humid'][0]:.1f} %")

        self.ui.lbl_light_val.setText(f"{l_now:.0f} lx")
        self.ui.lbl_light_sub.setText(f"Min {min(light):.0f} | Max {max(light):.0f}\nDự báo (+1h): {du_bao['light'][0]:.0f} lx")

        self.bd_temp.ve(labels, temp, du_bao["temp"])
        self.bd_humid.ve(labels, humid, du_bao["humid"])
        self.bd_light.ve(labels, light, du_bao["light"])

        # ML tự bật/tắt những thiết bị chưa bị bấm tay
        goi_y = self.ml.du_doan(t_now, h_now, l_now)
        for ma_tb, st in goi_y.items():
            if ma_tb not in self.thu_cong:
                self.dat_trang_thai(ma_tb, st, dong_bo=dong_bo)

    def doi_logo(self, duong_dan_anh):
        src = QPixmap(str(duong_dan_anh))
        if src.isNull():
            return False
        w = max(1, self.ui.lbl_logo.width() - 6)
        h = max(1, self.ui.lbl_logo.height() - 6)
        scaled = src.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.ui.lbl_logo.setText("")
        self.ui.lbl_logo.setAlignment(Qt.AlignCenter)
        self.ui.lbl_logo.setPixmap(scaled)
        return True


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = MainApp(start_api=True)
    window.show()
    sys.exit(app.exec_())
