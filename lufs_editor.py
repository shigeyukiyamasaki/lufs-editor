#!/usr/bin/env python3
"""
LUFS Editor - PyQtGraph版
高速なオートメーション編集機能付きLUFSアナライザー
"""

import sys
import os
import time
import subprocess
import tempfile
import json
import hashlib
import numpy as np
from scipy import signal
from scipy.interpolate import interp1d, PchipInterpolator

import librosa
import soundfile as sf
import pyloudnorm as pyln
import sounddevice as sd

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QSlider, QComboBox,
                             QGroupBox, QSplitter, QFrame, QRadioButton, QButtonGroup)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
import pyqtgraph as pg


class LUFSEditor(QMainWindow):
    def __init__(self, filepath):
        super().__init__()
        self.filepath = os.path.abspath(filepath)
        self.setWindowTitle(f"LUFS Editor - {os.path.basename(filepath)}")
        self.setGeometry(50, 50, 2000, 950)

        # 音声データ
        self.y = None
        self.y_stereo = None
        self.sr = None
        self.duration = 0
        self.lufs = 0

        # 再生状態
        self.is_playing = False
        self.current_position = 0.0
        self.play_start_time = 0
        self.play_start_position = 0
        self.stream = None  # sounddevice stream
        self.play_position_samples = 0  # サンプル単位の再生位置
        self.apply_eq = False  # EQ適用フラグ
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_playback)

        # 帯域定義（6バンド）
        self.bands = [
            ('Sub', None, 80),
            ('Bass', 80, 250),
            ('LowMid', 250, 800),
            ('Mid', 800, 2500),
            ('HiMid', 2500, 6000),
            ('High', 6000, None),
        ]
        self.band_colors = ['#FF6B6B', '#FF9F43', '#FFE66D', '#4ECDC4', '#54A0FF', '#A06CD5']

        # ソロ/ミュート状態（12バンド個別）
        self.solo_states = {}  # {key: bool}  key = mid_BandName or side_BandName
        self.mute_states = {}  # {key: bool}
        for prefix in ['mid_', 'side_']:
            for band_name, _, _ in self.bands:
                key = f'{prefix}{band_name}'
                self.solo_states[key] = False
                self.mute_states[key] = False

        # オートメーション
        self.automation_points = {}  # {key: [(time, offset), ...]}
        self.active_key = 'mid_High'
        self.dragging_idx = None

        # スライダー値
        self.slider_values = {}

        # アウトプットゲイン
        self.output_gain_db = 0.0

        # 設定ファイルパス（~/Library/Application Support/LUFSEditor/）
        self.settings_dir = os.path.expanduser('~/Library/Application Support/LUFSEditor')
        os.makedirs(self.settings_dir, exist_ok=True)
        # ファイル名をハッシュ化して設定ファイル名にする
        file_hash = hashlib.md5(self.filepath.encode()).hexdigest()[:12]
        base_name = os.path.basename(self.filepath)
        self.settings_file = os.path.join(self.settings_dir, f'{base_name}_{file_hash}.json')

        # 一時ファイル
        self.temp_file = None

        # フィルタ係数（リアルタイム処理用）
        self.filter_coeffs = {}
        self.filter_states = {}  # フィルタ状態（連続処理用）

        # 音声読み込み
        self.load_audio()

        # フィルタ係数を事前計算
        self.init_filters()

        # UI構築
        self.setup_ui()

    def load_audio(self):
        """音声ファイルを読み込み"""
        print(f"Loading: {self.filepath}")

        # ステレオで読み込み
        self.y_stereo, self.sr = librosa.load(self.filepath, sr=None, mono=False)

        if self.y_stereo.ndim == 2:
            self.y_stereo_for_lufs = self.y_stereo.T
            self.y = np.mean(self.y_stereo, axis=0)
            left = self.y_stereo[0]
            right = self.y_stereo[1]
            self.y_mid = (left + right) / 2
            self.y_side = (left - right) / 2
        else:
            self.y_stereo_for_lufs = self.y_stereo
            self.y = self.y_stereo
            self.y_mid = self.y
            self.y_side = np.zeros_like(self.y)

        self.duration = len(self.y) / self.sr

        # LUFS計算
        meter = pyln.Meter(self.sr)
        self.lufs = meter.integrated_loudness(self.y_stereo_for_lufs)

        # Short-term LUFS
        self.short_term_lufs = []
        self.short_term_times = []
        window_size = int(3.0 * self.sr)
        hop_size = int(0.1 * self.sr)

        for i in range(0, len(self.y) - window_size, hop_size):
            if self.y_stereo_for_lufs.ndim == 2:
                chunk = self.y_stereo_for_lufs[i:i + window_size, :]
            else:
                chunk = self.y_stereo_for_lufs[i:i + window_size]
            lufs_val = meter.integrated_loudness(chunk)
            self.short_term_lufs.append(lufs_val)
            self.short_term_times.append(i / self.sr + 1.5)

        # 帯域別分析
        self.analyze_bands()

        # オートメーション初期化
        self.init_automation()

        print(f"Loaded: {self.duration:.1f}s, LUFS: {self.lufs:.1f}")

    def analyze_bands(self):
        """帯域別K-weighted RMS分析"""
        self.band_times = []
        self.band_data_mid = {}
        self.band_data_side = {}

        window_size = int(0.4 * self.sr)
        hop_size = int(0.1 * self.sr)

        for band_name, low_freq, high_freq in self.bands:
            # バンドパスフィルタ
            nyquist = self.sr / 2
            if low_freq is None:
                b, a = signal.butter(4, high_freq / nyquist, btype='low')
            elif high_freq is None:
                b, a = signal.butter(4, low_freq / nyquist, btype='high')
            else:
                b, a = signal.butter(4, [low_freq / nyquist, high_freq / nyquist], btype='band')

            # Mid
            filtered_mid = signal.filtfilt(b, a, self.y_mid)
            self.band_data_mid[band_name] = self.calc_rms(filtered_mid, window_size, hop_size)

            # Side
            filtered_side = signal.filtfilt(b, a, self.y_side)
            self.band_data_side[band_name] = self.calc_rms(filtered_side, window_size, hop_size)

            # 時間軸
            if not self.band_times:
                for i in range(0, len(filtered_mid) - window_size, hop_size):
                    self.band_times.append(i / self.sr + 0.2)

    def calc_rms(self, audio, window_size, hop_size):
        """RMS計算"""
        rms_values = []
        for i in range(0, len(audio) - window_size, hop_size):
            chunk = audio[i:i + window_size]
            rms = np.sqrt(np.mean(chunk ** 2))
            rms_db = 20 * np.log10(max(rms, 1e-10))
            rms_values.append(rms_db)
        return np.array(rms_values)

    def init_automation(self):
        """オートメーション初期化"""
        max_points = 400
        interval = max(0.1, self.duration / max_points)
        num_points = int(self.duration / interval) + 1

        for prefix in ['mid_', 'side_']:
            for band_name, _, _ in self.bands:
                key = f'{prefix}{band_name}'
                points = [(i * interval, 0) for i in range(num_points)]
                if points[-1][0] < self.duration:
                    points.append((self.duration, 0))
                self.automation_points[key] = points
                self.slider_values[key] = 0

    def init_filters(self):
        """フィルタ係数を事前計算（SOS形式で高速化）"""
        nyquist = self.sr / 2
        for band_name, low_freq, high_freq in self.bands:
            if low_freq is None:
                sos = signal.butter(4, high_freq / nyquist, btype='low', output='sos')
            elif high_freq is None:
                sos = signal.butter(4, low_freq / nyquist, btype='high', output='sos')
            else:
                sos = signal.butter(4, [low_freq / nyquist, high_freq / nyquist], btype='band', output='sos')
            self.filter_coeffs[band_name] = sos

    def reset_filter_states(self):
        """フィルタ状態をリセット"""
        for band_name in [b[0] for b in self.bands]:
            sos = self.filter_coeffs[band_name]
            # Mid用とSide用それぞれの状態
            self.filter_states[f'mid_{band_name}'] = signal.sosfilt_zi(sos)
            self.filter_states[f'side_{band_name}'] = signal.sosfilt_zi(sos)

    def setup_ui(self):
        """UI構築"""
        # ダークテーマ
        pg.setConfigOption('background', '#1a1a2e')
        pg.setConfigOption('foreground', 'w')

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(5)

        # 上部: グラフ + 右側にコントロール
        top_row = QWidget()
        top_row_layout = QHBoxLayout(top_row)
        top_row_layout.setContentsMargins(0, 0, 0, 0)

        # 左側: 波形とLUFS
        top_graphs = QWidget()
        top_graphs_layout = QVBoxLayout(top_graphs)
        top_graphs_layout.setSpacing(3)
        top_graphs_layout.setContentsMargins(0, 0, 0, 0)

        # 波形グラフ
        self.waveform_plot = pg.PlotWidget()
        self.waveform_plot.setTitle('<span style="font-size: 12pt; font-weight: bold;">Waveform</span>')
        self.waveform_plot.plotItem.titleLabel.anchor = (0, 0)
        self.waveform_plot.setMaximumHeight(120)
        times = np.linspace(0, self.duration, len(self.y))
        self.waveform_plot.plot(times, self.y, pen=pg.mkPen('#2196F3', width=1))
        self.waveform_plot.setXRange(0, self.duration)
        self.waveform_plot.setLabel('left', 'Amp')
        self.playback_line_wave = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen('r', width=2))
        self.waveform_plot.addItem(self.playback_line_wave)
        self.waveform_plot.scene().sigMouseClicked.connect(self.on_waveform_click)
        top_graphs_layout.addWidget(self.waveform_plot)

        # LUFSグラフ
        self.lufs_plot = pg.PlotWidget()
        self.lufs_plot.setTitle(f'<span style="font-size: 12pt; font-weight: bold;">LUFS</span>')
        self.lufs_plot.plotItem.titleLabel.anchor = (0, 0)
        self.lufs_plot.setMaximumHeight(240)
        self.lufs_plot.plot(self.short_term_times, self.short_term_lufs, pen=pg.mkPen('#4CAF50', width=2), name='Original')
        self.lufs_plot.addLine(y=self.lufs, pen=pg.mkPen('orange', width=1, style=Qt.PenStyle.DashLine))
        self.lufs_plot.addLine(y=-14, pen=pg.mkPen('#00FFFF', width=2, style=Qt.PenStyle.DotLine))
        # 処理後のLUFSカーブ用
        self.processed_lufs_curve = self.lufs_plot.plot([], [], pen=pg.mkPen('#FF9800', width=2), name='Processed')
        self.lufs_plot.setXRange(0, self.duration)
        self.lufs_plot.setLabel('left', 'LUFS')
        self.playback_line_lufs = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen('r', width=2))
        self.lufs_plot.addItem(self.playback_line_lufs)
        top_graphs_layout.addWidget(self.lufs_plot)

        top_row_layout.addWidget(top_graphs, stretch=1)

        # 右側: 再生コントロールとLUFS情報
        top_ctrl = QWidget()
        top_ctrl.setFixedWidth(300)
        top_ctrl_layout = QVBoxLayout(top_ctrl)
        top_ctrl_layout.setContentsMargins(10, 0, 0, 0)

        self.play_btn = QPushButton("▶ Play")
        self.play_btn.setStyleSheet("font-size: 16px; padding: 8px;")
        self.play_btn.clicked.connect(self.toggle_play)
        top_ctrl_layout.addWidget(self.play_btn)

        # A/B切り替え
        ab_layout = QHBoxLayout()
        self.ab_btn_a = QPushButton("A")
        self.ab_btn_b = QPushButton("B")
        self.ab_btn_a.setCheckable(True)
        self.ab_btn_b.setCheckable(True)
        self.ab_btn_a.setStyleSheet("font-size: 14px; padding: 6px; font-weight: bold;")
        self.ab_btn_b.setStyleSheet("font-size: 14px; padding: 6px; font-weight: bold;")
        self.ab_btn_a.clicked.connect(lambda: self.set_ab_mode('A'))
        self.ab_btn_b.clicked.connect(lambda: self.set_ab_mode('B'))
        self.ab_btn_b.setChecked(True)  # デフォルトはB（処理後）
        self.ab_mode = 'B'
        ab_layout.addWidget(self.ab_btn_a)
        ab_layout.addWidget(self.ab_btn_b)
        top_ctrl_layout.addLayout(ab_layout)

        ab_hint = QLabel("/ キーで切替")
        ab_hint.setStyleSheet("color: #666; font-size: 11px;")
        ab_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top_ctrl_layout.addWidget(ab_hint)

        # -14 LUFS正規化再生ボタン
        self.norm_btn = QPushButton("-14 LUFS")
        self.norm_btn.setCheckable(True)
        self.norm_btn.setStyleSheet("font-size: 13px; padding: 5px;")
        self.norm_btn.clicked.connect(self.toggle_normalize)
        top_ctrl_layout.addWidget(self.norm_btn)
        self.normalize_gain = 0.0  # 正規化用ゲイン

        self.time_label = QLabel("0:00 / 0:00")
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.time_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        top_ctrl_layout.addWidget(self.time_label)

        top_ctrl_layout.addSpacing(10)

        self.original_lufs_label = QLabel(f"Original: {self.lufs:.1f} LUFS")
        self.original_lufs_label.setStyleSheet("color: #4CAF50; font-weight: bold; font-size: 14px;")
        top_ctrl_layout.addWidget(self.original_lufs_label)

        self.processed_lufs_label = QLabel("")
        self.processed_lufs_label.setStyleSheet("color: #FF9800; font-size: 14px;")
        top_ctrl_layout.addWidget(self.processed_lufs_label)

        self.diff_label = QLabel("")
        self.diff_label.setStyleSheet("font-size: 14px;")
        top_ctrl_layout.addWidget(self.diff_label)

        top_ctrl_layout.addSpacing(10)

        self.calc_lufs_btn = QPushButton("Calc LUFS")
        self.calc_lufs_btn.setStyleSheet("font-size: 14px; padding: 6px;")
        self.calc_lufs_btn.clicked.connect(self.calculate_processed_lufs)
        top_ctrl_layout.addWidget(self.calc_lufs_btn)

        self.reset_btn = QPushButton("Reset All")
        self.reset_btn.setStyleSheet("font-size: 14px; padding: 6px;")
        self.reset_btn.clicked.connect(self.reset_all)
        top_ctrl_layout.addWidget(self.reset_btn)

        self.export_btn = QPushButton("Export")
        self.export_btn.setStyleSheet("font-size: 14px; padding: 6px;")
        self.export_btn.clicked.connect(self.export_audio)
        top_ctrl_layout.addWidget(self.export_btn)

        top_ctrl_layout.addSpacing(15)

        # アウトプットゲイン
        output_label = QLabel("Output Gain")
        output_label.setStyleSheet("font-weight: bold; color: #888; font-size: 14px;")
        top_ctrl_layout.addWidget(output_label)

        output_h = QHBoxLayout()
        self.output_slider = QSlider(Qt.Orientation.Horizontal)
        self.output_slider.setRange(-120, 60)  # -12dB to +6dB
        self.output_slider.setValue(0)
        self.output_slider.valueChanged.connect(self.on_output_gain_change)
        output_h.addWidget(self.output_slider)
        self.output_label = QLabel("0.0")
        self.output_label.setFixedWidth(40)
        self.output_label.setStyleSheet("font-size: 14px;")
        output_h.addWidget(self.output_label)
        top_ctrl_layout.addLayout(output_h)

        top_ctrl_layout.addStretch()
        top_row_layout.addWidget(top_ctrl)

        main_layout.addWidget(top_row)

        # Mid行: グラフ + コントロール
        mid_row = QWidget()
        mid_row_layout = QHBoxLayout(mid_row)
        mid_row_layout.setContentsMargins(0, 0, 0, 0)

        self.mid_plot = pg.PlotWidget()
        self.mid_plot.setTitle('<span style="font-size: 12pt; font-weight: bold;">Mid (Center)</span>')
        self.mid_plot.plotItem.titleLabel.anchor = (0, 0)
        for (band_name, _, _), color in zip(self.bands, self.band_colors):
            self.mid_plot.plot(self.band_times, self.band_data_mid[band_name],
                              pen=pg.mkPen(color, width=1), name=band_name)
        self.mid_plot.setXRange(0, self.duration)
        self.mid_plot.setLabel('left', 'dB')
        self.mid_plot.addLegend(offset=(10, 10))
        self.playback_line_mid = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen('r', width=2))
        self.mid_plot.addItem(self.playback_line_mid)
        self.mid_plot.setMenuEnabled(False)
        mid_vb = self.mid_plot.getViewBox()
        mid_vb.setMouseMode(pg.ViewBox.PanMode)
        mid_row_layout.addWidget(self.mid_plot, stretch=1)

        # Midコントロール（バンドセレクトとスライダーを横に並べる）
        mid_ctrl = QWidget()
        mid_ctrl.setFixedWidth(300)
        mid_ctrl_layout = QVBoxLayout(mid_ctrl)
        mid_ctrl_layout.setContentsMargins(10, 0, 0, 0)
        mid_ctrl_layout.setSpacing(6)

        self.band_button_group = QButtonGroup(self)
        self.band_radios = {}
        self.sliders = {}
        self.automation_curve = None
        self.automation_scatter = None

        mid_label = QLabel("Mid")
        mid_label.setStyleSheet("font-weight: bold; color: #888; font-size: 15px;")
        mid_ctrl_layout.addWidget(mid_label)

        self.solo_btns = {}
        self.mute_btns = {}

        for (band_name, _, _), color in zip(reversed(self.bands), reversed(self.band_colors)):
            key = f"mid_{band_name}"
            h = QHBoxLayout()
            h.setSpacing(5)

            # Solo button
            solo_btn = QPushButton("S")
            solo_btn.setCheckable(True)
            solo_btn.setFixedSize(26, 26)
            solo_btn.setStyleSheet("font-size: 12px; padding: 0px;")
            solo_btn.clicked.connect(lambda checked, k=key: self.toggle_solo(k))
            self.solo_btns[key] = solo_btn
            h.addWidget(solo_btn)

            # Mute button
            mute_btn = QPushButton("M")
            mute_btn.setCheckable(True)
            mute_btn.setFixedSize(26, 26)
            mute_btn.setStyleSheet("font-size: 12px; padding: 0px;")
            mute_btn.clicked.connect(lambda checked, k=key: self.toggle_mute(k))
            self.mute_btns[key] = mute_btn
            h.addWidget(mute_btn)

            radio = QRadioButton(band_name)
            radio.setStyleSheet(f"color: {color}; font-size: 14px;")
            radio.setFixedWidth(75)
            self.band_radios[key] = radio
            self.band_button_group.addButton(radio)
            radio.toggled.connect(lambda checked, k=key: self.on_radio_changed(k, checked))
            h.addWidget(radio)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(-120, 60)
            slider.setValue(0)
            slider.valueChanged.connect(lambda v, k=key: self.on_slider_change(k, v))
            self.sliders[key] = slider
            h.addWidget(slider)
            val_lbl = QLabel("0")
            val_lbl.setFixedWidth(35)
            val_lbl.setStyleSheet("font-size: 13px;")
            setattr(self, f"label_{key}", val_lbl)
            h.addWidget(val_lbl)
            mid_ctrl_layout.addLayout(h)

        mid_ctrl_layout.addStretch()
        mid_row_layout.addWidget(mid_ctrl)
        main_layout.addWidget(mid_row, stretch=1)

        # Side行: グラフ + コントロール
        side_row = QWidget()
        side_row_layout = QHBoxLayout(side_row)
        side_row_layout.setContentsMargins(0, 0, 0, 0)

        self.side_plot = pg.PlotWidget()
        self.side_plot.setTitle('<span style="font-size: 12pt; font-weight: bold;">Side (Stereo)</span>')
        self.side_plot.plotItem.titleLabel.anchor = (0, 0)
        for (band_name, _, _), color in zip(self.bands, self.band_colors):
            self.side_plot.plot(self.band_times, self.band_data_side[band_name],
                               pen=pg.mkPen(color, width=1), name=band_name)
        self.side_plot.setXRange(0, self.duration)
        self.side_plot.setLabel('left', 'dB')
        self.side_plot.addLegend(offset=(10, 10))
        self.playback_line_side = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen('r', width=2))
        self.side_plot.addItem(self.playback_line_side)
        self.side_plot.setMenuEnabled(False)
        side_vb = self.side_plot.getViewBox()
        side_vb.setMouseMode(pg.ViewBox.PanMode)
        side_row_layout.addWidget(self.side_plot, stretch=1)

        # Sideコントロール（バンドセレクトとスライダーを横に並べる）
        side_ctrl = QWidget()
        side_ctrl.setFixedWidth(300)
        side_ctrl_layout = QVBoxLayout(side_ctrl)
        side_ctrl_layout.setContentsMargins(10, 0, 0, 0)
        side_ctrl_layout.setSpacing(6)

        side_label = QLabel("Side")
        side_label.setStyleSheet("font-weight: bold; color: #888; font-size: 15px;")
        side_ctrl_layout.addWidget(side_label)

        for (band_name, _, _), color in zip(reversed(self.bands), reversed(self.band_colors)):
            key = f"side_{band_name}"
            h = QHBoxLayout()
            h.setSpacing(5)

            # Solo button
            solo_btn = QPushButton("S")
            solo_btn.setCheckable(True)
            solo_btn.setFixedSize(26, 26)
            solo_btn.setStyleSheet("font-size: 12px; padding: 0px;")
            solo_btn.clicked.connect(lambda checked, k=key: self.toggle_solo(k))
            self.solo_btns[key] = solo_btn
            h.addWidget(solo_btn)

            # Mute button
            mute_btn = QPushButton("M")
            mute_btn.setCheckable(True)
            mute_btn.setFixedSize(26, 26)
            mute_btn.setStyleSheet("font-size: 12px; padding: 0px;")
            mute_btn.clicked.connect(lambda checked, k=key: self.toggle_mute(k))
            self.mute_btns[key] = mute_btn
            h.addWidget(mute_btn)

            radio = QRadioButton(band_name)
            radio.setStyleSheet(f"color: {color}; font-size: 14px;")
            radio.setFixedWidth(75)
            self.band_radios[key] = radio
            self.band_button_group.addButton(radio)
            radio.toggled.connect(lambda checked, k=key: self.on_radio_changed(k, checked))
            h.addWidget(radio)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(-120, 60)
            slider.setValue(0)
            slider.valueChanged.connect(lambda v, k=key: self.on_slider_change(k, v))
            self.sliders[key] = slider
            h.addWidget(slider)
            val_lbl = QLabel("0")
            val_lbl.setFixedWidth(35)
            val_lbl.setStyleSheet("font-size: 13px;")
            setattr(self, f"label_{key}", val_lbl)
            h.addWidget(val_lbl)
            side_ctrl_layout.addLayout(h)

        side_ctrl_layout.addStretch()
        side_row_layout.addWidget(side_ctrl)
        main_layout.addWidget(side_row, stretch=1)

        # 最初のボタンを選択（Mid High）
        self.band_radios['mid_High'].setChecked(True)

        # オートメーション表示をセットアップ
        self.setup_automation_display()

        # X軸リンク
        self.lufs_plot.setXLink(self.waveform_plot)
        self.mid_plot.setXLink(self.waveform_plot)
        self.side_plot.setXLink(self.waveform_plot)


        # マウスイベント用プロキシ
        self.mid_proxy = pg.SignalProxy(self.mid_plot.scene().sigMouseMoved, rateLimit=60, slot=lambda e: self.on_mouse_move(e, 'mid'))
        self.side_proxy = pg.SignalProxy(self.side_plot.scene().sigMouseMoved, rateLimit=60, slot=lambda e: self.on_mouse_move(e, 'side'))

        # マウスプレス/リリース
        self.mid_plot.scene().sigMouseClicked.connect(lambda e: self.on_plot_click(e, 'mid'))
        self.side_plot.scene().sigMouseClicked.connect(lambda e: self.on_plot_click(e, 'side'))

        # ドラッグ用にイベントフィルタをインストール
        self.mid_plot.installEventFilter(self)
        self.side_plot.installEventFilter(self)

        # 時間表示更新
        self.update_time_label()

        # 設定を読み込み
        if self.load_settings():
            self.update_automation_display()

    def setup_automation_display(self):
        """オートメーション表示をセットアップ"""
        key = self.active_key
        prefix = 'mid' if key.startswith('mid_') else 'side'
        plot = self.mid_plot if prefix == 'mid' else self.side_plot

        # 既存を削除
        if self.automation_curve is not None:
            plot.removeItem(self.automation_curve)
        if self.automation_scatter is not None:
            plot.removeItem(self.automation_scatter)

        # 色を取得（正確なマッチ）
        band_name_from_key = key.split('_', 1)[1]
        band_idx = 0
        for i, (band_name, _, _) in enumerate(self.bands):
            if band_name == band_name_from_key:
                band_idx = i
                break
        color = self.band_colors[band_idx]

        # カーブとマーカーを作成
        self.automation_curve = pg.PlotDataItem(pen=pg.mkPen(color, width=3))
        self.automation_scatter = pg.ScatterPlotItem(
            size=12, brush=pg.mkBrush(color), pen=pg.mkPen('w', width=2)
        )

        plot.addItem(self.automation_curve)
        plot.addItem(self.automation_scatter)

        self.update_automation_display()

    def update_automation_display(self):
        """オートメーション表示を更新"""
        key = self.active_key
        points = self.automation_points.get(key, [])
        if not points:
            return

        prefix = 'mid' if key.startswith('mid_') else 'side'
        band_name = key.split('_', 1)[1]
        data = self.band_data_mid if prefix == 'mid' else self.band_data_side
        band_data = data.get(band_name, [])

        if len(band_data) == 0:
            return

        # 波形補間
        band_interp = interp1d(self.band_times, band_data, bounds_error=False, fill_value='extrapolate')

        times = np.array([p[0] for p in points])
        offsets = np.array([p[1] for p in points])
        base_values = band_interp(times)
        y_values = base_values + offsets

        self.automation_curve.setData(times, y_values)
        self.automation_scatter.setData(times, y_values)

    def on_radio_changed(self, key, checked):
        """ラジオボタン変更"""
        if not checked:
            return

        # 現在の表示を削除
        prefix = 'mid' if self.active_key.startswith('mid_') else 'side'
        old_plot = self.mid_plot if prefix == 'mid' else self.side_plot
        if self.automation_curve:
            old_plot.removeItem(self.automation_curve)
        if self.automation_scatter:
            old_plot.removeItem(self.automation_scatter)

        self.active_key = key
        self.automation_curve = None
        self.automation_scatter = None
        self.setup_automation_display()

    def on_slider_change(self, key, value):
        """スライダー変更"""
        db_value = value / 10.0
        self.slider_values[key] = db_value
        label = getattr(self, f"label_{key}", None)
        if label:
            label.setText(f"{db_value:+.1f}")

    def on_output_gain_change(self, value):
        """アウトプットゲイン変更"""
        self.output_gain_db = value / 10.0
        self.output_label.setText(f"{self.output_gain_db:+.1f}")

    def toggle_solo(self, key):
        """ソロ切り替え"""
        self.solo_states[key] = not self.solo_states[key]
        # ボタンのスタイル更新
        if self.solo_states[key]:
            self.solo_btns[key].setStyleSheet("font-size: 12px; padding: 0px; background-color: #FFE66D; color: black;")
        else:
            self.solo_btns[key].setStyleSheet("font-size: 12px; padding: 0px;")
        self.solo_btns[key].setChecked(self.solo_states[key])

    def toggle_mute(self, key):
        """ミュート切り替え"""
        self.mute_states[key] = not self.mute_states[key]
        # ボタンのスタイル更新
        if self.mute_states[key]:
            self.mute_btns[key].setStyleSheet("font-size: 12px; padding: 0px; background-color: #FF6B6B; color: white;")
        else:
            self.mute_btns[key].setStyleSheet("font-size: 12px; padding: 0px;")
        self.mute_btns[key].setChecked(self.mute_states[key])

    def get_band_active(self, key):
        """帯域がアクティブかどうか（ソロ/ミュートを考慮）"""
        # ミュートされていればFalse
        if self.mute_states.get(key, False):
            return False
        # ソロが1つでもONの場合（全12バンドで判断）
        any_solo = any(self.solo_states.values())
        if any_solo:
            return self.solo_states.get(key, False)
        # ソロが全部OFFならTrue
        return True

    def set_ab_mode(self, mode):
        """A/Bモード切り替え"""
        self.ab_mode = mode
        self.ab_btn_a.setChecked(mode == 'A')
        self.ab_btn_b.setChecked(mode == 'B')
        # 再生中の場合はapply_eqを切り替え
        self.apply_eq = (mode == 'B')

    def toggle_normalize(self):
        """−14 LUFS正規化切り替え"""
        if self.norm_btn.isChecked():
            # 現在のLUFSを計算して-14との差分を求める
            if self.ab_mode == 'B':
                # 処理後のLUFSを使う
                try:
                    processed = self.process_audio()
                    if processed.ndim == 2:
                        processed_for_lufs = processed.T
                    else:
                        processed_for_lufs = processed
                    meter = pyln.Meter(self.sr)
                    current_lufs = meter.integrated_loudness(processed_for_lufs)
                except:
                    current_lufs = self.lufs
            else:
                # オリジナルのLUFSを使う
                current_lufs = self.lufs

            self.normalize_gain = -14 - current_lufs
            self.norm_btn.setStyleSheet("font-size: 13px; padding: 5px; background-color: #2196F3;")
        else:
            self.normalize_gain = 0.0
            self.norm_btn.setStyleSheet("font-size: 13px; padding: 5px;")

    def on_waveform_click(self, event):
        """波形クリック"""
        pos = event.scenePos()
        if self.waveform_plot.sceneBoundingRect().contains(pos):
            mouse_point = self.waveform_plot.plotItem.vb.mapSceneToView(pos)
            t = mouse_point.x()
            if 0 <= t <= self.duration:
                self.current_position = t
                self.update_playback_lines()
                if self.is_playing:
                    self.play_from(t, apply_eq=(self.ab_mode == 'B'))

    def on_plot_click(self, event, prefix):
        """帯域グラフクリック（ドラッグ開始）"""
        if event.button() != Qt.MouseButton.LeftButton:
            return

        plot = self.mid_plot if prefix == 'mid' else self.side_plot
        pos = event.scenePos()

        if not plot.sceneBoundingRect().contains(pos):
            return

        # 現在の帯域が対応するグラフかチェック
        if not self.active_key.startswith(f'{prefix}_'):
            return

        mouse_point = plot.plotItem.vb.mapSceneToView(pos)
        x, y = mouse_point.x(), mouse_point.y()

        # 最も近いポイントを探す
        points = self.automation_points.get(self.active_key, [])
        band_name = self.active_key.split('_', 1)[1]
        data = self.band_data_mid if prefix == 'mid' else self.band_data_side
        band_data = data.get(band_name, [])

        if not band_data.any():
            return

        band_interp = interp1d(self.band_times, band_data, bounds_error=False, fill_value='extrapolate')

        min_dist = float('inf')
        closest_idx = None

        for i, (px, offset) in enumerate(points):
            base_val = band_interp(px)
            py = base_val + offset
            dist = np.sqrt((x - px)**2 + (y - py)**2)
            if dist < min_dist:
                min_dist = dist
                closest_idx = i

        # 距離閾値
        x_range = plot.viewRange()[0]
        threshold = (x_range[1] - x_range[0]) * 0.05

        if min_dist < threshold:
            self.dragging_idx = closest_idx

    def on_mouse_move(self, evt, prefix):
        """マウス移動（ドラッグ中）"""
        if self.dragging_idx is None:
            return

        if not self.active_key.startswith(f'{prefix}_'):
            return

        # SignalProxyからはタプルで来る
        if isinstance(evt, tuple):
            pos = evt[0]
        else:
            pos = evt

        plot = self.mid_plot if prefix == 'mid' else self.side_plot

        if not plot.sceneBoundingRect().contains(pos):
            return

        mouse_point = plot.plotItem.vb.mapSceneToView(pos)
        y = mouse_point.y()

        points = self.automation_points[self.active_key]
        px = points[self.dragging_idx][0]

        band_name = self.active_key.split('_', 1)[1]
        data = self.band_data_mid if prefix == 'mid' else self.band_data_side
        band_data = data.get(band_name, [])
        band_interp = interp1d(self.band_times, band_data, bounds_error=False, fill_value='extrapolate')

        base_val = band_interp(px)
        new_offset = np.clip(y - base_val, -12, 6)

        self.automation_points[self.active_key][self.dragging_idx] = (px, new_offset)
        self.update_automation_display()

    def eventFilter(self, obj, event):
        """イベントフィルタでマウスボタンを処理"""
        from PyQt6.QtCore import QEvent

        if obj in [self.mid_plot, self.side_plot]:
            prefix = 'mid' if obj == self.mid_plot else 'side'
            vb = obj.getViewBox()

            if event.type() == QEvent.Type.MouseButtonPress:
                if event.button() == Qt.MouseButton.LeftButton:
                    found = self.start_drag(obj, event.position(), prefix)
                    if found:
                        # ポイントドラッグ中はViewBoxのドラッグを無効化
                        vb.mouseDragEvent = lambda ev: ev.ignore()
                        return True  # ポイント発見：イベントを消費
                    return False  # ポイント無し：パンを許可

            elif event.type() == QEvent.Type.MouseButtonRelease:
                if self.dragging_idx is not None:
                    # ViewBoxのドラッグを再有効化
                    vb.mouseDragEvent = vb.__class__.mouseDragEvent.__get__(vb, vb.__class__)
                self.dragging_idx = None

            elif event.type() == QEvent.Type.MouseMove:
                if self.dragging_idx is not None:
                    self.handle_drag(obj, event.position(), prefix)
                    return True  # イベントを消費

        return super().eventFilter(obj, event)

    def start_drag(self, plot, pos, prefix):
        """ドラッグ開始。ポイントが見つかればTrue、なければFalse"""
        if not self.active_key.startswith(f'{prefix}_'):
            return False

        from PyQt6.QtCore import QPointF
        # Widget座標 → Scene座標 → View座標（データ座標）
        vb = plot.plotItem.vb
        scene_pos = plot.mapToScene(pos.toPoint())
        if not vb.sceneBoundingRect().contains(scene_pos):
            return False
        view_pos = vb.mapSceneToView(scene_pos)
        x, y = view_pos.x(), view_pos.y()

        # 最も近いポイントを探す
        points = self.automation_points.get(self.active_key, [])
        band_name = self.active_key.split('_', 1)[1]
        data = self.band_data_mid if prefix == 'mid' else self.band_data_side
        band_data = data.get(band_name, [])

        if len(band_data) == 0:
            return False

        band_interp = interp1d(self.band_times, band_data, bounds_error=False, fill_value='extrapolate')

        min_dist = float('inf')
        closest_idx = None

        x_range = plot.viewRange()[0]
        y_range = plot.viewRange()[1]
        x_scale = x_range[1] - x_range[0]
        y_scale = y_range[1] - y_range[0]

        for i, (px, offset) in enumerate(points):
            base_val = band_interp(px)
            py = base_val + offset
            # 正規化距離
            dist = np.sqrt(((x - px) / x_scale) ** 2 + ((y - py) / y_scale) ** 2)
            if dist < min_dist:
                min_dist = dist
                closest_idx = i

        if min_dist < 0.05:  # 5%以内（ポイントに近い場合のみ）
            self.dragging_idx = closest_idx
            return True
        return False

    def handle_drag(self, plot, pos, prefix):
        """ドラッグ中の処理"""
        if self.dragging_idx is None:
            return

        from PyQt6.QtCore import QPointF
        # Widget座標 → Scene座標 → View座標（データ座標）
        vb = plot.plotItem.vb
        scene_pos = plot.mapToScene(pos.toPoint())
        view_pos = vb.mapSceneToView(scene_pos)
        y = view_pos.y()

        points = self.automation_points[self.active_key]
        px = points[self.dragging_idx][0]

        band_name = self.active_key.split('_', 1)[1]
        data = self.band_data_mid if prefix == 'mid' else self.band_data_side
        band_data = data.get(band_name, [])
        band_interp = interp1d(self.band_times, band_data, bounds_error=False, fill_value='extrapolate')

        base_val = band_interp(px)
        new_offset = np.clip(y - base_val, -12, 6)

        self.automation_points[self.active_key][self.dragging_idx] = (px, new_offset)
        self.update_automation_display()

    def mouseReleaseEvent(self, event):
        """マウスボタン離し"""
        self.dragging_idx = None
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        """キーボードイベント"""
        if event.key() == Qt.Key.Key_Space:
            self.toggle_play()
        elif event.key() == Qt.Key.Key_Slash:
            # A/B切り替え
            new_mode = 'A' if self.ab_mode == 'B' else 'B'
            self.set_ab_mode(new_mode)
        elif event.key() == Qt.Key.Key_W and event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            self.close()
        else:
            super().keyPressEvent(event)

    def toggle_play(self):
        """再生/停止切り替え"""
        if self.is_playing:
            self.stop()
        else:
            self.play_from(self.current_position, apply_eq=(self.ab_mode == 'B'))

    def audio_callback(self, outdata, frames, time_info, status):
        """リアルタイム音声コールバック"""
        start_sample = self.play_position_samples
        end_sample = start_sample + frames

        # 終端チェック
        if start_sample >= len(self.y):
            outdata.fill(0)
            raise sd.CallbackStop()

        # 音声データ取得
        if self.y_stereo.ndim == 2:
            left = self.y_stereo[0, start_sample:end_sample]
            right = self.y_stereo[1, start_sample:end_sample]
        else:
            left = self.y_stereo[start_sample:end_sample]
            right = left.copy()

        # パディング（終端付近）
        if len(left) < frames:
            left = np.pad(left, (0, frames - len(left)))
            right = np.pad(right, (0, frames - len(right)))

        # EQ適用
        if self.apply_eq:
            mid = (left + right) / 2
            side = (left - right) / 2

            mid_processed = np.zeros_like(mid)
            side_processed = np.zeros_like(side)

            current_time = start_sample / self.sr

            for band_name, _, _ in self.bands:
                sos = self.filter_coeffs[band_name]

                # Mid（個別にソロ/ミュートチェック）
                mid_key = f'mid_{band_name}'
                if self.get_band_active(mid_key):
                    mid_band = signal.sosfilt(sos, mid)
                    mid_gain = self.get_realtime_gain(mid_key, current_time)
                    mid_processed += mid_band * mid_gain

                # Side（個別にソロ/ミュートチェック）
                side_key = f'side_{band_name}'
                if self.get_band_active(side_key):
                    side_band = signal.sosfilt(sos, side)
                    side_gain = self.get_realtime_gain(side_key, current_time)
                    side_processed += side_band * side_gain

            left = mid_processed + side_processed
            right = mid_processed - side_processed

        # アウトプットゲイン適用（正規化ゲインも含む）
        total_gain_db = self.output_gain_db + self.normalize_gain
        output_gain = 10 ** (total_gain_db / 20)
        left = left * output_gain
        right = right * output_gain

        # 出力
        if outdata.shape[1] >= 2:
            outdata[:, 0] = left
            outdata[:, 1] = right
        else:
            outdata[:, 0] = (left + right) / 2

        self.play_position_samples = end_sample

    def get_realtime_gain(self, key, current_time):
        """リアルタイムゲイン取得"""
        points = self.automation_points.get(key, [(0, 0), (self.duration, 0)])
        slider_offset = self.slider_values.get(key, 0)

        # 現在時刻での補間
        times = [p[0] for p in points]
        offsets = [p[1] for p in points]

        if len(points) >= 2:
            interp = np.interp(current_time, times, offsets)
        else:
            interp = 0

        total_offset = interp + slider_offset
        return 10 ** (total_offset / 20)

    def play_from(self, position, apply_eq=False):
        """指定位置から再生"""
        self.stop()
        self.current_position = position
        self.play_start_position = position
        self.play_start_time = time.time()
        self.play_position_samples = int(position * self.sr)
        self.apply_eq = apply_eq
        self.is_playing = True
        self.play_btn.setText("■ Stop")

        # ストリーム開始（大きいバッファでレイテンシを犠牲に安定性を優先）
        channels = 2 if self.y_stereo.ndim == 2 else 1
        self.stream = sd.OutputStream(
            samplerate=self.sr,
            channels=2,
            callback=self.audio_callback,
            blocksize=8192,
            latency='high',
            dtype='float32'
        )
        self.stream.start()
        self.timer.start(50)

    def stop(self):
        """停止"""
        if self.is_playing:
            self.current_position = self.play_position_samples / self.sr

        self.is_playing = False
        self.timer.stop()
        self.play_btn.setText("▶ Play")

        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except:
                pass
            self.stream = None

    def update_playback(self):
        """再生位置更新"""
        if self.stream and not self.stream.active:
            self.stop()
            self.current_position = 0
            return

        if self.is_playing:
            self.current_position = self.play_position_samples / self.sr
            if self.current_position >= self.duration:
                self.stop()
                self.current_position = 0
                return
            self.update_playback_lines()
            self.update_time_label()

    def update_playback_lines(self):
        """再生位置線を更新"""
        t = self.current_position
        self.playback_line_wave.setValue(t)
        self.playback_line_lufs.setValue(t)
        self.playback_line_mid.setValue(t)
        self.playback_line_side.setValue(t)

    def update_time_label(self):
        """時間表示更新"""
        cur_min = int(self.current_position // 60)
        cur_sec = int(self.current_position % 60)
        dur_min = int(self.duration // 60)
        dur_sec = int(self.duration % 60)
        self.time_label.setText(f"{cur_min}:{cur_sec:02d} / {dur_min}:{dur_sec:02d}")

    def process_audio(self):
        """オートメーションに基づいて音声処理"""
        if self.y_stereo.ndim == 2:
            left = self.y_stereo[0].copy()
            right = self.y_stereo[1].copy()
        else:
            left = self.y_stereo.copy()
            right = self.y_stereo.copy()

        mid = (left + right) / 2
        side = (left - right) / 2

        mid_processed = np.zeros_like(mid)
        side_processed = np.zeros_like(side)

        for band_name, low_freq, high_freq in self.bands:
            # Mid
            mid_band = self.apply_band_filter(mid, low_freq, high_freq)
            mid_key = f'mid_{band_name}'
            mid_gain = self.get_gain_curve(mid_key)
            mid_processed += mid_band * mid_gain

            # Side
            side_band = self.apply_band_filter(side, low_freq, high_freq)
            side_key = f'side_{band_name}'
            side_gain = self.get_gain_curve(side_key)
            side_processed += side_band * side_gain

        left_processed = mid_processed + side_processed
        right_processed = mid_processed - side_processed

        # アウトプットゲイン適用
        output_gain = 10 ** (self.output_gain_db / 20)
        left_processed = left_processed * output_gain
        right_processed = right_processed * output_gain

        if self.y_stereo.ndim == 2:
            return np.array([left_processed, right_processed])
        else:
            return mid_processed * output_gain

    def apply_band_filter(self, audio, low_freq, high_freq):
        """バンドパスフィルタ適用"""
        nyquist = self.sr / 2
        if low_freq is None:
            sos = signal.butter(4, high_freq / nyquist, btype='low', output='sos')
        elif high_freq is None:
            sos = signal.butter(4, low_freq / nyquist, btype='high', output='sos')
        else:
            sos = signal.butter(4, [low_freq / nyquist, high_freq / nyquist], btype='band', output='sos')
        return signal.sosfiltfilt(sos, audio)

    def get_gain_curve(self, key):
        """オートメーションからゲインカーブ取得"""
        points = self.automation_points.get(key, [(0, 0), (self.duration, 0)])
        points = sorted(points, key=lambda p: p[0])

        times = [p[0] for p in points]
        offsets = [p[1] for p in points]

        if len(points) >= 2:
            interp = PchipInterpolator(times, offsets)
            sample_times = np.linspace(0, self.duration, len(self.y))
            offset_curve = interp(sample_times)
        else:
            offset_curve = np.zeros(len(self.y))

        slider_offset = self.slider_values.get(key, 0)
        total_offset = offset_curve + slider_offset

        return 10 ** (total_offset / 20)

    def calculate_processed_lufs(self):
        """処理後のLUFSを計算してグラフも更新"""
        self.calc_lufs_btn.setText("...")
        self.calc_lufs_btn.setEnabled(False)
        QApplication.processEvents()

        try:
            processed = self.process_audio()
            if processed.ndim == 2:
                processed_for_lufs = processed.T
            else:
                processed_for_lufs = processed

            meter = pyln.Meter(self.sr)
            processed_lufs = meter.integrated_loudness(processed_for_lufs)

            self.processed_lufs_label.setText(f"Processed: {processed_lufs:.1f} LUFS")

            diff = processed_lufs - self.lufs
            if diff > 0:
                self.diff_label.setText(f"Δ +{diff:.1f} dB")
                self.diff_label.setStyleSheet("color: #FF5252; font-size: 14px;")
            else:
                self.diff_label.setText(f"Δ {diff:.1f} dB")
                self.diff_label.setStyleSheet("color: #4CAF50; font-size: 14px;")

            # Short-term LUFSを計算してグラフを更新
            processed_short_term = []
            window_size = int(3.0 * self.sr)
            hop_size = int(0.1 * self.sr)

            for i in range(0, len(processed_for_lufs) - window_size, hop_size):
                if processed_for_lufs.ndim == 2:
                    chunk = processed_for_lufs[i:i + window_size, :]
                else:
                    chunk = processed_for_lufs[i:i + window_size]
                lufs_val = meter.integrated_loudness(chunk)
                processed_short_term.append(lufs_val)

            # グラフを更新
            self.processed_lufs_curve.setData(self.short_term_times[:len(processed_short_term)], processed_short_term)

        except Exception as e:
            self.processed_lufs_label.setText("Error")
            print(f"LUFS calculation error: {e}")
        finally:
            self.calc_lufs_btn.setText("Calc LUFS")
            self.calc_lufs_btn.setEnabled(True)

    def export_audio(self):
        """処理後の音声を書き出し（-14 LUFS正規化は除外）"""
        from PyQt6.QtWidgets import QFileDialog

        # デフォルトのファイル名
        base_name = os.path.splitext(os.path.basename(self.filepath))[0]
        default_path = os.path.join(os.path.dirname(self.filepath), f"{base_name}_processed.wav")

        # ファイル保存ダイアログ（WAVとMP3を選択可能）
        save_path, selected_filter = QFileDialog.getSaveFileName(
            self, "Export Audio", default_path,
            "WAV Files (*.wav);;MP3 Files (*.mp3)"
        )

        if not save_path:
            return

        self.export_btn.setText("...")
        self.export_btn.setEnabled(False)
        QApplication.processEvents()

        try:
            # 処理後の音声を生成（Output Gain含む、normalize_gainは除外）
            processed = self.process_audio()

            # 書き出し
            if processed.ndim == 2:
                # (2, samples) -> (samples, 2) に変換
                processed = processed.T

            # 拡張子で判断
            if save_path.lower().endswith('.mp3'):
                # MP3: 一時WAVを作成してffmpegで変換
                temp_wav = save_path.replace('.mp3', '_temp.wav')
                sf.write(temp_wav, processed, self.sr)
                subprocess.run([
                    'ffmpeg', '-y', '-i', temp_wav,
                    '-codec:a', 'libmp3lame', '-qscale:a', '2',
                    save_path
                ], capture_output=True)
                os.remove(temp_wav)
            else:
                # WAV
                sf.write(save_path, processed, self.sr)

            print(f"Exported: {save_path}")

            # 成功通知
            self.export_btn.setText("Done!")
            QApplication.processEvents()
            subprocess.run(['afplay', '/System/Library/Sounds/Glass.aiff'])

        except Exception as e:
            print(f"Export error: {e}")
            self.export_btn.setText("Error")
        finally:
            # ボタンを元に戻す
            QTimer.singleShot(1000, lambda: self.export_btn.setText("Export"))
            QTimer.singleShot(1000, lambda: self.export_btn.setEnabled(True))

    def reset_all(self):
        """全リセット"""
        # スライダー
        for key, slider in self.sliders.items():
            slider.setValue(0)
            self.slider_values[key] = 0

        # オートメーション
        for key in self.automation_points:
            points = self.automation_points[key]
            self.automation_points[key] = [(p[0], 0) for p in points]

        # アウトプットゲイン
        self.output_slider.setValue(0)
        self.output_gain_db = 0.0

        self.update_automation_display()
        self.processed_lufs_label.setText("")
        self.diff_label.setText("")
        # 処理後のLUFSカーブをクリア
        self.processed_lufs_curve.setData([], [])

    def save_settings(self):
        """設定をファイルに保存"""
        settings = {
            'slider_values': self.slider_values,
            'output_gain_db': self.output_gain_db,
            'automation_points': self.automation_points,
        }
        try:
            with open(self.settings_file, 'w', encoding='utf-8') as f:
                json.dump(settings, f, indent=2)
            print(f"Settings saved: {self.settings_file}")
        except Exception as e:
            print(f"Failed to save settings: {e}")

    def load_settings(self):
        """設定をファイルから読み込み"""
        if not os.path.exists(self.settings_file):
            return False

        try:
            with open(self.settings_file, 'r', encoding='utf-8') as f:
                settings = json.load(f)

            # スライダー値を復元
            if 'slider_values' in settings:
                for key, value in settings['slider_values'].items():
                    self.slider_values[key] = value
                    if key in self.sliders:
                        self.sliders[key].setValue(int(value * 10))

            # アウトプットゲインを復元
            if 'output_gain_db' in settings:
                self.output_gain_db = settings['output_gain_db']
                self.output_slider.setValue(int(self.output_gain_db * 10))

            # オートメーションポイントを復元
            if 'automation_points' in settings:
                for key, points in settings['automation_points'].items():
                    if key in self.automation_points:
                        # タプルに変換
                        self.automation_points[key] = [(p[0], p[1]) for p in points]

            print(f"Settings loaded: {self.settings_file}")
            return True
        except Exception as e:
            print(f"Failed to load settings: {e}")
            return False

    def closeEvent(self, event):
        """終了処理"""
        self.stop()
        self.save_settings()
        event.accept()


def main():
    if len(sys.argv) < 2:
        print("Usage: lufs_editor.py <audio_file>")
        sys.exit(1)

    filepath = sys.argv[1]
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        sys.exit(1)

    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    # ラジオボタンのスタイルシート（インジケータに輪郭を追加）
    app.setStyleSheet("""
        QRadioButton::indicator {
            border: 2px solid #888;
            border-radius: 8px;
            width: 12px;
            height: 12px;
            background-color: transparent;
        }
        QRadioButton::indicator:checked {
            background-color: #2196F3;
            border: 2px solid #2196F3;
        }
    """)

    # ダークテーマ
    from PyQt6.QtGui import QPalette, QColor
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(26, 26, 46))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.Base, QColor(15, 15, 35))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(26, 26, 46))
    palette.setColor(QPalette.ColorRole.Text, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.Button, QColor(40, 40, 60))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(42, 130, 218))
    app.setPalette(palette)

    window = LUFSEditor(filepath)
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
