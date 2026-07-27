import os
import subprocess
import sys

# 必要ライブラリの自動インストール（ requirements.txt の代わり ）
try:
    import cv2
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "opencv-python-headless", "pandas"])
    import cv2

import numpy as np
import pandas as pd
import streamlit as st
import tempfile

# ページ基本設定
st.set_page_config(page_title="線香花火 火花自動カウンター", page_icon="🎆", layout="wide")
st.title("🎆 線香花火 火花自動カウントアプリ")
st.markdown("アップロードされた動画から各コマの火花を自動検出し、数と推移をグラフ化します。")

st.sidebar.header("⚙️ 検出パラメータ設定")
threshold_val = st.sidebar.slider("明るさのしきい値 (0-255)", 0, 255, 200)
min_area = st.sidebar.slider("最小火花面積", 1, 100, 3)
max_area = st.sidebar.slider("最大火花面積", 50, 5000, 1000)

uploaded_file = st.file_uploader("動画アップロード (MP4, MOV)", type=["mp4", "mov"])

if uploaded_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(uploaded_file.read())
    tfile.close()

    cap = cv2.VideoCapture(tfile.name)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    st.success(f"動画読込完了: {total_frames} フレーム / {fps:.2f} FPS")

    if st.button("🚀 解析を開始する"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        frame_counts = []
        timestamps = []

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("元の映像")
            orig_ph = st.empty()
        with col2:
            st.subheader("検出結果")
            det_ph = st.empty()

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            spark_count = 0
            annotated = frame.copy()

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if min_area <= area <= max_area:
                    spark_count += 1
                    (x, y), radius = cv2.minEnclosingCircle(cnt)
                    cv2.circle(annotated, (int(x), int(y)), int(radius)+2, (0,255,0), 2)
            
            frame_counts.append(spark_count)
            timestamps.append(frame_idx/fps if fps>0 else frame_idx)

            if frame_idx % 10 == 0 or frame_idx == total_frames - 1:
                progress_bar.progress(min((frame_idx+1)/total_frames, 1.0))
                status_text.text(f"解析中... {frame_idx+1}/{total_frames}")
                orig_ph.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                det_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

            frame_idx += 1

        cap.release()
        status_text.success("🎉 解析完了！")

        st.write("---")
        st.subheader("📊 時系列データ")
        df = pd.DataFrame({"時間 (秒)": timestamps, "火花数": frame_counts})
        st.line_chart(df.set_index("時間 (秒)"))
        
        st.download_button("📥 結果をCSVでダウンロード", df.to_csv(index=False).encode('utf-8'), "result.csv", "text/csv")
