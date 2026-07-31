import os
import subprocess
import sys

# 必要ライブラリの自動インストール（ requirements.txt の代わり ）
try:
    import cv2
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "opencv-python-headless", "pandas", "xlsxwriter"])
    import cv2

import numpy as np
import pandas as pd
import streamlit as st
import tempfile
import io

# ページ基本設定
st.set_page_config(page_title="線香花火 火花自動カウンター", page_icon="🎆", layout="wide")
st.title("🎆 線香花火 火花自動カウントアプリ (高精度版)")
st.markdown("火花の色（HSV）を認識してノイズを除去し、牡丹・松葉・散り菊の各フェーズを自動分析します。")

# サイドバー設定：色検出とパラメータ
st.sidebar.header("⚙️ 検出パラメータ設定")
st.sidebar.markdown("**色のしきい値 (HSV)**\nライターの炎や紙を除外するため、火花の「オレンジ〜黄色」のみを抽出します。")
h_min = st.sidebar.slider("色相 (Hue) 最小", 0, 179, 0)
h_max = st.sidebar.slider("色相 (Hue) 最大", 0, 179, 40)
s_min = st.sidebar.slider("彩度 (Saturation) 最小", 0, 255, 50)
v_min = st.sidebar.slider("明度 (Value) 最小", 0, 255, 200)

st.sidebar.markdown("**面積パラメータ**")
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

    # 分析範囲の指定（ライター着火時などを手動でシーク可能）
    st.markdown("### ✂️ 分析範囲の指定")
    start_frame, end_frame = st.slider(
        "分析するフレームの範囲を指定してください（着火直後〜終了まで）",
        0, total_frames - 1, (0, total_frames - 1)
    )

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

        # 指定したスタート位置までフレームを進める
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        current_frame = start_frame

        while cap.isOpened() and current_frame <= end_frame:
            ret, frame = cap.read()
            if not ret: 
                break

            # 色空間をHSVに変換し、火花の色だけを抽出（ライターや紙を除外）
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower_bound = np.array([h_min, s_min, v_min])
            upper_bound = np.array([h_max, 255, 255])
            mask = cv2.inRange(hsv, lower_bound, upper_bound)
            
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            spark_count = 0
            annotated = frame.copy()

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if min_area <= area <= max_area:
                    spark_count += 1
                    (x, y), radius = cv2.minEnclosingCircle(cnt)
                    cv2.circle(annotated, (int(x), int(y)), int(radius)+2, (0, 255, 0), 2)
            
            frame_counts.append(spark_count)
            timestamps.append((current_frame - start_frame) / fps if fps > 0 else 0)

            # UIの更新を間引いて高速化
            if current_frame % 10 == 0 or current_frame == end_frame:
                progress_val = min((current_frame - start_frame + 1) / (end_frame - start_frame + 1), 1.0)
                progress_bar.progress(progress_val)
                status_text.text(f"解析中... {current_frame} / {end_frame}")
                
                orig_ph.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
                det_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")

            current_frame += 1

        cap.release()
        status_text.success("🎉 解析完了！")
        st.write("---")

        # データフレーム作成
        df = pd.DataFrame({"時間 (秒)": timestamps, "火花数": frame_counts})
        
        # --- フェーズ分析ロジック ---
        total_time = max(timestamps) if timestamps else 0
        total_sparks = sum(frame_counts)
        max_sparks = max(frame_counts) if frame_counts else 0
        
        # 簡易的な3段階評価（最大火花数の割合でフェーズを推測）
        # 牡丹: 着火〜ピークの30%に達するまで
        # 松葉: ピークの30%以上を維持している期間
        # 散り菊: ピークの30%を下回ってから終了まで
        threshold = max_sparks * 0.3
        
        matsuba_start_idx = next((i for i, v in enumerate(frame_counts) if v >= threshold), 0)
        matsuba_end_idx = len(frame_counts) - 1 - next((i for i, v in enumerate(reversed(frame_counts)) if v >= threshold), 0)
        
        time_botan = timestamps[matsuba_start_idx] if timestamps else 0
        time_matsuba = timestamps[matsuba_end_idx] - timestamps[matsuba_start_idx] if timestamps else 0
        time_chirigiku = total_time - timestamps[matsuba_end_idx] if timestamps else 0

        # ④ 1行で結果を表示
        st.subheader("📊 分析結果サマリー")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("合計継続時間", f"{total_time:.2f} 秒")
        c2.metric("総火花検出数", f"{total_sparks} 個")
        c3.metric("🌸 牡丹 (序盤)", f"{time_botan:.2f} 秒")
        c4.metric("🌲 松葉 (中盤)", f"{time_matsuba:.2f} 秒")
        c5.metric("🍂 散り菊 (終盤)", f"{time_chirigiku:.2f} 秒")

        st.subheader("📈 時間経過と火花数のグラフ")
        st.line_chart(df.set_index("時間 (秒)"))

        # ⑤ スプレッドシート（Excel）出力機能
        st.write("---")
        st.markdown("### 💾 データダウンロード")
        
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine='xlsxwriter') as writer:
            df.to_excel(writer, sheet_name='生データ', index=False)
            
            # サマリーシートの作成
            summary_data = {
                "合計継続時間 (秒)": [total_time],
                "総火花検出数": [total_sparks],
                "牡丹の時間 (秒)": [time_botan],
                "松葉の時間 (秒)": [time_matsuba],
                "散り菊の時間 (秒)": [time_chirigiku]
            }
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name='分析サマリー', index=False)

        st.download_button(
            label="📊 スプレッドシート (Excel) でダウンロード",
            data=excel_buffer.getvalue(),
            file_name="hanabi_analysis.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        
        st.download_button(
            label="📥 生データをCSVでダウンロード", 
            data=df.to_csv(index=False).encode('utf-8'), 
            file_name="result.csv", 
            mime="text/csv"
        )
