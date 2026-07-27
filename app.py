import streamlit as st
import cv2
import numpy as np
import tempfile
import pandas as pd

# ページの基本設定
st.set_page_config(page_title="線香花火 火花カウンター", layout="wide")
st.title("🎇 線香花火 火花カウンター")
st.markdown("動画をアップロードすると、0.1秒ごとの火花の数を自動でカウントしてグラフ化します。")

# --- サイドバー：設定パラメータ ---
st.sidebar.header("⚙️ 検出パラメータ設定")
st.sidebar.markdown("動画の明るさやカメラの距離に合わせて調整してください。")

# 1. 明るさのしきい値（これより明るい部分を火花とみなす）
threshold_val = st.sidebar.slider("明るさのしきい値（閾値）", 0, 255, 200, 
                                  help="数値を下げると暗い火花も検出しますが、ノイズも増えます。")

# 2. 火花のサイズ設定（小さすぎるノイズや、中心の大きな火の玉を除外する）
min_area = st.sidebar.slider("火花の最小サイズ", 0, 50, 2)
max_area = st.sidebar.slider("火花の最大サイズ（中心の火の玉を除外）", 50, 2000, 500)

# --- メイン画面：動画アップロード ---
uploaded_file = st.file_uploader("動画ファイルを選択（mp4, movなど）", type=['mp4', 'mov', 'avi'])

if uploaded_file is not None:
    st.write("動画を処理中...")
    progress_bar = st.progress(0)
    
    # OpenCVで読み込めるように、アップロードされた動画を一時ファイルとして保存
    tfile = tempfile.NamedTemporaryFile(delete=False) 
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    # 動画の読み込み
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 0.1秒あたりに必要なフレーム数を計算
    frames_per_01_sec = max(1, int(fps * 0.1))
    
    st.info(f"動画情報: {fps:.1f} FPS / 合計 {total_frames} フレーム")

    counts = []
    timestamps = []
    
    current_frame_idx = 0
    interval_spark_max = 0
    interval_count = 0
    
    # フレームごとに処理
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # 1. 画像を白黒（グレースケール）に変換
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 2. 指定した明るさ以上の部分を真っ白に、それ以外を真っ黒にする（二値化）
        _, thresh = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY)
        
        # 3. 白い部分の輪郭を見つける
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 4. サイズ条件に合う火花だけを数える
        frame_spark_count = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if min_area < area < max_area:
                frame_spark_count += 1
                
        # 0.1秒の区間内で、一番火花が多かった瞬間の数を記録する
        interval_spark_max = max(interval_spark_max, frame_spark_count)
        
        current_frame_idx += 1
        
        # 0.1秒分（指定フレーム数）が経過したらリストに記録
        if current_frame_idx % frames_per_01_sec == 0:
            counts.append(interval_spark_max)
            timestamps.append(round(interval_count * 0.1, 1))
            
            interval_count += 1
            interval_spark_max = 0 # 次の0.1秒のためにリセット
            
            # プログレスバーの更新
            progress_bar.progress(min(current_frame_idx / total_frames, 1.0))
            
    cap.release()
    progress_bar.empty()
    st.success("処理が完了しました！")
    
    # --- グラフの描画 ---
    df = pd.DataFrame({
        "時間 (秒)": timestamps,
        "火花の数": counts
    })
    df = df.set_index("時間 (秒)")
    
    st.subheader("📊 0.1秒ごとの火花数の推移")
    st.line_chart(df)
    
    # 生データのダウンロードボタン（Excel等での分析用）
    csv = df.to_csv().encode('utf-8')
    st.download_button(
        label="📥 データをCSV形式でダウンロード（Excel分析用）",
        data=csv,
        file_name='senkou_hanabi_data.csv',
        mime='text/csv',
    )
