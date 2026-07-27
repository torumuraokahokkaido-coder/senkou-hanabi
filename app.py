import streamlit as st
import cv2
import numpy as np
import tempfile
import pandas as pd
import math

# ページの基本設定
st.set_page_config(page_title="線香花火 火花カウンター", layout="wide")
st.title("🎇 線香花火 火花カウンター (高機能版)")

# --- サイドバー：設定パラメータ ---
st.sidebar.header("⚙️ 検出パラメータ設定")
st.sidebar.markdown("左側のスライダーで検出の感度を調整します。")

threshold_val = st.sidebar.slider("明るさのしきい値", 0, 255, 200)
min_area = st.sidebar.slider("最小サイズ", 0, 100, 2)
max_area = st.sidebar.slider("最大サイズ", 10, 3000, 500)

# --- メイン画面：動画アップロード ---
uploaded_file = st.file_uploader("動画ファイルを選択（mp4, movなど）", type=['mp4', 'mov', 'avi'])

if uploaded_file is not None:
    # 動画を一時ファイルとして保存
    tfile = tempfile.NamedTemporaryFile(delete=False) 
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    # 動画情報の取得
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 画面を3つのタブに分ける
    tab1, tab2, tab3 = st.tabs(["🎥 1. 動画＆プレビュー", "🚀 2. 全体解析", "📊 3. データ修正・集計"])
    
    # ==========================================
    # タブ1: 動画再生と1フレームごとの確認
    # ==========================================
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("元の動画を再生")
            st.video(uploaded_file)
            
        with col2:
            st.subheader("コマ送りプレビュー（パラメータ調整用）")
            st.write("スライダーを動かして、火花が正しく丸印で囲まれるか確認してください。")
            
            # フレーム選択スライダー
            frame_idx = st.slider("確認するフレーム位置", 0, max(0, total_frames - 1), 0)
            
            # 指定したフレームを読み込む
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                # 画像処理（白黒化 → 二値化 → 輪郭検出）
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                preview_img = frame.copy()
                count_in_frame = 0
                
                # 検出した火花に赤丸をつける
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if min_area <= area <= max_area:
                        count_in_frame += 1
                        # 輪郭を囲む最小の円を計算
                        (x, y), radius = cv2.minEnclosingCircle(cnt)
                        cv2.circle(preview_img, (int(x), int(y)), max(int(radius), 2), (0, 0, 255), 2)
                
                # --- 動画上に最大・最小サイズの目安を描画 ---
                # 面積(area) = 半径(r)×半径(r)×3.14 から逆算して半径を求める
                min_r = int(math.sqrt(min_area / math.pi)) if min_area > 0 else 1
                max_r = int(math.sqrt(max_area / math.pi)) if max_area > 0 else 1
                
                # 左上に半透明の黒い背景を描画（文字を見やすくするため）
                overlay = preview_img.copy()
                cv2.rectangle(overlay, (5, 5), (250, 90), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.6, preview_img, 0.4, 0, preview_img)
                
                # サイズの目安（青丸と緑丸）を描画
                cv2.putText(preview_img, f"Min Size:", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.circle(preview_img, (160, 30), min_r, (255, 150, 50), -1) # 青っぽい丸
                
                cv2.putText(preview_img, f"Max Size:", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.circle(preview_img, (160, 70), max_r, (100, 255, 100), 2) # 緑の枠線
                
                # BGRからRGBに変換して表示
                preview_rgb = cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB)
                
                st.write(f"**現在のフレームで検出された火花: {count_in_frame} 個**")
                st.image(preview_rgb, use_column_width=True)


    # ==========================================
    # タブ2: 全体解析
    # ==========================================
    with tab2:
        st.subheader("動画全体の自動解析")
        st.write("「1. プレビュー」タブで設定が決まったら、動画全体を通して0.1秒ごとの火花数をカウントします。")
        
        if st.button("▶️ 解析を開始する", type="primary"):
            st.session_state['parsed_data'] = None # 前のデータをリセット
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frames_per_01_sec = max(1, int(fps * 0.1))
            
            counts = []
            timestamps = []
            
            current_frame_idx = 0
            interval_spark_max = 0
            interval_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                frame_spark_count = 0
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if min_area <= area <= max_area:
                        frame_spark_count += 1
                        
                interval_spark_max = max(interval_spark_max, frame_spark_count)
                current_frame_idx += 1
                
                # 0.1秒ごとに記録
                if current_frame_idx % frames_per_01_sec == 0:
                    counts.append(interval_spark_max)
                    timestamps.append(round(interval_count * 0.1, 1))
                    interval_count += 1
                    interval_spark_max = 0
                    
                # 画面の更新頻度を落として高速化
                if current_frame_idx % 10 == 0:
                    progress_bar.progress(min(current_frame_idx / total_frames, 1.0))
                    status_text.text(f"処理中... {current_frame_idx}/{total_frames} フレーム")
                    
            progress_bar.empty()
            status_text.success("解析が完了しました！上の「📊 3. データ修正・集計」タブを開いてください。")
            
            # データを保存
            df = pd.DataFrame({"時間(秒)": timestamps, "火花数": counts})
            st.session_state['parsed_data'] = df


    # ==========================================
    # タブ3: データ修正・集計
    # ==========================================
    with tab3:
        if 'parsed_data' in st.session_state and st.session_state['parsed_data'] is not None:
            st.subheader("データの確認と手動修正")
            st.write("左側の表の数値をダブルクリックすると、手動でカウントを修正できます（修正内容は即座にグラフに反映されます）。")
            
            df_source = st.session_state['parsed_data']
            
            col3, col4 = st.columns([1, 2])
            with col3:
                # 編集可能な表（Data Editor）
                edited_df = st.data_editor(
                    df_source,
                    hide_index=True,
                    num_rows="fixed",
                    use_container_width=True,
                    column_config={
                        "時間(秒)": st.column_config.NumberColumn("時間(秒)", disabled=True),
                        "火花数": st.column_config.NumberColumn("火花数", min_value=0, step=1)
                    }
                )
            
            with col4:
                # グラフの描画
                st.line_chart(edited_df.set_index("時間(秒)"))
            
            st.markdown("---")
            st.subheader("⏱ 指定時間内の合計計算")
            max_t = edited_df["時間(秒)"].max()
            
            # 時間範囲を選択するスライダー
            time_range = st.slider("集計する時間の範囲を選んでください", 0.0, float(max_t), (0.0, float(max_t)), step=0.1)
            
            # 選択された範囲内のデータを抜き出して合計
            mask = (edited_df["時間(秒)"] >= time_range[0]) & (edited_df["時間(秒)"] <= time_range[1])
            filtered_df = edited_df[mask]
            total_sparks = filtered_df["火花数"].sum()
            
            st.metric(label=f"{time_range[0]:.1f}秒 〜 {time_range[1]:.1f}秒 の火花の合計数", value=f"{total_sparks} 個")
            
            # 修正後のデータをダウンロード
            csv = edited_df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 修正後のデータをCSVでダウンロード", csv, "sparks_edited.csv", "text/csv")
            
        else:
            st.info("まだ解析データがありません。「2. 全体解析」タブを開いて解析を実行してください。")
            
    cap.release()
