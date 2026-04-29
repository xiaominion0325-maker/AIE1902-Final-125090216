import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import io

st.set_page_config(page_title="ARIMA股票预测", layout="wide")

def arima_predict(data):
    try:
        data_array = np.array(data, dtype=float)
        model = ARIMA(data_array, order=(1, 1, 1))
        model_fit = model.fit()
        forecast = model_fit.forecast(steps=1)
        return forecast[0]
    except Exception as e:
        st.error(f"ARIMA预测出错: {e}")
        return None

def rolling_forecast(data):
    try:
        n = len(data)
        train_size = int(0.8 * n)

        if train_size < 10:
            return None, None, None, None

        train_data = data[:train_size]
        test_data = data[train_size:]

        predictions = []
        current_train = train_data.copy()

        for i in range(len(test_data)):
            pred = arima_predict(current_train)
            predictions.append(pred)
            current_train.append(test_data[i])

        actual_values = test_data
        train_length = train_size
        test_length = len(test_data)

        return predictions, actual_values, train_length, test_length
    except Exception as e:
        st.error(f"滚动预测出错: {e}")
        return None, None, None, None

def calculate_metrics(predictions, actual):
    valid_pairs = [(p, a) for p, a in zip(predictions, actual) if p is not None and not np.isnan(p)]
    if not valid_pairs:
        return 0, 0, 0

    errors = [abs(p - a) for p, a in valid_pairs]
    squared_errors = [(p - a) ** 2 for p, a in valid_pairs]
    percent_errors = [abs((p - a) / a) * 100 for p, a in valid_pairs if a != 0]

    mae = sum(errors) / len(errors)
    rmse = np.sqrt(sum(squared_errors) / len(squared_errors))
    mape = sum(percent_errors) / len(percent_errors) if percent_errors else 0

    return mae, rmse, mape

st.title("📊 ARIMA(1,1,1) 股票滚动预测")

st.markdown("""
### 功能说明
- 上传xlsx文件（包含 `y` 列：股票对数收盘价）
- 前80%数据训练，后20%数据滚动预测
- 自动计算预测误差（MAE、RMSE、MAPE）
- 支持下载预测结果
""")

st.markdown("---")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📁 上传数据文件")
    uploaded_file = st.file_uploader("选择xlsx文件", type=["xlsx"])

    if uploaded_file:
        st.success(f"已选择文件: {uploaded_file.name}")

with col2:
    st.subheader("📋 文件要求")
    st.markdown("""
    - 格式: `.xlsx`
    - 必须包含 `Sheet1`
    - `Sheet1` 中必须有名为 `y` 的列
    - 数据从上到下时间依次往后推
    - 可选: `date` 列
    - 至少需要 **25条** 数据
    """)

if uploaded_file:
    try:
        df = pd.read_excel(uploaded_file, sheet_name='Sheet1')

        if 'y' not in df.columns:
            st.error('Sheet1中必须包含名为"y"的列')
        else:
            y_data = df['y'].tolist()

            if len(y_data) < 25:
                st.error('数据量太少，至少需要25条数据进行滚动预测')
            else:
                has_date = 'date' in df.columns
                date_data = None
                if has_date:
                    date_data = df['date'].astype(str).tolist()

                st.markdown("---")
                st.subheader("📈 数据预览")

                preview_len = min(5, len(y_data))
                preview_indices = list(range(preview_len))
                
                preview_data = {
                    '序号': list(range(1, preview_len + 1)),
                    '对数收盘价(y)': [y_data[i] for i in preview_indices]
                }
                
                if has_date and date_data:
                    preview_data['日期'] = [date_data[i] for i in preview_indices]

                preview_df = pd.DataFrame(preview_data)
                st.table(preview_df)
                st.info(f"共 {len(y_data)} 条数据" + ("，包含日期信息" if has_date else ""))

                st.markdown("---")
                st.subheader("🔄 滚动预测")

                predictions, actual_values, train_length, test_length = rolling_forecast(y_data)

                if predictions is not None:
                    col_train, col_test = st.columns(2)
                    with col_train:
                        st.metric("训练集", f"{train_length} 条")
                    with col_test:
                        st.metric("测试集", f"{test_length} 条")

                    mae, rmse, mape = calculate_metrics(predictions, actual_values)

                    col_mae, col_rmse, col_mape = st.columns(3)
                    with col_mae:
                        st.metric("MAE (平均绝对误差)", f"{mae:.6f}")
                    with col_rmse:
                        st.metric("RMSE (均方根误差)", f"{rmse:.6f}")
                    with col_mape:
                        st.metric("MAPE (平均百分比误差)", f"{mape:.2f}%")

                    st.markdown("---")
                    st.subheader("📊 测试集预测结果")

                    test_dates = None
                    if has_date and date_data:
                        test_dates = date_data[train_length:train_length + len(predictions)]

                    result_data = {
                        '测试点': list(range(1, len(predictions) + 1)),
                        '实际值': actual_values,
                        '预测值': [f"{p:.6f}" if p is not None else "-" for p in predictions],
                        '误差': [f"{p - a:.6f}" if p is not None else "-" for p, a in zip(predictions, actual_values)]
                    }

                    if test_dates and len(test_dates) == len(predictions):
                        result_data['日期'] = test_dates

                    result_df = pd.DataFrame(result_data)
                    st.dataframe(result_df, use_container_width=True)

                    st.markdown("---")
                    st.subheader("🔮 最终预测结果")

                    final_prediction = arima_predict(y_data)
                    if final_prediction is not None:
                        if has_date:
                            st.success(f"预测第 {len(y_data) + 1} 天的对数收盘价: **{final_prediction:.6f}**")
                        else:
                            st.success(f"预测第 {len(y_data) + 1} 个数据点 (N+1): **{final_prediction:.6f}**")

                    st.markdown("---")
                    st.subheader("💾 下载预测结果")

                    download_data = {'y': predictions}
                    if has_date and test_dates and len(test_dates) == len(predictions):
                        download_data['date'] = test_dates

                    download_df = pd.DataFrame(download_data)

                    buffer = io.BytesIO()
                    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                        download_df.to_excel(writer, index=False, sheet_name='Sheet1')
                    buffer.seek(0)

                    st.download_button(
                        label="📥 下载测试集预测结果 (xlsx)",
                        data=buffer,
                        file_name="arima_predictions.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )

    except Exception as e:
        st.error(f"文件处理失败: {str(e)}")
        import traceback
        st.exception(e)