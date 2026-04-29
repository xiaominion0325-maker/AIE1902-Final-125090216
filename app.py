from flask import Flask, render_template, request, jsonify, session, send_file
import pandas as pd
import os
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import io
import json

app = Flask(__name__)
app.secret_key = 'secret_key_for_session'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

def arima_predict(data):
    try:
        data_array = np.array(data, dtype=float)
        model = ARIMA(data_array, order=(1, 1, 1))
        model_fit = model.fit()
        forecast = model_fit.forecast(steps=1)
        return forecast[0]
    except Exception as e:
        print(f"ARIMA预测出错: {e}")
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
        print(f"滚动预测出错: {e}")
        return None, None, None, None

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'success': False, 'message': '没有选择文件'})
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'success': False, 'message': '没有选择文件'})
    
    if not file.filename.endswith('.xlsx'):
        return jsonify({'success': False, 'message': '请上传xlsx格式的文件'})
    
    try:
        df = pd.read_excel(file, sheet_name='Sheet1')
        
        if 'y' not in df.columns:
            return jsonify({'success': False, 'message': 'Sheet1中必须包含名为"y"的列'})
        
        y_data = df['y'].tolist()
        
        if len(y_data) < 25:
            return jsonify({'success': False, 'message': '数据量太少，至少需要25条数据进行滚动预测'})
        
        date_data = None
        has_date = False
        test_dates = None
        if 'date' in df.columns:
            date_data = df['date'].astype(str).tolist()
            has_date = True
        
        predictions, actual_values, train_length, test_length = rolling_forecast(y_data)
        
        all_predictions = None
        all_actual = None
        
        if predictions is not None:
            all_predictions = [float(p) if p is not None else None for p in predictions]
            all_actual = actual_values
            
            if has_date and date_data:
                test_dates = date_data[train_length:]
        
        final_prediction = arima_predict(y_data)
        
        if final_prediction is not None:
            return jsonify({
                'success': True,
                'message': f'文件上传成功！共 {len(y_data)} 条数据{"，包含日期信息" if has_date else ""}',
                'data_length': len(y_data),
                'sample_data': y_data[:5] if len(y_data) > 5 else y_data,
                'prediction': float(final_prediction),
                'prediction_index': len(y_data) + 1,
                'has_date': has_date,
                'sample_dates': date_data[:5] if has_date and date_data else None,
                'has_rolling': predictions is not None,
                'train_length': train_length,
                'test_length': test_length,
                'predictions': all_predictions,
                'actual_values': all_actual,
                'test_dates': test_dates
            })
        else:
            return jsonify({
                'success': True,
                'message': f'文件上传成功！共 {len(y_data)} 条数据{"，包含日期信息" if has_date else ""}，但预测失败',
                'data_length': len(y_data),
                'sample_data': y_data[:5] if len(y_data) > 5 else y_data,
                'prediction': None,
                'has_date': has_date,
                'sample_dates': date_data[:5] if has_date and date_data else None,
                'has_rolling': False
            })
    
    except Exception as e:
        return jsonify({'success': False, 'message': f'文件处理失败: {str(e)}'})

@app.route('/download_predictions', methods=['POST'])
def download_predictions():
    try:
        predictions_json = request.form.get('predictions_json', '')
        has_date = request.form.get('has_date', 'false').lower() == 'true'
        test_dates_json = request.form.get('test_dates_json', '')
        
        if not predictions_json:
            return jsonify({'success': False, 'message': '没有找到预测数据'})
        
        predictions = json.loads(predictions_json)
        test_dates = json.loads(test_dates_json) if test_dates_json else None
        
        if has_date and test_dates and len(test_dates) == len(predictions):
            df = pd.DataFrame({
                'date': test_dates,
                'y': predictions
            })
        else:
            df = pd.DataFrame({
                'y': predictions
            })
        
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], 'arima_predictions.xlsx')
        df.to_excel(output_path, index=False, sheet_name='Sheet1')
        
        print(f"Excel file saved to: {output_path}")
        print(f"File exists: {os.path.exists(output_path)}")
        print(f"File size: {os.path.getsize(output_path)} bytes")
        
        return send_file(
            output_path,
            download_name='arima_predictions.xlsx',
            as_attachment=True,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )
    except Exception as e:
        print(f"Download error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'message': f'下载失败: {str(e)}'})

@app.route('/get_data', methods=['GET'])
def get_data():
    if 'stock_data' in session:
        return jsonify({
            'success': True,
            'data': session['stock_data'],
            'length': session['data_length'],
            'prediction': session.get('prediction', None),
            'has_date': session.get('has_date', False),
            'date_data': session.get('date_data', None),
            'predictions': session.get('predictions', None),
            'actual_values': session.get('actual_values', None),
            'train_length': session.get('train_length', None),
            'test_length': session.get('test_length', None)
        })
    else:
        return jsonify({'success': False, 'message': '没有找到存储的数据'})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)