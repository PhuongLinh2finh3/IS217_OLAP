"""Compact Streamlit interface for existing IS217 model artifacts."""
import os
from pathlib import Path
from html import escape
import joblib
import pandas as pd
import streamlit as st
from train_upgrade import FEATURES, prepare

st.set_page_config(page_title='NYC Taxi Intelligence', page_icon='🚕', layout='wide')
ROOT = Path(__file__).resolve().parent
run = ROOT / 'runs' / os.environ.get('TAXI_RUN', 'august_v2')

st.markdown('''<style>
.block-container {max-width:1080px;padding-top:2.1rem;padding-bottom:1.4rem;}
.taxi-header {display:flex;align-items:center;gap:14px;padding:13px 0 15px;border-bottom:1px solid #dddcd6;margin-bottom:5px;}
.taxi-logo {background:#ffcf48;color:#20262e;display:flex;align-items:center;justify-content:center;width:49px;height:49px;border-radius:13px;font-size:29px;flex-shrink:0;}
.taxi-header h1 {font-size:clamp(24px,3vw,32px);line-height:1.15;letter-spacing:-.7px;margin:0;padding:0;}
.taxi-header p {font-size:13px;margin:5px 0 0;color:#67717c;}
.fare-card {background:#ffcf48;color:#20262e;border-radius:15px;padding:20px 22px;}
.fare-card .label {font-weight:650;font-size:13px;}
.fare-card .amount {font-size:clamp(32px,5vw,49px);line-height:1.15;font-weight:800;letter-spacing:-1.4px;margin:9px 0;}
.fare-card .note {font-size:12px;color:#514725;}
.route {padding:12px 0;font-size:14px;line-height:1.55;}
.route small {display:block;color:#66717d;font-size:12px;margin-top:5px;}
[data-testid="stMetric"] {border:1px solid #e4e3dd;border-radius:10px;padding:10px 12px;background:#fff;}
[data-testid="stMetricValue"] {font-size:clamp(23px,3vw,30px);}
[data-testid="stHeader"] {background:transparent;}
</style>''', unsafe_allow_html=True)

if not (run / 'COMPLETE.txt').is_file():
    st.error(f'Không tìm thấy lần chạy đã hoàn thành: {run.name}')
    st.stop()

ORDER = ['distance', 'linear_full', 'lightgbm', 'native', 'rf']
LABELS = {'distance':'Linear Regression (Distance)', 'linear_full':'Linear Regression (Full)',
          'lightgbm':'LightGBM', 'native':'LightGBM Native', 'rf':'Random Forest'}
RATES = {1:'Standard rate', 2:'JFK', 3:'Newark', 4:'Nassau / Westchester',
         5:'Negotiated fare', 6:'Group ride', 99:'Unknown'}
DAYS = ['Thứ 2','Thứ 3','Thứ 4','Thứ 5','Thứ 6','Thứ 7','Chủ nhật']
files = {k:run/'models'/f'{k}.joblib' for k in ORDER if (run/'models'/f'{k}.joblib').is_file()}
if not files:
    st.error('Không tìm thấy model đã lưu.')
    st.stop()
keys = list(files)
default = keys.index('native') if 'native' in keys else 0

@st.cache_resource(max_entries=2)
def load_model(path, modified):
    return joblib.load(path)

@st.cache_data
def read_csv(path, modified):
    return pd.read_csv(path)

def read(path):
    return read_csv(str(path), path.stat().st_mtime_ns)

def bundle_for(key):
    path = files[key]
    return load_model(str(path), path.stat().st_mtime_ns)

scores = read(run/'results_comparison.csv')
zones = {}
if (run/'dim_location.csv').exists():
    z = read(run/'dim_location.csv')
    zones = {int(r.LocationID):f'{r.Borough} · {r.Zone}' for r in z.itertuples()}

def zone_label(x):
    return zones.get(int(x), f'Zone {int(x)}')

def options_for(bundle, column):
    return sorted(bundle['train_values'][column], key=zone_label if 'Location' in column else None)

def idx(values, preferred):
    return values.index(preferred) if preferred in values else 0

def predict(bundle, row):
    x = row[FEATURES].copy()
    x['trip_distance'] = x['trip_distance'].astype('float32')
    for col in FEATURES[1:]:
        x[col] = x[col].astype('int32')
    return float(bundle['model'].predict(prepare(x, bundle['categories']))[0])

st.markdown('''<div class="taxi-header"><div class="taxi-logo">🚕</div><div>
<h1>NYC Taxi Intelligence</h1><p>Ước lượng cước Taxi Vàng · New York</p></div></div>''', unsafe_allow_html=True)
if run.name.startswith('smoke'):
    st.warning('Dữ liệu chạy thử, không phải kết quả chính thức.')
mode = st.radio('Chức năng', ['Ước lượng cước', 'Kiểm chứng thực tế'], horizontal=True, label_visibility='collapsed')
key = st.selectbox('Mô hình', keys, index=default, format_func=lambda k:LABELS[k], key='model_'+mode)
b = bundle_for(key)
if b.get('quick') and not run.name.startswith('smoke'):
    st.warning('Model đang dùng thuộc lần chạy thử.')

if mode == 'Ước lượng cước':
    left, right = st.columns([1.25, 1], gap='medium')
    with left:
        pu_opts = options_for(b,'PULocationID')
        do_opts = options_for(b,'DOLocationID')
        rates = options_for(b,'RatecodeID')
        with st.form('fare_'+key, border=False):
            pu = st.selectbox('Điểm đón khách', pu_opts, index=idx(pu_opts,161), format_func=zone_label)
            do = st.selectbox('Điểm trả khách', do_opts, index=idx(do_opts,236), format_func=zone_label)
            a,c = st.columns(2)
            distance = a.number_input('Quãng đường (mile)', min_value=.01,max_value=100.,value=3.5,step=.1)
            passengers = c.number_input('Số hành khách', min_value=1,max_value=6,value=2,step=1)
            a,c = st.columns(2)
            hour = a.selectbox('Giờ đón',list(range(24)),index=18,format_func=lambda h:f'{h:02d}:00')
            day = c.selectbox('Thứ trong tuần',list(range(7)),format_func=lambda d:DAYS[d])
            rate = st.selectbox('Biểu giá',rates,index=idx(rates,1),format_func=lambda x:RATES.get(x,str(x)))
            submitted = st.form_submit_button('Ước lượng giá cước',type='primary',use_container_width=True)
        if submitted:
            peak = int(7<=hour<=9 or 17<=hour<=19)
            x = pd.DataFrame([[distance,pu,do,hour,day,peak,rate,passengers]],columns=FEATURES)
            st.session_state['last_fare'] = dict(run=run.name, key=key, pred=predict(b,x), pu=pu, do=do,
                                                   distance=distance, passengers=passengers, hour=hour, day=day, rate=rate)
    with right:
        result = st.session_state.get('last_fare')
        if result and result['key']==key and result['run']==run.name:
            amount = f"${result['pred']:,.2f}"
            detail = 'Kết quả cho lần nhập gần nhất · chưa gồm tip'
        else:
            result = None
            amount = '—'
            detail = 'Nhập thông tin chuyến đi để tính cước.'
        st.markdown(f'<div class="fare-card"><div class="label">Cước ước lượng (USD)</div><div class="amount">{amount}</div><div class="note">{detail}</div></div>',unsafe_allow_html=True)
        if result:
            st.markdown(f'<div class="route"><b>{escape(zone_label(result["pu"]))} → {escape(zone_label(result["do"]))}</b><small>{result["distance"]:.2f} mile · {DAYS[result["day"]]} · {result["hour"]:02d}:00 · {result["passengers"]} khách · {escape(RATES.get(result["rate"],str(result["rate"])))}</small></div>',unsafe_allow_html=True)
            if result['pred']<0 or result['pred']>500:
                st.warning('Kết quả nằm ngoài miền cước huấn luyện.')
        a,c=st.columns(2)
        a.metric('MAE trên Test',f'${b["metrics"]["MAE"]:.2f}')
        c.metric('RMSE trên Test',f'${b["metrics"]["RMSE"]:.2f}')
        st.caption('Cước + phụ phí, không gồm tip. Quãng đường và biểu giá do người dùng nhập; chưa kiểm chứng dự báo trước chuyến đi. MAE/RMSE là sai số trên toàn bộ Test, không phải khoảng sai số của riêng chuyến này.')
        if key=='distance':
            st.caption('Baseline Distance chỉ sử dụng quãng đường.')
else:
    sample_path=run/f'sample_{key}.csv'
    if not sample_path.exists():
        st.warning('Không tìm thấy chuyến đi mẫu của mô hình này.')
    else:
        s=read(sample_path)
        i=st.selectbox('Chọn chuyến đi trong tập Test',range(len(s)),format_func=lambda j:f"#{j+1:02d} · {zone_label(s.iloc[j].PULocationID)} → {zone_label(s.iloc[j].DOLocationID)} · {s.iloc[j].trip_distance:.2f} mile",key='sample_'+key)
        row=s.iloc[[i]]; r=row.iloc[0]
        actual=float(r.ActualFare); pp=predict(b,row); saved=float(r.PredictedFare)
        a,c,d=st.columns(3)
        a.metric('Cước thực tế',f'${actual:.2f}'); c.metric('Dự đoán lại',f'${pp:.2f}'); d.metric('Sai số tuyệt đối',f'${abs(pp-actual):.2f}')
        if abs(pp-saved)<1e-4:
            st.success('Kết quả khớp với dự đoán đã lưu.')
        else:
            st.error('Dự đoán lại không khớp; kiểm tra model và thư viện.')
        st.markdown(f'**{zone_label(r.PULocationID)} → {zone_label(r.DOLocationID)}**')
        st.caption(f'{r.trip_distance:.2f} mile · {DAYS[int(r.Weekday)]} · {int(r.Hour):02d}:00 · {int(r.passenger_count)} khách · {RATES.get(int(r.RatecodeID),str(r.RatecodeID))}')
        st.caption(f"TripKey: {r.get('TripKey','N/A')} · Ngày đón: {r.get('PickupDate','N/A')}")
        with st.expander('Xem dữ liệu chuyến đi'):
            st.dataframe(row,hide_index=True,use_container_width=True)

with st.expander('Kết quả đánh giá mô hình'):
    st.caption(f'{len(scores)} cấu hình · {int(scores.n_test.iloc[0]):,} chuyến Test mỗi cấu hình')
    st.dataframe(scores[['Model','MAE','RMSE','R2']].round(4),hide_index=True,use_container_width=True)
    if 'rf' not in files and 'Random Forest' in scores.Model.values:
        st.caption('Random Forest có kết quả đánh giá nhưng chưa có model lưu để dự đoán trực tiếp.')
    st.download_button('Tải bảng kết quả CSV',data=(run/'results_comparison.csv').read_bytes(),file_name='results_comparison.csv',mime='text/csv')
st.caption('IS217.R11 · Kho dữ liệu và OLAP · NYC Yellow Taxi')
