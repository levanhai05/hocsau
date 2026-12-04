import difflib,html,io,json,re,unicodedata
from pathlib import Path
import streamlit as st
import pandas as pd
from docx import Document
from models import load
from PIL import Image, ImageOps, ImageFont, ImageDraw
import numpy as np
import hashlib
st.set_page_config(page_title='VietSpell AI',page_icon='✍️',layout='wide')
st.markdown('''<style>.stApp{background:#f5f7fb;color:#17233b} [data-testid="stSidebar"]{background:#e7eef9} h1,h2,h3{color:#183b70} .stButton button{border-radius:10px} .stTextArea textarea{font-size:16px}</style>''',unsafe_allow_html=True)
st.title('✍️ VietSpell AI');st.caption('Phát hiện và sửa chính tả tiếng Việt • Deep Learning')
@st.cache_resource
def get_model(name):return load(name)
with st.sidebar:
    st.header('Cấu hình');name=st.selectbox('Mô hình',['byt5','transformer','bartpho']);st.caption('Điểm tin cậy là trung bình nhân xác suất token, chưa hiệu chuẩn.');st.info('Cần checkpoint đã huấn luyện trước khi sử dụng.')
if 'history' not in st.session_state:st.session_state.history=[]
if 'result' not in st.session_state:st.session_state.result=None
if 'source' not in st.session_state:st.session_state.source=''
if 'file_key' not in st.session_state:st.session_state.file_key=None

@st.cache_resource
def get_ocr():
    import easyocr
    return easyocr.Reader(['vi', 'en'], gpu=False)

def extract_image(image):
    image = ImageOps.exif_transpose(image).convert('RGB')
    image.thumbnail((2400, 2400))
    lines = get_ocr().readtext(np.asarray(image), detail=0, paragraph=True, mag_ratio=1.5, low_text=0.3, text_threshold=0.5)
    return unicodedata.normalize('NFC', '\n'.join(lines).strip())

def text_to_png(text,width=1200,size=28,pad=40):
    font=None
    for n in ('arial.ttf','Arial.ttf','DejaVuSans.ttf','NotoSans-Regular.ttf'):
        try:font=ImageFont.truetype(n,size);break
        except OSError:pass
    if font is None:font=ImageFont.load_default()
    lines=[]
    for para in text.split('\n'):
        cur=''
        for w in para.split(' '):
            t=(cur+' '+w).strip()
            if cur and font.getlength(t)>width-2*pad:lines.append(cur);cur=w
            else:cur=t
        lines.append(cur)
    lh=int(size*1.5);img=Image.new('RGB',(width,2*pad+lh*max(1,len(lines))),'white');d=ImageDraw.Draw(img)
    for i,l in enumerate(lines):d.text((pad,pad+i*lh),l,font=font,fill='#17233b')
    buf=io.BytesIO();img.save(buf,'PNG');return buf.getvalue()

def correct(text,model):
    parts=re.split(r'(\n+|(?<=[.!?])\s+)',text);out=[];scores=[]
    for part in parts:
        if not part.strip():out.append(part);continue
        leading=part[:len(part)-len(part.lstrip())];trailing=part[len(part.rstrip()):];core=part.strip()
        if len(core.encode())>510:raise ValueError('Một câu vượt 510 byte. Hãy chia thành câu ngắn hơn.')
        pred,score=model.predict(core);out.append(leading+pred.strip()+trailing);scores.append(score)
    return ''.join(out),sum(scores)/max(1,len(scores))

def diff(s,t):
    a=re.findall(r'\S+|\s+',s);b=re.findall(r'\S+|\s+',t);left=[];right=[];changes=[];offset=0
    for op,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
        x=''.join(a[i:j]);y=''.join(b[k:l]);xx=html.escape(x);yy=html.escape(y)
        if op=='equal':left.append(xx);right.append(yy)
        else:
            left.append(f'<mark style="background:#fee2e2;color:#991b1b">{xx}</mark>');right.append(f'<mark style="background:#dcfce7;color:#166534">{yy}</mark>');changes.append({'Vị trí ký tự (từ 1)':offset+1,'Gốc':x,'Đề xuất':y,'Loại':{'replace':'Thay thế','insert':'Thêm','delete':'Xóa'}[op]})
        offset+=len(x)
    return ''.join(left),''.join(right),changes

tab,stats,hist=st.tabs(['Kiểm tra văn bản','Thực nghiệm','Lịch sử'])
with tab:
    st.subheader('Nguồn văn bản')
    mode=st.radio('Chọn cách nhập', ['Nhập thủ công', 'Tải tài liệu', 'Tải hình ảnh'], horizontal=True)
    if mode=='Tải tài liệu':
        f=st.file_uploader('Tải TXT hoặc DOCX',type=['txt','docx'],key='doc_upload')
        if f:
            key=hashlib.sha256(f.getvalue()).hexdigest()
            if key!=st.session_state.file_key:
                try:
                    st.session_state.source=f.getvalue().decode('utf-8-sig') if f.name.lower().endswith('.txt') else '\n'.join(p.text for p in Document(io.BytesIO(f.getvalue())).paragraphs)
                    st.session_state.file_key=key
                    st.session_state.result=None
                except Exception as e:st.error(str(e))
    elif mode=='Tải hình ảnh':
        st.caption('OCR tiếng Việt và tiếng Anh chạy trên CPU. Lần đầu cần tải trọng số OCR. Ảnh chữ in rõ nét cho kết quả tốt hơn.')
        f=st.file_uploader('Chọn ảnh chứa văn bản',type=['png','jpg','jpeg','webp'],key='image_upload')
        if f:
            try:
                if f.size>10*1024*1024:raise ValueError('Ảnh tối đa 10 MB.')
                with Image.open(io.BytesIO(f.getvalue())) as im:
                    if im.width*im.height>25_000_000:raise ValueError('Ảnh vượt 25 megapixel.')
                    image=ImageOps.exif_transpose(im).convert('RGB')
                preview=image.copy();preview.thumbnail((900,900))
                st.image(preview,caption='Ảnh gốc',use_container_width=True)
                if st.button('Trích xuất văn bản từ ảnh',key='ocr_button'):
                    with st.spinner('Đang nhận dạng chữ bằng OCR...'):
                        extracted=extract_image(image)
                    if extracted:
                        st.session_state.source=extracted
                        st.session_state.file_key=None
                        st.session_state.result=None
                        st.success('Đã trích xuất văn bản. Bạn có thể chỉnh sửa bên dưới trước khi kiểm tra chính tả.')
                    else:st.warning('Không nhận dạng được chữ. Hãy thử ảnh rõ nét hơn.')
            except ImportError:st.error('Thiếu thư viện OCR. Hãy cài easyocr trong môi trường .venv.')
            except Exception as e:st.error(f'Không thể đọc ảnh hoặc nhận dạng chữ: {e}')
    source=st.text_area('Văn bản gốc',key='source',height=180)
    if st.button('Kiểm tra và sửa chính tả',type='primary'):
        if not source.strip():st.warning('Hãy nhập văn bản.')
        elif len(source)>10000:st.warning('Tối đa 10.000 ký tự mỗi lượt.')
        else:
            st.session_state.result=None
            try:
                with st.spinner('Đang dự đoán...'):
                    s=unicodedata.normalize('NFC',source);t,c=correct(s,get_model(name));a,b,changes=diff(s,t);r=dict(source=s,target=t,confidence=c,model=name,changes=changes);st.session_state.result=r;st.session_state.history.insert(0,r);st.session_state.history=st.session_state.history[:30]
            except Exception as e:st.error(f'Không thể dự đoán: {e}. Kiểm tra checkpoint và độ dài câu.')
    r=st.session_state.result
    if r:
        a,b,changes=diff(r['source'],r['target']);cols=st.columns(3);cols[0].metric('Vùng thay đổi',len(changes));cols[1].metric('Điểm dự đoán',f"{r['confidence']:.1%}");cols[2].metric('Mô hình',r['model']);x,y=st.columns(2)
        for col,title,content in [(x,'Văn bản gốc',a),(y,'Văn bản đề xuất',b)]:
            with col:st.subheader(title);st.markdown(f'<div style="white-space:pre-wrap;background:white;color:#17233b;padding:18px;border-radius:12px;overflow-wrap:anywhere">{content}</div>',unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(changes),use_container_width=True);st.code(r['target'],language=None);st.caption('Dùng nút sao chép trên khung kết quả. Kiểm tra lại trước khi sử dụng.')
        st.download_button('Tải TXT',r['target'].encode(),'vietspell.txt');doc=Document();_=[doc.add_paragraph(p) for p in r['target'].splitlines()];buf=io.BytesIO();doc.save(buf);st.download_button('Tải DOCX',buf.getvalue(),'vietspell.docx')
        if mode=='Tải hình ảnh':st.download_button('Lưu ảnh kết quả (PNG)',text_to_png(r['target']),'vietspell.png','image/png')
with stats:
    metrics=[]
    for m in ['transformer','byt5','bartpho']:
        p=Path(f'results/{m}_metrics.json');h=Path(f'results/{m}_history.json')
        if p.exists():metrics.append({'model':m,**json.loads(p.read_text())})
        if h.exists():st.subheader(m);st.line_chart(pd.DataFrame(json.loads(h.read_text())).set_index('epoch'))
        e=Path(f'results/{m}_errors.json')
        if e.exists():
            with st.expander(f'Phân tích lỗi {m}'):st.dataframe(pd.DataFrame(json.loads(e.read_text(encoding='utf8'))).head(100))
    if metrics:
        df=pd.DataFrame(metrics).set_index('model');st.dataframe(df);st.bar_chart(df[['sentence_accuracy','detection_f1','correction_f1','CER','WER']])
    else:st.info('Chưa có kết quả thực nghiệm. Chạy train.py và evaluate.py.')
with hist:
    if st.button('Xóa lịch sử'):st.session_state.history=[];st.session_state.result=None;st.rerun()
    for i,r in enumerate(st.session_state.history):
        with st.expander(f"{i+1}. {r['model']} — {r['source'][:70]}"):st.write(r['source']);st.write(r['target'])