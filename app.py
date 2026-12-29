import base64
import io
import logging
import streamlit as st
from PIL import Image
from art import LOGO, botanical, illustration
from evidence import results, MODELS, ROOT, LABELS
from engine import InvalidImageError, decode, load, analyse, preview
from crops import (AUTO, OPTIONS, INDICES, CROPS, NAMES, DISPLAY, mismatch_warning,
                   percentage, ranked_indices, selection_text, uncertain_crop, shared_condition_note)
from guide import GUIDE, FIELDS, report

st.set_page_config(page_title="LeafSense AI | Intelligent Plant Health Detection", page_icon="🌱", layout="wide")
st.html(f"<style>{(ROOT/'style.css').read_text('utf-8-sig')}</style>")
state = st.session_state
state.setdefault('page','Home')
state.setdefault('history',[])
state.setdefault('revision',0)
load_model = st.cache_resource(load)
counts, scores, curves, matrices, samples = results()
source = "[PlantVillage subset](https://www.kaggle.com/datasets/emmarex/plantdisease) · emmarex on Kaggle"
warning = "Only tomato, potato and bell pepper leaves are supported. Other images can still get high scores. Confidence is uncalibrated. Confirm findings with a local agricultural specialist before treatment."


def photo(im, caption='', width='stretch'):
    buf = io.BytesIO()
    if isinstance(im, bytes):
        data = im
    else:
        im.save(buf, format='PNG')
        data = buf.getvalue()
    encoded = base64.b64encode(data).decode()
    st.html(f'<img alt="{caption}" style="width:100%;border-radius:15px" src="data:image/png;base64,{encoded}">')
    if caption:
        st.caption(caption)


def navigate(page):
    state.page = page
    state.pop('active',None)


def title(kicker, text):
    st.html(f'<div class="eyebrow">{kicker}</div><div class="title">{text}</div>')


def tiles(items):
    cards = ''.join(f'<div class="tile"><div class="eyebrow">{label}</div><b>{name}</b>{detail}</div>' for label,name,detail in items)
    st.html(f'<div class="tiles">{cards}</div>')


def home():
    with st.container(key="intro"):
        st.html(f"""{illustration(botanical(), 'botany')}<div class="eyebrow">Intelligent Plant Health Detection</div>
        <div class="heroTitle" role="heading" aria-level="1">A Healthier<br>Harvest Starts<br>With <em>a Leaf.</em></div>
        <div class="lede">Scan a leaf with AI to spot signs of disease, see what shaped the prediction and plan your next step.</div>""")
        st.button("Scan Your Plant", icon=":material/center_focus_strong:", on_click=navigate, args=('Scan',))
    metrics = [(f"{scores['ResNet50'][1]:.2%}",'PlantVillage test accuracy'),('3','Supported crops'),('12 + 3','Condition + healthy classes'),(f'{sum(counts.values()):,}','Unique dataset images')]
    st.html('<div class="stats">'+''.join(f'<div class="stat"><b>{v}</b>{k}</div>' for v,k in metrics)+'</div>')
    st.caption("Measured on 4,125 held-out images. Field performance may differ.")
    st.header("How it works")
    tiles([('01 / Input','Upload','Photograph one leaf in daylight or choose a saved image.'),
           ('02 / Vision','Analyse','ResNet50 compares visual patterns across all 15 classes.'),
           ('03 / Insights','Discover','Explore the closest matches, a heatmap and care guidance.')])
    st.header("Supported crops")
    tiles([(f'{CROPS.count(c)} classes',c,desc) for c,desc in zip(OPTIONS[1:],
        ['Blights, viruses, mites and more','Early and late blight','Bacterial spot'])])
    st.html('<div class="band"><b>Inside the prediction &nbsp; / &nbsp; Grad-CAM</b><br>Explore which regions influenced the top score. Bright areas can include the background, so check the original photo alongside the overlay.</div>')
    st.caption("Built with Python · TensorFlow · Keras · ResNet50 · Streamlit · Plotly")


def advice(i):
    for field, value in zip(FIELDS,GUIDE[NAMES[i]]):
        st.markdown(f"**{field}**  \n{value}")


def download(r, key):
    st.download_button("Download report",report(r),"LeafSense-report.html","text/html",
                       key=key,icon=":material/download:",on_click="ignore")


def show_result(r,image,heat):
    import plotly.graph_objects as go
    i,p = r['i'],r['p']
    crop = r.get('crop', AUTO)
    order = ranked_indices(p, crop)
    color = '#ba6a16' if p[i]<.7 else '#147453' if NAMES[i]=='Healthy' else '#b7432d'
    st.divider()
    title(f"{CROPS[i]} / Top match", NAMES[i])
    st.badge(selection_text(r), color='green', icon=':material/filter_center_focus:')
    if conflict := mismatch_warning(r):
        st.warning(conflict, icon=':material/warning:')
    if p[i]<.7:
        st.warning(uncertain_crop(r) or "Uncertain match · Below the 70% heuristic threshold. Retake in even light.")
    elif NAMES[i]=='Healthy':
        st.success("Healthy appearance predicted. Keep monitoring new growth.")
    else:
        st.error("Possible disease or pest damage. Check the signs below.")
    if note := shared_condition_note(r):
        st.caption(note)
    a,b = st.columns(2)
    precision = '.2e' if 0 < p[i] < 1e-6 else '.4f'
    fig = go.Figure(go.Indicator(mode='gauge+number',value=p[i]*100,
        number=dict(font=dict(size=32),suffix='%',valueformat=precision),title=dict(text='Model confidence'),
        gauge=dict(axis=dict(range=[0,100]),bar=dict(color=color),bgcolor='#e2eadf',borderwidth=0)))
    fig.update_layout(height=230,margin=dict(t=55,b=10,l=35,r=35))
    a.plotly_chart(fig,config={'displayModeBar':False})
    with b:
        st.subheader("Top three matches" if len(order) >= 3 else "Both Bell Pepper classes")
        for j in order[:3]:
            st.progress(min(1.,p[j]),text=f'{DISPLAY[j]} · {percentage(p[j])}')
        if crop != AUTO:
            st.caption("Scores retain their original share of all 15 classes.")
    st.caption(f"{r['date']} · {r['seconds']:.3f} s preprocessing and inference · ResNet50")
    download(r,'current')
    if crop != AUTO and len(order) > 3:
        with st.expander(f"All {len(order)} {crop} scores"):
            bars([DISPLAY[j] for j in order],[p[j] for j in order],True)
    with st.expander("All 15 probabilities" if crop == AUTO else "Compare all 15 probabilities across crops"):
        overall = ranked_indices(p)
        bars([DISPLAY[j] for j in overall],[p[j] for j in overall],True)
    st.header('Visual explanation')
    st.caption(f"Grad-CAM target · {DISPLAY[i]}")
    if heat is None:
        st.info("No usable positive Grad-CAM map for this scan.")
    else:
        opacity = st.slider("Heatmap opacity (%)",0,100,45)
        for col,im,caption in zip(st.columns(3),[image,heat,Image.blend(image,heat,opacity/100)],['Original','Grad-CAM','Overlay']):
            with col:
                photo(im,caption=caption,width='stretch')
        st.caption("Yellow and red indicate stronger positive contributions to this match than blue. The coarse map can highlight background features and cannot locate lesions precisely.")
    st.subheader("What to check")
    advice(i)


def crop_selector():
    crop = st.segmented_control(
        'Crop selection', OPTIONS, default=AUTO, required=True,
        key='crop_choice', width='stretch',
    )
    if crop == AUTO:
        st.caption("Auto Detect checks all 15 classes. The highest score identifies the likely crop and condition together.")
    else:
        st.caption(f"Manual Crop Selection · Ranking {len(INDICES[crop])} {crop} classes, "
                   "including healthy. Original model scores are preserved.")
    return crop


def scan():
    title("ResNet50 / Plant scanner","Scan your plant")
    crop = crop_selector()
    st.info(warning)
    a,b = st.columns(2)
    with a:
        mode = st.radio('Image source',['Upload','Camera'],horizontal=True)
        key = mode+str(state.revision)
        if mode=='Upload':
            file = st.file_uploader('Choose a leaf photo',['jpg','jpeg','png'],key=key)
        else:
            file = st.camera_input("Take a photo",key=key)
        st.caption("One leaf · Natural light · 10 MB or less · Images stay in session memory during analysis.")
    if file is None:
        state.pop('active',None)
        with b:
            st.html('<div class="band"><b>For a clearer scan</b><br>Place the leaf against a plain background. Fill the frame, keep the edges visible and avoid glare.</div>')
        return
    try:
        image = decode(file.getvalue())
        image_preview = preview(image)
    except InvalidImageError as exc:
        state.pop('active', None)
        st.error(str(exc))
        return
    except Exception:
        state.pop('active', None)
        logging.exception("Image processing failed before inference")
        st.error("The scanner is temporarily unavailable. Please try again in a moment.")
        return
    with b:
        photo(image_preview,caption='Leaf preview',width='stretch')
    # A changed crop or file must never inherit the previous scan's explanation.
    if state.get('active') and (state.active[0] != file.file_id or
                                state.active[1].get('crop', AUTO) != crop):
        state.pop('active')
    if a.button("Analyse leaf",type='primary',icon=":material/document_scanner:"):
        status = st.empty()
        status.html('<div class="run"></div>Analysing leaf patterns…')
        try:
            r,heat = analyse(load_model(),image,crop)
            state.history.insert(0,r)
            state.active = file.file_id,r,preview(image, heat) if heat else None
        except Exception:
            logging.exception('Scan failed')
            st.error("Analysis failed. Check the saved model and installed dependencies in the server log.")
            return
        finally:
            status.empty()
    if state.get('active') and state.active[0]==file.file_id:
        show_result(state.active[1], image_preview,state.active[2])


def library():
    title("Field guide / 15 classes","Disease library")
    a,b,c = st.columns([2,1,1])
    query = a.text_input('Search',placeholder='Try spots, mites or blight').strip().lower()
    crop = b.selectbox('Crop',['All crops',*sorted(OPTIONS[1:])])
    kind = c.selectbox('Status',['All','Healthy','Diseased or pest'])
    ids = [i for i,n in enumerate(NAMES) if crop in ('All crops',CROPS[i])
           and (kind=='All' or (kind=='Healthy')==(n=='Healthy'))
           and query in ' '.join([DISPLAY[i],LABELS[i],*GUIDE[n]]).lower()]
    st.caption(f"{len(ids)} matches · Sample photos from the notebook · "+source)
    grid = Image.open(io.BytesIO(base64.b64decode(samples)))
    for k,i in enumerate(ids):
        if k%3==0:
            cols = st.columns(3)
        with cols[k%3].container(border=True):
            x,y = 11+297*(i%5),27+295*(i//5)
            photo(grid.crop((x,y,x+264,y+264)),width='stretch')
            st.caption(CROPS[i].upper())
            st.subheader(NAMES[i])
            st.write(GUIDE[NAMES[i]][0])
            with st.expander("Field notes"):
                advice(i)
                st.caption(LABELS[i])
    st.markdown("[UC IPM tomato guide](https://ipm.ucanr.edu/agriculture/tomato/) · [University of Minnesota Extension](https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/disease-management/early-blight-in-tomato-and-potato)")


def bars(labels,values,percent=False):
    import plotly.graph_objects as go
    fig = go.Figure(go.Bar(x=values,y=labels,orientation='h',marker_color='#23835a',
                           text=[percentage(value) for value in values] if percent else values,
                           textposition='auto',hovertemplate='%{y} · %{text}<extra></extra>'))
    fig.update_yaxes(autorange='reversed',automargin=True)
    fig.update_xaxes(tickformat='.0%' if percent else ',d')
    fig.update_layout(height=540,margin=dict(t=10,b=25,l=0,r=12))
    st.plotly_chart(fig)


def analytics():
    import plotly.graph_objects as go
    title("Recorded notebook results","Model analytics")
    st.write("ResNet50 earned the highest validation accuracy (93.89%). The test split was reserved for evaluation. Precision, recall and F1 are macro averages.")
    fig = go.Figure()
    metrics = ['Validation accuracy','Test accuracy','Precision','Recall','F1']
    for name,color in zip(MODELS,['#b7cc79','#126045','#50ae92']):
        fig.add_bar(name=name,x=metrics,y=scores[name],marker_color=color,hovertemplate='%{x} %{y:.4%}')
    fig.update_layout(yaxis_tickformat='.0%',legend_orientation='h',margin=dict(t=10,b=0))
    st.plotly_chart(fig)
    st.dataframe({m:[f'{scores[n][i]:.2%}' for n in MODELS] for i,m in enumerate(metrics)} | {'Model':MODELS},column_order=['Model',*metrics],hide_index=True)
    name = st.selectbox("Inspect model",MODELS,index=1)
    for pair,metric in enumerate(['Accuracy','Loss']):
        f = go.Figure()
        for j,label,color in [(0,'Training','#177454'),(2,'Validation','#cb832b')]:
            f.add_scatter(x=list(range(1,len(curves[name])+1)),y=[e[pair+j] for e in curves[name]],name=label,line_color=color)
        if name!='Baseline CNN':
            f.add_vline(x=8.5,line_dash='dot',annotation_text='Fine-tuning')
        f.update_layout(title=metric,xaxis_title='Epoch',height=330,legend_orientation='h')
        st.plotly_chart(f)
    st.subheader("Class performance")
    photo(matrices[MODELS.index(name)],caption=f'{name} · True rows vs predicted columns',width='stretch')
    st.caption("Diagonal entries count correct predictions. Per-class precision, recall and F1 CSVs were saved outside the notebook and are unavailable here.")
    st.header("Dataset distribution")
    st.write("20,638 original images · 14 exact duplicates removed · 20,624 retained")
    tiles([('60%','12,374','Training'),('20%','4,125','Validation'),('20%','4,125','Testing')])
    bars(DISPLAY,[counts[l] for l in LABELS])


def clear():
    state.history.clear()
    state.pop('active',None)
    state.revision += 1


def history():
    title("Current session","Scan history")
    if not state.history:
        st.info("No scans in this session yet.")
        st.button('Scan Your Plant',on_click=navigate,args=('Scan',))
        return
    st.caption("Only results are kept here. Download a report before refreshing the tab.")
    st.button('Clear history',on_click=clear)
    for k,r in enumerate(state.history):
        with st.container(border=True):
            st.caption(f"{r['date']} · {selection_text(r)}")
            st.subheader(f"{DISPLAY[r['i']]} · {percentage(r['p'][r['i']])}")
            if conflict := mismatch_warning(r) or uncertain_crop(r):
                st.warning(conflict, icon=':material/warning:')
            download(r,f'report{k}')


def about():
    title("P Siddhartha / About","Automated Plant Disease Detection Using Deep Learning and Cloud Deployment.")
    st.write("Leaf symptoms can look alike. This project compares three image classifiers to help growers screen a photo and identify what to inspect next.")
    st.markdown("**Dataset** · "+source+" · 15 classes. Exact duplicate removal preceded a stratified 60/20/20 split.")
    st.subheader("From pixels to scores")
    st.write("TensorFlow resizes RGB to 224 × 224 and scales to [0, 1]. Training used horizontal and vertical flips, rotation, zoom and brightness changes. The deployed network restores the 255 scale, reverses RGB to BGR and subtracts ImageNet means internally.")
    st.write("The baseline stacks 32, 64 and 128 filter convolutions with max pooling, then another 128-filter convolution. The transfer models use ImageNet ResNet50 and EfficientNetB0 backbones. All use global average pooling, 25% dropout and a softmax head.")
    st.write("After frozen-backbone training, fine-tuning targeted the final 30 layers with batch normalization frozen. Validation accuracy determined which checkpoint to retain. The Analytics page compares held-out scores and confusion matrices.")
    st.subheader("Explainability and deployment")
    st.write("Grad-CAM averages gradients of the top score over the final spatial features. Streamlit caches the Keras model on the server. Pillow handles image display and Plotly renders charts. Community Cloud can serve the app from GitHub.")
    st.warning(warning)
    st.write("Controlled backgrounds and possible near-duplicates limit generalization. Future work includes external field trials, confidence calibration and testing rejection of unsupported inputs.")


pages = {'Home':home,'Scan':scan,'Library':library,'Analytics':analytics,'History':history,'About':about}
with st.container(horizontal=True,vertical_alignment='center',horizontal_alignment='distribute'):
    with st.container(width=206):
        st.html(f'<div class="brand">{illustration(LOGO, "mark")} LeafSense <span>AI</span></div>')
    with st.container(horizontal=True,width='content',key='menu'):
        for page in pages:
            st.button(page,type='primary' if page==state.page else 'secondary',on_click=navigate,args=(page,))
pages[state.page]()
st.divider()
st.caption("LeafSense AI   /   Intelligent Plant Health Detection   ·   Developed by P Siddhartha   ·   Educational screening only")
