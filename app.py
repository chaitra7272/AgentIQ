import streamlit as st
import pandas as pd
import pymupdf
from google import genai
from google.genai import types
import json, os

from cleaning import sanitize_plan, clean_frame
from retrieval import chunk_pages, embed_texts, top_k
from media import prepare_image
from store import doc_hash, load_document, save_document, save_query

st.set_page_config(page_title='AgentIQ', page_icon='🤖', layout='wide')
st.title('AgentIQ')
st.caption('One workspace for structured data, grounded document Q&A, and media analysis.')
key = st.sidebar.text_input('Gemini API key', type='password', value=os.getenv('GEMINI_API_KEY',''))
model = st.sidebar.text_input('Gemini model', 'gemini-2.5-flash')
page = 'Workspace'
def client():
    if not key: raise ValueError('Enter your Gemini API key in the sidebar.')
    return genai.Client(api_key=key)
def ask(prompt, media=None):
    with client() as ai:
        return ai.models.generate_content(model=model, contents=[prompt, media] if media else prompt).text

st.sidebar.caption('Key is held in this session only.')
if st.sidebar.button('Verify Gemini key'):
    try:
        with client() as ai:
            ai.models.generate_content(model=model, contents='Reply only: Connected')
        st.sidebar.success('Gemini connection verified.')
    except Exception as exc:
        st.sidebar.error(f'Gemini check failed: {exc}')

def flow(slot, steps, done, failed=None):
    """Draw a left-to-right stepper into `slot`: steps before `done` are complete, step `done` is running."""
    with slot.container():
        cols = st.columns(len(steps))
        for i, (c, name) in enumerate(zip(cols, steps)):
            if failed == i: icon, state = '❌', 'failed'
            elif i < done: icon, state = '✅', 'done'
            elif i == done: icon, state = '⏳', 'running'
            else: icon, state = '⚪', 'waiting'
            c.markdown(f'**{icon} {i+1}. {name}**  \n:gray[{state}]')
        st.progress(min(done, len(steps)) / len(steps))

PIPE_STEPS = ['Upload CSV', 'Inspect', 'Plan (Gemini)', 'Clean', 'Validate', 'Report']
RAG_STEPS = ['Upload PDF', 'Read & chunk', 'Embed document', 'Embed question', 'Rank pages', 'Answer']
MM_STEPS = ['Upload', 'Prepare input', 'Send to Gemini', 'Answer']

def clean_agent(df, logs, tick=lambda i: None):
    tick(1)
    profile = {'rows':len(df),'columns':list(df.columns),'missing':df.isna().sum().to_dict(),'duplicates':int(df.duplicated().sum()),'types':df.dtypes.astype(str).to_dict()}
    logs.append(('Inspection agent', profile))
    tick(2)
    prompt = 'Choose a conservative cleaning plan for this dataset profile. Return JSON only. Never invent values. Allowed keys: drop_duplicates (boolean), trim_whitespace (boolean), drop_empty_rows (boolean). Profile: '+json.dumps(profile)
    with client() as ai:
        response=ai.models.generate_content(model=model,contents=prompt,config=types.GenerateContentConfig(response_mime_type='application/json'))
    plan=sanitize_plan(json.loads(response.text))
    logs.append(('Cleaning agent: selected tools',plan))
    tick(3)
    out,report=clean_frame(df,plan)
    logs.append(('Cleaning steps',report))
    tick(4)
    metrics={'original_rows':len(df),'cleaned_rows':len(out),'remaining_duplicates':int(out.duplicated().sum()),'remaining_missing':out.isna().sum().to_dict(),'outlier_counts':report['outliers']}
    logs.append(('Validation agent',metrics))
    tick(5)
    report_text=ask('You are a data quality reporting agent. Interpret these measured metrics, explain remaining issues and recommend next steps without claiming unperformed work: '+json.dumps(metrics))
    logs.append(('Reporting agent',report_text))
    return out,logs

def index_document(data, api_key, name, tick=lambda i: None):
    """Return (hash, chunks, matrix, was_stored). Embeds and saves only the first time a PDF is seen."""
    h=doc_hash(data)
    stored=load_document(h)
    tick(1)
    if stored: return (h,*stored,True)
    pages=[]
    with pymupdf.open(stream=data,filetype='pdf') as doc:
        for i,p in enumerate(doc):
            pages.append((i+1,p.get_text()))
    chunks=chunk_pages(pages)
    if not chunks: raise ValueError('No extractable text. Use a text-based PDF; OCR is not included.')
    tick(2)
    with genai.Client(api_key=api_key) as ai:
        matrix=embed_texts(ai,[t for _,t in chunks],'RETRIEVAL_DOCUMENT')
    save_document(h,name,chunks,matrix)
    return h,chunks,matrix,False

if page=='Workspace':
    st.header('AgentIQ workspace')
    f=st.file_uploader('Upload a file', type=['csv','pdf','png','jpg','jpeg','webp','wav','mp3','mp4'])
    q=st.text_area('Question or task', placeholder='Ask a question about your PDF or media, or describe the CSV task.', height=90)
    if f:
        st.success(f'File ready ? {f.name} ? {f.size / 1024:.1f} KB')
        ext=f.name.rsplit('.',1)[-1].lower()
        if ext=='csv':
            st.caption('Route: data cleaning and validation')
            df=pd.read_csv(f); st.dataframe(df.head(20))
            if st.button('Run data pipeline',type='primary'):
                try:
                    out, logs=clean_agent(df,[])
                    st.dataframe(out)
                    for name,result in logs:
                        with st.expander(name): st.json(result) if isinstance(result,dict) else st.write(result)
                    st.download_button('Download cleaned CSV',out.to_csv(index=False),'cleaned.csv','text/csv')
                except Exception as e: st.error(str(e))
        elif ext=='pdf':
            st.caption('Route: recursive chunking, dense embeddings, retrieval grounded answers')
            if q and st.button('Retrieve and answer',type='primary'):
                try:
                    h,chunks,matrix,cached=index_document(f.getvalue(),key,f.name)
                    with genai.Client(api_key=key) as ai: qv=embed_texts(ai,[q],'RETRIEVAL_QUERY')[0]
                    ranked=top_k(qv,matrix,4); context='\n'.join(f'[Page {chunks[i][0]}] {chunks[i][1]}' for i,_ in ranked)
                    st.write(ask('Answer from excerpts only and cite pages. Question: '+q+'\n'+context))
                    st.caption(f'{len(chunks)} chunks; embedding cache: {cached}')
                except Exception as e: st.error(str(e))
        else:
            st.caption('Route: native image/audio/video understanding via Gemini multimodal input')
            if ext in ('png','jpg','jpeg','webp'):
                try:
                    prepared=prepare_image(f.getvalue()); st.image(prepared[0],width=350)
                    for note in prepared[2]: st.warning(note)
                    part=types.Part.from_bytes(data=prepared[0],mime_type=prepared[1])
                except Exception as e: st.error(str(e)); part=None
            else:
                if ext in ('wav','mp3'): st.audio(f)
                part=types.Part.from_bytes(data=f.getvalue(),mime_type=f.type)
            if st.button('Analyze media',type='primary'):
                try: st.write(ask(q or 'Describe and analyze this media.',part))
                except Exception as e: st.error(str(e))
