import streamlit as st
import json
import jieba
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from transformers import pipeline
import hanlp

st.set_page_config(page_title="情感分析系统", layout="wide")
st.title("文本情感抽取与分析系统")

with open("data.json","r",encoding="utf-8") as f:
    data = json.load(f)
df = pd.DataFrame(data)

vec = TfidfVectorizer(tokenizer=jieba.lcut)
X = vec.fit_transform(df["text"])
y = df["label"]
model = MultinomialNB()
model.fit(X,y)

hanlp_tokenizer = hanlp.load(hanlp.pretrained.tok.COARSE_ELECTRA_SMALL_ZH)
sentiment_pipe = pipeline("sentiment-analysis", model="uer/roberta-finetuned-chinese-sentiment")

tab1,tab2,tab3 = st.tabs(["单句情感预测","批量分析","词云可视化"])

with tab1:
    st.subheader("输入一句话进行情感分析")
    text_in = st.text_input("输入中文文本：", value="这家店物美价廉！")
    if st.button("开始分析"):
        words = hanlp_tokenizer(text_in)
        st.write("分词结果：", words)
        pred = model.predict(vec.transform([text_in]))[0]
        st.success(f"朴素贝叶斯预测结果：{pred}")
        res = sentiment_pipe(text_in)[0]
        st.info(f"预训练模型结果：{res['label']}，置信度：{res['score']:.3f}")

with tab2:
    st.subheader("批量文本预测")
    st.dataframe(df)
    if st.button("批量预测全部数据"):
        preds = model.predict(vec.transform(df["text"]))
        df["predict"] = preds
        st.dataframe(df)

with tab3:
    st.subheader("词云图")
    all_words = " ".join([" ".join(hanlp_tokenizer(t)) for t in df["text"]])
    wc = WordCloud(font_path="NotoSansCJK-Regular.ttc", width=800,height=400,background_color="white").generate(all_words)
    fig,ax = plt.subplots()
    ax.imshow(wc)
    ax.axis("off")
    st.pyplot(fig)