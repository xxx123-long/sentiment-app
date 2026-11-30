import streamlit as st
import json
import jieba
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

st.set_page_config(page_title="情感分析系统", layout="wide")
st.title("文本情感分析系统")

with open("data.json","r",encoding="utf-8") as f:
    data = json.load(f)
df = pd.DataFrame(data)

vec = TfidfVectorizer(tokenizer=jieba.lcut)
X = vec.fit_transform(df["text"])
y = df["label"]
model = MultinomialNB()
model.fit(X,y)

tab1,tab2,tab3 = st.tabs(["单句情感预测","数据集查看","词云展示"])

with tab1:
    st.subheader("输入文本预测情感")
    text_input = st.text_input("输入评价文本：", value="这家店味道很好，服务周到！")
    if st.button("开始预测"):
        vec_text = vec.transform([text_input])
        res = model.predict(vec_text)[0]
        st.success(f"预测情感：{res}")

with tab2:
    st.subheader("训练数据集")
    st.dataframe(df)

with tab3:
    st.subheader("文本词云")
    all_words = " ".join(jieba.lcut(" ".join(df["text"])))
    wc = WordCloud(width=800,height=400,background_color="white",font_path="simhei.ttf").generate(all_words)
    fig,ax = plt.subplots()
    ax.imshow(wc)
    ax.axis("off")
    st.pyplot(fig)
