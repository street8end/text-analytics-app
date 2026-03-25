import streamlit as st
import PyPDF2
import pandas as pd
import re
from collections import Counter
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import plotly.express as px
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# Налаштування сторінки
st.set_page_config(page_title="Текстова аналітика", page_icon="📄", layout="wide")

# Заголовок додатку
st.title("📄 Веб-додаток: Текстова аналітика документів")
st.markdown("Завантажте ваш текстовий файл (PDF або TXT), щоб отримати глибокий аналіз тексту, візуалізацію та тематичне моделювання.")

# Функція для витягування тексту з PDF
def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted
    return text

# Функція для очищення тексту
def clean_and_tokenize(text):
    # Видаляємо всі нелітерні символи та переводимо в нижній регістр
    text = re.sub(r'[^\w\s]', '', text).lower()
    words = text.split()
    # Простий список стоп-слів (можна розширити)
    stop_words = set(["і", "в", "на", "з", "що", "до", "як", "а", "це", "по", "за", "для", 
                      "про", "від", "так", "чи", "або", "та", "й", "the", "and", "in", "to", "of", "a", "is", "that"])
    words = [word for word in words if word not in stop_words and len(word) > 2]
    return words

# Сайдбар для завантаження файлу
with st.sidebar:
    st.header("Налаштування")
    uploaded_file = st.file_uploader("Завантажте документ", type=['txt', 'pdf'])
    
    st.markdown("---")
    st.subheader("Параметри LDA")
    num_topics = st.slider("Кількість тем для моделювання", min_value=2, max_value=10, value=3)

# Основна логіка
if uploaded_file is not None:
    # Зчитування тексту
    with st.spinner("Обробка документа..."):
        if uploaded_file.name.endswith('.pdf'):
            raw_text = extract_text_from_pdf(uploaded_file)
        else:
            raw_text = uploaded_file.read().decode('utf-8')

    if not raw_text.strip():
        st.error("Документ порожній або текст не вдалося розпізнати.")
    else:
        # Обробка тексту
        words = clean_and_tokenize(raw_text)
        word_counts = Counter(words)
        
        st.success("Документ успішно оброблено!")
        
        # Створюємо вкладки для зручної навігації
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Статистика та Barplot", "☁️ Хмара слів", "🧠 Тематичне моделювання (LDA)", "📝 Оригінальний текст"])
        
        with tab1:
            st.subheader("Частота слів (Barplot)")
            st.write(f"**Загальна кількість слів (без стоп-слів):** {len(words)}")
            st.write(f"**Унікальних слів:** {len(word_counts)}")
            
            # Підготовка даних для графіка
            top_n = st.slider("Скільки найпопулярніших слів показати?", 5, 50, 20)
            df_words = pd.DataFrame(word_counts.most_common(top_n), columns=['Слово', 'Частота'])
            
            # Красивий інтерактивний графік Plotly
            fig = px.bar(df_words, x='Слово', y='Частота', 
                         title=f"Топ-{top_n} найчастіших слів",
                         color='Частота', color_continuous_scale='Viridis')
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.subheader("Хмара слів (Wordcloud)")
            if len(words) > 0:
                # Генерація хмари слів
                wordcloud = WordCloud(width=800, height=400, background_color='white', colormap='magma').generate(" ".join(words))
                
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wordcloud, interpolation='bilinear')
                ax.axis("off")
                st.pyplot(fig)
            else:
                st.warning("Недостатньо слів для створення хмари.")

        with tab3:
            st.subheader("Тематичне моделювання (Latent Dirichlet Allocation)")
            st.write(f"Розбиття тексту на **{num_topics}** прихованих тем.")
            
            # Для LDA нам потрібні "документи". Розділимо текст на абзаци або речення.
            documents = [p for p in raw_text.split('\n') if len(p.split()) > 5]
            
            if len(documents) < num_topics:
                st.warning("Текст занадто короткий для якісного розбиття на вибрану кількість тем.")
            else:
                # Векторизація
                vectorizer = CountVectorizer(stop_words='english' if 'the' in words else None, max_df=0.9, min_df=2)
                try:
                    doc_term_matrix = vectorizer.fit_transform(documents)
                    
                    # LDA Модель
                    lda = LatentDirichletAllocation(n_components=num_topics, random_state=42)
                    lda.fit(doc_term_matrix)
                    
                    # Вивід результатів
                    feature_names = vectorizer.get_feature_names_out()
                    for topic_idx, topic in enumerate(lda.components_):
                        st.markdown(f"**Тема {topic_idx + 1}:**")
                        top_words_idx = topic.argsort()[:-10 - 1:-1]
                        top_words = [feature_names[i] for i in top_words_idx]
                        
                        # Оформлення у вигляді кольорових тегів
                        tags = " ".join([f"<span style='background-color:#f0f2f6; padding: 4px 8px; border-radius: 4px; margin-right: 4px;'>{word}</span>" for word in top_words])
                        st.markdown(tags, unsafe_allow_html=True)
                        st.write("---")
                except ValueError:
                    st.error("Не вдалося побудувати модель. Можливо, текст містить замало значущих слів після очищення.")

        with tab4:
            st.subheader("Витягнутий текст")
            with st.expander("Натисніть, щоб розгорнути весь текст"):
                st.text(raw_text)
else:
    # Заглушка, коли файл ще не завантажено
    st.info("👈 Будь ласка, завантажте файл у бічному меню зліва, щоб розпочати.")
