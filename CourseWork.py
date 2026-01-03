import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

def load_and_explore_data():
    # Подгружаем данные
    train_data = pd.read_csv('train_df.csv')
    test_data = pd.read_csv('test_df.csv')
    
    print(train_data.head())
    
    return train_data, test_data


def visualize_data_distribution(df):
    
    # Создаем фигуру с несколькими subplots
    fig = plt.figure(figsize=(18, 12))
    
    # Распределение целевой переменной
    ax1 = plt.subplot(2, 3, 1)
    if 'readmitted' in df.columns:
        readmitted_counts = df['readmitted'].value_counts()
        colors = ['#4CAF50', '#F44336']
        labels = [f'Не повторно ({readmitted_counts.index[0]})', 
                  f'Повторно ({readmitted_counts.index[1]})'] if len(readmitted_counts) == 2 else readmitted_counts.index
        ax1.pie(readmitted_counts.values, labels=labels, 
                colors=colors[:len(readmitted_counts)], autopct='%1.1f%%', 
                startangle=90, explode=(0.1, 0) if len(readmitted_counts) == 2 else None)
        ax1.set_title('Распределение повторных госпитализаций', fontsize=14, fontweight='bold')
    
    # Распределение возраста 
    ax2 = plt.subplot(2, 3, 2)
    if 'age' in df.columns and pd.api.types.is_numeric_dtype(df['age']):
        sns.histplot(df['age'].dropna(), bins=30, kde=True, ax=ax2, color='#2196F3')
        mean_age = df['age'].mean()
        ax2.axvline(mean_age, color='red', linestyle='--', label=f'Среднее: {mean_age:.1f}')
        ax2.set_xlabel('Возраст')
        ax2.set_ylabel('Количество пациентов')
        ax2.set_title('Распределение возраста пациентов', fontsize=14, fontweight='bold')
        ax2.legend()
    
    # Распределение по полу 
    ax3 = plt.subplot(2, 3, 3)
    if 'gender' in df.columns:
        gender_counts = df['gender'].value_counts()
        gender_colors = ['#3F51B5', '#E91E63', '#9C27B0'][:len(gender_counts)]
        bars = ax3.bar(range(len(gender_counts)), gender_counts.values, color=gender_colors)
        ax3.set_xlabel('Пол')
        ax3.set_ylabel('Количество')
        ax3.set_title('Распределение по полу', fontsize=14, fontweight='bold')
        ax3.set_xticks(range(len(gender_counts)))
        ax3.set_xticklabels(gender_counts.index)
        for i, v in enumerate(gender_counts.values):
            ax3.text(i, v + max(gender_counts.values)*0.01, str(v), ha='center')
    
    # Распределение по диагнозам 
    ax4 = plt.subplot(2, 3, 4)
    if 'primary_diagnosis' in df.columns:
        diagnosis_counts = df['primary_diagnosis'].value_counts().head(10)
        if len(diagnosis_counts) > 0:
            ax4.barh(range(len(diagnosis_counts)), diagnosis_counts.values, color='#009688')
            ax4.set_yticks(range(len(diagnosis_counts)))
            ax4.set_yticklabels(diagnosis_counts.index)
            ax4.set_xlabel('Количество пациентов')
            ax4.set_title('Топ-10 диагнозов', fontsize=14, fontweight='bold')
        else:
            ax4.text(0.5, 0.5, 'Нет данных о диагнозах', 
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Топ-10 диагнозов', fontsize=14, fontweight='bold')
    
    # Распределение дней в больнице 
    ax5 = plt.subplot(2, 3, 5)
    if 'days_in_hospital' in df.columns and 'readmitted' in df.columns:
        if pd.api.types.is_numeric_dtype(df['days_in_hospital']):
            sns.boxplot(x='readmitted', y='days_in_hospital', data=df, ax=ax5, palette=colors)
            ax5.set_xlabel('Повторная госпитализация')
            ax5.set_ylabel('Дней в больнице')
            ax5.set_title('Дни госпитализации по группам', fontsize=14, fontweight='bold')
        else:
            ax5.text(0.5, 0.5, 'Дни госпитализации не числовые', 
                    ha='center', va='center', transform=ax5.transAxes)
            ax5.set_title('Дни госпитализации', fontsize=14, fontweight='bold')
    
    # Распределение по месту выписки
    ax6 = plt.subplot(2, 3, 6)
    if 'discharge_to' in df.columns:
        discharge_counts = df['discharge_to'].value_counts().head(8) 
        if len(discharge_counts) > 0:
            bars = ax6.bar(range(len(discharge_counts)), discharge_counts.values, color='#FF9800')
            ax6.set_xticks(range(len(discharge_counts)))
            ax6.set_xticklabels(discharge_counts.index, rotation=45, ha='right')
            ax6.set_ylabel('Количество')
            ax6.set_title('Место выписки пациентов', fontsize=14, fontweight='bold')
        else:
            ax6.text(0.5, 0.5, 'Нет данных о месте выписки', 
                    ha='center', va='center', transform=ax6.transAxes)
            ax6.set_title('Место выписки', fontsize=14, fontweight='bold')
    

    plt.tight_layout()
    plt.show()
    
def prepare_features_target(data):
    # Удаляем строки с пропущенной целевой переменной
    data_clean = data.dropna(subset=['readmitted'])

    X = data_clean.drop('readmitted', axis=1)
    y = data_clean['readmitted']
    
    return X, y

def build_preprocessor(X):
    # Определяем типы колонок
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Создаем трансформеры
    num_transformer = SimpleImputer(strategy='mean')
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Объединяем трансформеры
    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ])
    
    return preprocessor

def build_model(preprocessor):

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    return model

def save_results(y_test, y_pred):
    
    # Генерируем метрики
    report      = classification_report(y_test, y_pred, output_dict=True)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    # Визуализируем матрицу ошибок
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Предсказанные")
    plt.ylabel("Истинные")
    plt.title("Матрица ошибок")
    plt.show()
    
    return report, conf_matrix

def main():
    
    # 1. Загрузка данных
    train_data, _ = load_and_explore_data()

    # 2. Визуализация данных
    visualize_data_distribution(train_data)

    # 3. Подготовка данных
    X, y = prepare_features_target(train_data)
    
    # 4. Разделение данных
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 5. Создание и обучение модели
    preprocessor = build_preprocessor(X_train)
    model = build_model(preprocessor)
    
    model.fit(X_train, y_train)
    
    # 6. Предсказания и оценка
    y_pred = model.predict(X_test)
    
    # 7. Сохранение результатов
    report, conf_matrix = save_results(y_test, y_pred)
    
    # 8. Вывод основных метрик
    print("\n=== ОСНОВНЫЕ МЕТРИКИ ===")
    print(f"Точность: {report['accuracy']:.3f}")
    print(f"Макро-усредненная F1: {report['macro avg']['f1-score']:.3f}")

    # Ура Ура Ура!!! Пора приступать к 8b10b кодированию и реализации сети на FPGA)))

if __name__ == "__main__":
    main()