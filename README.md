# Advanced Data Analytics Platform

Uma plataforma profissional de análise de dados com Machine Learning, visualizações interativas e processamento avançado de dados, demonstrando expertise em Data Science e Engenharia de Dados.

## 🚀 Características

- **Processamento de Dados** avançado com limpeza e feature engineering
- **Machine Learning** com múltiplos algoritmos (Random Forest, SVM, Regressão)
- **Visualizações Interativas** com Plotly e Streamlit
- **Análise de Clustering** com K-means e DBSCAN
- **PCA (Principal Component Analysis)** para redução de dimensionalidade
- **Detecção de Outliers** com múltiplos métodos
- **Dashboard Web** responsivo com Streamlit
- **API RESTful** com FastAPI
- **Análise de Correlação** e estatísticas descritivas
- **Exportação de Dados** em múltiplos formatos

## 🏗️ Arquitetura

```
app/
├── services/
│   ├── data_processor.py    # Processamento e limpeza de dados
│   ├── ml_engine.py         # Engine de Machine Learning
│   └── visualization.py     # Serviço de visualizações
├── core/                    # Configurações e utilitários
└── api/                     # Endpoints da API
```

## 🛠️ Tecnologias

- **Python 3.9+** - Linguagem principal
- **Pandas** - Manipulação de dados
- **NumPy** - Computação numérica
- **Scikit-learn** - Machine Learning
- **Plotly** - Visualizações interativas
- **Streamlit** - Dashboard web
- **FastAPI** - API RESTful
- **Matplotlib/Seaborn** - Visualizações estáticas
- **Jupyter** - Notebooks para análise

## 📦 Instalação

1. Clone o repositório:
```bash
git clone <repository-url>
cd data-analytics-platform
```

2. Crie um ambiente virtual:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate     # Windows
```

3. Instale as dependências:
```bash
pip install -r requirements.txt
```

## 🚀 Uso

### Dashboard Streamlit

Execute o dashboard interativo:
```bash
streamlit run streamlit_app.py
```

Acesse: http://localhost:8501

### API FastAPI

Execute a API:
```bash
uvicorn app.main:app --reload
```

Acesse: http://localhost:8000/docs

### Jupyter Notebooks

Execute o Jupyter:
```bash
jupyter notebook
```

## 📊 Funcionalidades

### 1. Upload e Processamento de Dados
- Suporte a CSV, Excel e JSON
- Detecção automática de tipos de dados
- Limpeza automática de dados
- Tratamento de valores ausentes
- Detecção e remoção de outliers

### 2. Análise Exploratória
- Estatísticas descritivas
- Análise de correlação
- Distribuições de dados
- Análise de valores únicos
- Detecção de padrões

### 3. Machine Learning
- **Classificação**: Random Forest, SVM, Regressão Logística
- **Regressão**: Random Forest, Regressão Linear, SVR
- **Clustering**: K-means, DBSCAN
- **Redução de Dimensionalidade**: PCA
- **Feature Selection**: SelectKBest
- Validação cruzada
- Métricas de performance

### 4. Visualizações Avançadas
- Gráficos de dispersão interativos
- Heatmaps de correlação
- Histogramas e box plots
- Análise de séries temporais
- Visualizações de clustering
- Gráficos de importância de features

### 5. Feature Engineering
- Criação de features de data
- Features de interação
- Features polinomiais
- Features estatísticas
- Encoding de variáveis categóricas
- Normalização e padronização

## 🎯 Casos de Uso

### Análise de Vendas
- Previsão de vendas
- Análise de sazonalidade
- Segmentação de clientes
- Análise de correlação entre produtos

### Análise Financeira
- Detecção de fraudes
- Análise de risco
- Previsão de preços
- Análise de volatilidade

### Análise de Marketing
- Segmentação de clientes
- Análise de campanhas
- Previsão de churn
- Análise de comportamento

### Análise de Dados Médicos
- Diagnóstico preditivo
- Análise de sobrevivência
- Clustering de pacientes
- Análise de eficácia de tratamentos

## 📈 Exemplos de Uso

### 1. Análise de Dataset de Vendas

```python
from app.services.data_processor import DataProcessor
from app.services.ml_engine import MLEngine

# Carregar dados
df = pd.read_csv('sales_data.csv')

# Processar dados
processor = DataProcessor()
df_clean, _ = processor.clean_data(df)
df_processed, _ = processor.handle_missing_values(df_clean)

# Treinar modelo de regressão
ml_engine = MLEngine()
results = ml_engine.train_regression_model(df_processed, 'sales', 'random_forest')

print(f"R² Score: {results['r2_score']:.3f}")
```

### 2. Análise de Clustering

```python
# Realizar clustering
clustering_results = ml_engine.perform_clustering(df, n_clusters=4, algorithm='kmeans')

# Visualizar resultados
viz_service = VisualizationService()
viz_results = viz_service.create_clustering_visualization(
    df, 'cluster', 'feature1', 'feature2'
)
```

### 3. Análise de PCA

```python
# Realizar PCA
pca_results = ml_engine.perform_pca(df, n_components=3)

# Visualizar componentes principais
viz_results = viz_service.create_pca_visualization(pca_results)
```

## 🔧 Configuração Avançada

### Variáveis de Ambiente

```env
DATABASE_URL=postgresql://user:password@localhost/analytics
REDIS_URL=redis://localhost:6379
SECRET_KEY=your-secret-key
```

### Configuração de Modelos

```python
# Configurar parâmetros do modelo
model_params = {
    'random_forest': {
        'n_estimators': 200,
        'max_depth': 10,
        'random_state': 42
    },
    'svm': {
        'kernel': 'rbf',
        'C': 1.0,
        'gamma': 'scale'
    }
}
```

## 🧪 Testes

```bash
# Executar testes
pytest tests/

# Com cobertura
pytest --cov=app tests/

# Testes específicos
pytest tests/test_ml_engine.py
```

## 📊 Métricas e Performance

### Métricas de ML
- **Classificação**: Accuracy, Precision, Recall, F1-Score
- **Regressão**: R², RMSE, MAE
- **Clustering**: Silhouette Score, Inertia

### Performance
- Processamento de datasets grandes (>1M registros)
- Visualizações interativas em tempo real
- Cache inteligente para operações repetitivas
- Paralelização de operações de ML

## 🚀 Deploy

### Docker

```bash
# Build da imagem
docker build -t data-analytics-platform .

# Executar container
docker run -p 8501:8501 -p 8000:8000 data-analytics-platform
```

### Heroku

```bash
# Deploy do Streamlit
git push heroku main

# Deploy da API
git push heroku api:main
```

### AWS/GCP

- Use AWS SageMaker para ML
- Deploy da API com AWS Lambda
- Dashboard com AWS App Runner

## 📚 Documentação

- **API Docs**: http://localhost:8000/docs
- **Streamlit Docs**: https://docs.streamlit.io
- **Plotly Docs**: https://plotly.com/python/

## 🤝 Contribuição

1. Fork o projeto
2. Crie uma branch para sua feature
3. Commit suas mudanças
4. Push para a branch
5. Abra um Pull Request

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para detalhes.

## 👨‍💻 Autor

[Seu Nome] - [seu.email@exemplo.com]

## 🙏 Agradecimentos

- Streamlit por um framework incrível para dashboards
- Plotly por visualizações interativas
- Scikit-learn pela biblioteca de ML
- Pandas pela manipulação de dados

