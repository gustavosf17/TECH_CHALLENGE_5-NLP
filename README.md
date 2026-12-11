# TECH CHALLENGE 5 — Classificação de Notícias com NLP e Deep Learning

## 1. Apresentação do projeto

Este projeto foi desenvolvido como parte do Tech Challenge 5 da FIAP e tem como objetivo aplicar técnicas de Processamento de Linguagem Natural (NLP) e Machine Learning para classificar automaticamente notícias em diferentes categorias.

O trabalho utiliza a base de notícias BBC e compara duas abordagens de classificação textual:

- **Deep Learning:** representação textual por Embedding e classificação com rede neural LSTM.
- **Machine Learning tradicional:** representação vetorial por Word2Vec (Skip-gram), combinada com Regressão Logística.

A proposta é avaliar o desempenho dos modelos, comparar suas métricas e analisar suas vantagens e limitações na classificação automática de textos.

## 2. Objetivos

- Explorar e compreender a estrutura da base de notícias.
- Realizar limpeza e pré-processamento dos textos.
- Preparar conjuntos de treinamento e teste.
- Desenvolver um classificador utilizando arquitetura LSTM.
- Desenvolver um classificador utilizando Word2Vec e Regressão Logística.
- Avaliar os modelos por meio de métricas de classificação.
- Comparar os resultados e identificar o modelo com melhor desempenho nesta configuração experimental.

## 3. Base de dados

Foi utilizada a base BBC News, composta por notícias distribuídas em cinco categorias:

- Business
- Entertainment
- Politics
- Sport
- Tech

Após a remoção de registros duplicados, a base utilizada nos experimentos contém **2.126 notícias**.

A distribuição dos registros é:

| Categoria | Quantidade |
|---|---:|
| Business | 503 |
| Entertainment | 369 |
| Politics | 403 |
| Sport | 504 |
| Tech | 347 |
| **Total** | **2.126** |

A divisão dos dados foi realizada de maneira estratificada, preservando a proporção das categorias:

- Treinamento: 1.700 registros (80%).
- Teste: 426 registros (20%).

Foi utilizada a semente aleatória `random_state=42` na divisão.

## 4. Pré-processamento

O processamento dos textos incluiu:

- Conversão dos caracteres para letras minúsculas.
- Tokenização dos textos.
- Remoção de pontuação e elementos não alfabéticos.
- Remoção de stopwords.
- Preservação de termos de negação relevantes, como `no`, `nor`, `not`, `never` e `n't`.
- Remoção de registros duplicados.

O pré-processamento foi desenvolvido para reduzir ruídos e preservar informações relevantes para a classificação textual.

## 5. Metodologia e modelos

### 5.1. Modelo LSTM — Deep Learning

Foi desenvolvida uma rede neural recorrente utilizando a arquitetura Long Short-Term Memory (LSTM).

A arquitetura é composta por:

1. Camada Embedding, com dimensão de saída de 128.
2. Camada LSTM, com 64 unidades.
3. Camada Dropout, com taxa de 0,30.
4. Camada Dense, com cinco neurônios e função de ativação Softmax.

Configurações principais:

- Otimizador: Adam.
- Taxa de aprendizado: 0,001.
- Função de perda: Sparse Categorical Crossentropy.
- Tamanho máximo das sequências: 400 tokens.
- Batch size: 32.
- Máximo de épocas: 15.
- Early Stopping: paciência de 3 épocas, monitorando `val_loss`.

### 5.2. Word2Vec + Regressão Logística

A segunda abordagem utiliza Word2Vec com arquitetura Skip-gram para gerar representações vetoriais das palavras.

Os vetores das palavras foram combinados para formar representações dos documentos, utilizadas posteriormente pelo classificador de Regressão Logística.

Configurações principais do Word2Vec:

- Arquitetura: Skip-gram (`sg=1`).
- Dimensão dos vetores: 100.
- Janela de contexto: 5.
- Frequência mínima: 2.
- Épocas: 20.
- Semente aleatória: 42.

O classificador final utiliza Regressão Logística treinada sobre os vetores representativos dos documentos.

## 6. Resultados e comparação

Os resultados abaixo correspondem à execução mais recente dos experimentos.

| Métrica | LSTM | Word2Vec + Regressão Logística |
|---|---:|---:|
| Accuracy | 93,90% | 96,24% |
| Precision Macro | 93,67% | 96,24% |
| Recall Macro | 93,60% | 95,94% |
| F1 Macro | 93,58% | 96,07% |
| F1 Weighted | 93,92% | 96,25% |

### 6.1. Análise comparativa

Nesta execução, o modelo Word2Vec combinado com Regressão Logística apresentou os melhores resultados nas cinco métricas gerais avaliadas.

A diferença de acurácia foi de aproximadamente **2,35 pontos percentuais** em favor do modelo Word2Vec.

O modelo LSTM também apresentou desempenho consistente, demonstrando sua capacidade de aprender representações textuais por meio de uma arquitetura neural recorrente.

Os resultados indicam que, para a base de dados, o pré-processamento e as configurações utilizados neste experimento, a abordagem Word2Vec com Regressão Logística apresentou melhor desempenho geral.

Essa conclusão está restrita às condições experimentais deste projeto e não representa uma superioridade universal de uma arquitetura sobre a outra.

## 7. Estrutura do projeto

```text
TECH_CHALLENGE_5-Substitutivo/
│
├── data/
│   ├── bbc-text.csv
│   ├── bbc-text-clean.csv
│   └── bbc-divisao-treino-teste.csv
│
├── models/
│   ├── label_encoder.json
│   ├── logistic_regression_w2v.joblib
│   ├── lstm_model.keras
│   ├── tokenizer_lstm.json
│   └── word2vec.model
│
├── notebooks/
│   ├── 01_analise_e_pre_processamento.ipynb
│   ├── 02_deep_learning_lstm.ipynb
│   └── 03_word2vec.ipynb
│
├── reports/
│   ├── relatorio_tecnico_nlp_fiap.docx
│   └── relatorio_tecnico_nlp_fiap.pdf
├── results/
│   ├── comparacao_modelos.csv
│   ├── matriz_confusao_lstm.csv
│   ├── matriz_confusao_word2vec.csv
│   ├── metricas_lstm.csv
│   └── metricas_word2vec.csv
│
├── README.md
└── requirements.txt
```

As pastas `models - Seg` e `results - Seg` são cópias de segurança mantidas localmente e não fazem parte da estrutura principal de execução apresentada.

## 8. Ambiente de desenvolvimento

Ambiente utilizado no desenvolvimento e execução dos experimentos:

- Python: 3.12.16.
- Distribuição: Anaconda.
- Ambiente Conda: `nlp_bbc`.
- Kernel Jupyter: `Python (NLP_BBC_FIAP)`.

As dependências e versões das bibliotecas estão registradas no arquivo `requirements.txt`.

## 9. Como executar o projeto

### 9.1. Preparação do ambiente

Clone ou copie o projeto para seu computador e acesse a pasta principal.

Crie e ative um ambiente Conda:

```bash
conda create -n nlp_bbc python=3.12.16
conda activate nlp_bbc
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

Registre o kernel do ambiente no Jupyter:

```bash
python -m ipykernel install --user --name nlp_bbc --display-name "Python (NLP_BBC_FIAP)"
```

### 9.2. Execução dos notebooks

Abra o Jupyter Notebook ou JupyterLab na pasta do projeto e selecione o kernel `Python (NLP_BBC_FIAP)`.

Execute os notebooks nesta ordem:

1. `01_analise_e_pre_processamento.ipynb`
2. `02_deep_learning_lstm.ipynb`
3. `03_word2vec.ipynb`

O primeiro notebook realiza a análise, limpeza e preparação dos dados. Os dois seguintes desenvolvem e avaliam os modelos de classificação.

Os modelos treinados e os resultados são armazenados nas pastas `models` e `results`.

## 10. Considerações finais

O projeto permitiu comparar duas estratégias de classificação de textos em um cenário de Processamento de Linguagem Natural.

A abordagem Word2Vec com Regressão Logística obteve melhor desempenho geral nesta execução, enquanto o modelo LSTM apresentou resultados competitivos.

A comparação demonstra a importância de avaliar diferentes estratégias de representação textual e classificação, considerando não apenas a complexidade dos modelos, mas também os resultados obtidos sobre os dados utilizados.

O trabalho consolida conhecimentos de análise de dados, pré-processamento textual, representação vetorial, Deep Learning, Machine Learning e avaliação de modelos.

## 11. Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Gensim
- Scikit-learn
- TensorFlow
- Keras
- Jupyter Notebook

---

**Projeto acadêmico — FIAP | Tech Challenge 5**