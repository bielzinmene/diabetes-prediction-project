# 🧠 Diagnóstico de Diabetes com Aprendizado de Máquina & PyTorch

Este projeto consiste na exploração, tratamento e modelagem preditiva utilizando o dataset **Pima Indians Diabetes Database** para classificação binária (identificar a probabilidade de uma paciente desenvolver diabetes com base em atributos clínicos). 

O trabalho foi desenvolvido como atividade prática acadêmica na **Universidade de Brasília (UnB)**[cite: 2].

---

## 📋 Visão Geral do Projeto

O pipeline do projeto foi dividido em três etapas fundamentais:

1. **Tratamento e Exploração de Dados:**
   - Identificação de valores inconsistentes (como `0` em atributos onde fisiologicamente é impossível, ex: Glucose, BMI e Insulin)[cite: 2].
   - Substituição destes valores nulos pela mediana de cada coluna e plotagem da matriz de correlação[cite: 2].
   
2. **Modelagem Clássica (Scikit-Learn):**
   - Treinamento de **K-Neighbors Classifier (KNN)** e **Regressão Logística**[cite: 2].
   - Busca exaustiva de hiperparâmetros utilizando `GridSearchCV`[cite: 2].

3. **Deep Learning (PyTorch):**
   - Criação de 3 arquiteturas de redes neurais multicamadas (**Multi-Layer Perceptron - MLP**)[cite: 2].
   - Implementação manual de **Early Stopping** com base no erro de validação para mitigar o *overfitting*[cite: 2].

---

## 📊 Arquiteturas de Redes Neurais Avaliadas

Foram testadas três configurações de redes neurais com diferentes funções de ativação[cite: 2]:
* **MLP 1:** 1 Camada Oculta (32 neurônios) + Ativação ReLU[cite: 2].
* **MLP 2:** 2 Camadas Ocultas (64 ➡️ 32 neurônios) + Ativação ReLU[cite: 2].
* **MLP 3:** 3 Camadas Ocultas (128 ➡️ 64 ➡️ 32 neurônios) + Ativação Tanh[cite: 2].

---

## 🏆 Resultados Obtidos

Após o pré-processamento e a padronização dos dados com `StandardScaler`[cite: 2], os modelos alcançaram os seguintes desempenhos no conjunto de testes:

| Modelo / Arquitetura | Estrutura / Parâmetros | Acurácia (Teste) | F1-Score (Teste) | Época de Parada (Early Stopping) |
| :--- | :--- | :---: | :---: | :---: |
| **MLP 1 (PyTorch)** | [32] Neurônios - ReLU | **74.14%** | **0.5714** | Época 14[cite: 2] |
| **MLP 3 (PyTorch)** | [128, 64, 32] - Tanh | **74.14%** | **0.5588** | Época 18[cite: 2] |
| **KNN (Scikit-Learn)**| k=11, Manhattan Distance | 73.38% | 0.6019 | N/A (Algoritmo Clássico)[cite: 2] |
| **MLP 2 (PyTorch)** | [64, 32] Neurônios - ReLU | 73.28% | 0.5079 | Época 10[cite: 2] |
| **Regressão Logística**| C=0.1, Penalidade L2 | 70.13% | 0.5400 | N/A (Algoritmo Clássico)[cite: 2] |

### Principais Conclusões:
* **Overfitting:** O KNN apresentou forte memorização (*overfitting*) no treino (F1-score de 1.0000), mas generalizou menos no teste se comparado à MLP[cite: 2].
* **Profundidade vs Simplicidade:** A rede neural mais simples (**MLP 1**) obteve o melhor desempenho geral em teste equilibrando acurácia e F1-score[cite: 2]. Adicionar mais camadas ocultas (como na MLP 2 e 3) não gerou ganho expressivo para este conjunto de dados[cite: 2].
* **Early Stopping:** Essencial para preservar a capacidade de generalização das redes neurais, interrompendo o ciclo de treinamento antes que os modelos passassem a memorizar os ruídos do conjunto de treino[cite: 2].

---

## 🛠️ Tecnologias Utilizadas

* **Linguagem:** Python[cite: 2]
* **Bibliotecas Principais:** 
  * [PyTorch](https://pytorch.org/) (Modelagem e Treinamento de Redes Neurais)[cite: 2]
  * [Scikit-Learn](https://scikit-learn.org/) (Modelagem Clássica, GridSearchCV e Métricas de Avaliação)[cite: 2]
  * [Pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/) (Manipulação de Dados e Limpeza)[cite: 2]
  * [Matplotlib](https://matplotlib.org/) & [Seaborn](https://seaborn.pydata.org/) (Visualização e Matriz de Correlação)[cite: 2]
