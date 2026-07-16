# 🧠 Diagnóstico de Diabetes com Aprendizado de Máquina & PyTorch

Este projeto consiste na exploração, tratamento e modelagem preditiva utilizando o dataset **Pima Indians Diabetes Database** para classificação binária (identificar a probabilidade de uma paciente desenvolver diabetes com base em atributos clínicos). 

O trabalho foi desenvolvido como atividade prática acadêmica na **Universidade de Brasília (UnB)**.

---

## 📋 Visão Geral do Projeto

O pipeline do projeto foi dividido em três etapas fundamentais:

1. **Tratamento e Exploração de Dados:**
   - Identificação de valores inconsistentes (como `0` em atributos onde fisiologicamente é impossível, ex: Glucose, BMI e Insulin).
   - Substituição destes valores nulos pela mediana de cada coluna e plotagem da matriz de correlação.
   
2. **Modelagem Clássica (Scikit-Learn):**
   - Treinamento de **K-Neighbors Classifier (KNN)** e **Regressão Logística**.
   - Busca exaustiva de hiperparâmetros utilizando `GridSearchCV`.

3. **Deep Learning (PyTorch):**
   - Criação de 3 arquiteturas de redes neurais multicamadas (**Multi-Layer Perceptron - MLP**.
   - Implementação manual de **Early Stopping** com base no erro de validação para mitigar o *overfitting*.

---

## 📊 Arquiteturas de Redes Neurais Avaliadas

Foram testadas três configurações de redes neurais com diferentes funções de ativação:
* **MLP 1:** 1 Camada Oculta (32 neurônios) + Ativação ReLU.
* **MLP 2:** 2 Camadas Ocultas (64 ➡️ 32 neurônios) + Ativação ReLU.
* **MLP 3:** 3 Camadas Ocultas (128 ➡️ 64 ➡️ 32 neurônios) + Ativação Tanh.

---

## 🏆 Resultados Obtidos

Após o pré-processamento e a padronização dos dados com `StandardScaler`, os modelos alcançaram os seguintes desempenhos no conjunto de testes:

| Modelo / Arquitetura | Estrutura / Parâmetros | Acurácia (Teste) | F1-Score (Teste) | Época de Parada (Early Stopping) |
| :--- | :--- | :---: | :---: | :---: |
| **MLP 1 (PyTorch)** | [32] Neurônios - ReLU | **74.14%** | **0.5714** | Época 14 |
| **MLP 3 (PyTorch)** | [128, 64, 32] - Tanh | **74.14%** | **0.5588** | Época 18 |
| **KNN (Scikit-Learn)**| k=11, Manhattan Distance | 73.38% | 0.6019 | N/A (Algoritmo Clássico) |
| **MLP 2 (PyTorch)** | [64, 32] Neurônios - ReLU | 73.28% | 0.5079 | Época 10 |
| **Regressão Logística**| C=0.1, Penalidade L2 | 70.13% | 0.5400 | N/A (Algoritmo Clássico) |

### Principais Conclusões:
* **Overfitting:** O KNN apresentou forte memorização (*overfitting*) no treino (F1-score de 1.0000), mas generalizou menos no teste se comparado à MLP.
* **Profundidade vs Simplicidade:** A rede neural mais simples (**MLP 1**) obteve o melhor desempenho geral em teste equilibrando acurácia e F1-score. Adicionar mais camadas ocultas (como na MLP 2 e 3) não gerou ganho expressivo para este conjunto de dados.
* **Early Stopping:** Essencial para preservar a capacidade de generalização das redes neurais, interrompendo o ciclo de treinamento antes que os modelos passassem a memorizar os ruídos do conjunto de treino.

---

## 🛠️ Tecnologias Utilizadas

* **Linguagem:** Python
* **Bibliotecas Principais:** 
  * [PyTorch](https://pytorch.org/) (Modelagem e Treinamento de Redes Neurais)
  * [Scikit-Learn](https://scikit-learn.org/) (Modelagem Clássica, GridSearchCV e Métricas de Avaliação)
  * [Pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/) (Manipulação de Dados e Limpeza)
  * [Matplotlib](https://matplotlib.org/) & [Seaborn](https://seaborn.pydata.org/) (Visualização e Matriz de Correlação)
