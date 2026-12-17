<div align="center">

# 🛡️ Detecção de Anomalias em Transações com Python

**Classificação de fraudes em cartão de crédito com dados extremamente desbalanceados**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-0A7BBB)
![XGBoost](https://img.shields.io/badge/XGBoost-EC6B23)
![SHAP](https://img.shields.io/badge/SHAP-explicabilidade-8A2BE2)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

</div>

Projeto criado pela **DIO** e instruído pela especialista **Dra. Isadora Garcia Ferrão** no curso **Santander - Dados com Python e IA**.
A análise completa está no notebook [`deteccao_fraude.ipynb`](./notebook/deteccao_fraude.ipynb).

---

## 📑 Sumário

1. [Resumo executivo](#-resumo-executivo)
2. [Problema e métricas](#-problema-e-métricas)
3. [Preparação dos dados](#-preparação-dos-dados)
4. [Comparação dos modelos](#-comparação-dos-modelos)
5. [Limiar de decisão e resultado no teste](#-limiar-de-decisão-e-resultado-no-teste)
6. [Explicabilidade com SHAP](#-explicabilidade-com-shap)
7. [Mudanças em relação às recomendações da Expert](#-mudanças-em-relação-às-recomendações-da-expert)
8. [Limitações](#-limitações)
9. [Histórico de decisões](#-histórico-de-decisões)
10. [Como reproduzir](#-como-reproduzir)

---

## 🎯 Resumo executivo

| Item | Resultado |
|---|---|
| **Alvo** | `Class = 1` (transação fraudulenta), cerca de **0,17%** dos registros |
| **Modelo final** | XGBoost + SMOTE, limiar de decisão **0,3** |
| **Critério de seleção** | Recall da classe fraude (no `GridSearchCV` e na escolha do modelo) |
| **Validação** | Recall **95,65%** · Precisão **4,00%** · F1 **7,69%** (1.648 alertas) |
| **Teste (avaliação final)** | Recall **0,89** · Precisão **0,04** · F1 **0,07** · PR-AUC (Average Precision) **0,7084** |
| **Fraudes detectadas no teste** | **131 de 148** |
| **Principal trade-off** | Alto recall ao custo de muitos falsos positivos (**3.544** no teste) |

---

## 📏 Problema e métricas

O objetivo é identificar transações fraudulentas (`Class = 1`) em uma base de cartões de crédito. Fraudes representam aproximadamente **0,17%** dos registros, então a classe legítima domina os dados.

> [!WARNING]
> Nesse cenário, um classificador que marque todas as transações como legítimas teria acurácia alta, mas não detectaria fraude alguma. Por isso, a acurácia não é usada como métrica de decisão.

A comparação prioriza as métricas da **classe fraude**:

| Métrica | O que mede |
|---|---|
| **Recall** | Proporção das fraudes reais que foram detectadas |
| **Precisão** | Proporção dos alertas que realmente são fraudes |
| **F1** | Equilíbrio entre precisão e recall |

Recall alto é importante para não deixar fraudes passarem, mas pode produzir muitos falsos alertas. A precisão, o F1 e a quantidade de alertas ajudam a avaliar esse custo.

---

## 🧱 Preparação dos dados

### Base de dados

| Item | Descrição |
|---|---|
| **Fonte** | `creditcard.csv`, carregado por URL ([storage.googleapis.com/download.tensorflow.org](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)) |
| **Colunas originais** | 31: `Time`, `V1` a `V28` (anonimizadas), `Amount` e `Class` (alvo) |
| **Variável criada** | `Amount_log = np.log1p(Amount)`. A coluna `Amount` original é mantida, então o modelo usa 31 variáveis preditoras |
| **Tamanho** | 284.807 transações (85.443 no teste + 39.873 na validação + treino) |
| **Fraudes na validação / teste** | 69 / 148 |

### Fluxo

```mermaid
flowchart LR
    A["Base de cartões de crédito"] --> B["Amount_log = log1p(Amount)"]
    B --> C{"Split estratificado<br/>random_state=42"}
    C --> D["Treino · 56%"]
    C --> E["Validação · 14%"]
    C --> F["Teste · 30%"]
    D --> G["Pipeline: StandardScaler → SMOTE ou undersampling → modelo"]
    G --> H["Comparação de modelos e escolha do limiar"]
    E --> H
    H --> I["Avaliação final"]
    F --> I
```

- A base é carregada com **pandas** e o valor da transação é transformado com `np.log1p` (`Amount_log`).
- Os dados são divididos de forma **estratificada** em treino, validação e teste: **56% / 14% / 30%**, com `random_state=42` (primeiro 70/30 para separar o teste; depois 80/20 do restante para treino e validação).
- O `StandardScaler` é ajustado **dentro dos pipelines**, após a divisão, evitando que estatísticas do conjunto de teste influenciem o treino.
- O **SMOTE** é aplicado somente aos dados de treino de cada *fold* da validação cruzada. O **undersampling** também é ajustado somente no treino.
- A **validação** orienta a comparação dos modelos e a escolha do limiar. O **conjunto de teste** fica reservado à avaliação final.

---

## 📊 Comparação dos modelos

### Configuração dos modelos

| Modelo | Configuração |
|---|---|
| Regressão Logística | `Pipeline` com `StandardScaler`, `max_iter=2000` |
| Random Forest (Pipeline) | `n_estimators=50`, `max_depth=10`, `class_weight="balanced"`, `random_state=42` |
| XGBoost (baseline) | `scale_pos_weight=10`, `eval_metric="logloss"` |
| XGBoost + SMOTE | `ImbPipeline` com `StandardScaler` → `SMOTE` → XGBoost, hiperparâmetros do `GridSearchCV` |
| XGBoost + undersampling | `ImbPipeline` com `StandardScaler` → `RandomUnderSampler` → XGBoost, mesmos hiperparâmetros da busca com SMOTE |
| Balanced Random Forest | `n_estimators=100`, `random_state=42` |
| HistGradientBoosting | `max_iter=150`, `learning_rate=0.1`, `class_weight="balanced"`, `random_state=42` |

### Resultados na validação (limiar 0,3)

Todos os modelos usam o limiar de decisão **0,3**. As métricas são percentuais e referem-se à classe fraude. A validação tem **39.873** transações, das quais **69** são fraudes.

| Modelo | Recall | Precisão | F1 | Alertas | Fraudes detectadas (de 69) | Falsos positivos |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost + SMOTE** ⭐ | 95,65% | 4,00% | 7,69% | 1.648 | 66 | 1.582 |
| Balanced Random Forest | 95,65% | 2,98% | 5,77% | 2.217 | 66 | 2.151 |
| XGBoost + undersampling | 95,65% | 2,68% | 5,22% | 2.460 | 66 | 2.394 |
| HistGradientBoosting | 88,41% | 23,55% | 37,20% | 259 | 61 | 198 |
| XGBoost (baseline) | 85,51% | 96,72% | 90,77% | 61 | 59 | 2 |
| Random Forest (Pipeline) | 85,51% | 54,13% | 66,29% | 109 | 59 | 50 |
| Regressão Logística | 71,01% | 89,09% | 79,03% | 55 | 49 | 6 |

⭐ Modelo adotado na avaliação final. As colunas *Alertas*, *Recall*, *Precisão* e *F1* vêm da saída do notebook; *Fraudes detectadas* (recall × 69) e *Falsos positivos* (alertas − fraudes detectadas) são derivadas delas.

### Volume de alertas e escolha do modelo

SMOTE, Balanced Random Forest e undersampling empataram no maior recall, mas o XGBoost com SMOTE produziu menos alertas entre esses três: **1.648**, contra 2.217 e 2.460, respectivamente. O HistGradientBoosting teve recall menor, porém precisão maior (**23,55%**) e **259** alertas.

A escolha depende do equilíbrio desejado entre fraudes detectadas e volume de alertas para análise. Neste projeto o critério foi o **recall**, seguindo a orientação do curso de que ele é a métrica mais importante em fraude. Para quem priorizar menos alertas, o XGBoost baseline detecta 59 das 69 fraudes com apenas 2 falsos positivos nesta validação (F1 de 90,77%).

### Busca de hiperparâmetros (XGBoost)

O `GridSearchCV` avaliou **24 combinações** (3 × 2 × 2 × 2) em validação cruzada de **3 folds**, selecionando pelo **recall**.

| Hiperparâmetro | Valores testados | Melhor valor |
|---|---|---:|
| `max_depth` | 3, 5, 7 | 3 |
| `n_estimators` | 50, 100 | 100 |
| `learning_rate` | 0.05, 0.1 | 0.05 |
| `min_child_weight` | 1, 3 | 1 |
| **Recall médio da busca** | | **0,8945** |

> [!NOTE]
> Os resultados da tabela usam o mesmo limiar numérico, mas as probabilidades dos modelos não são necessariamente calibradas da mesma forma. Portanto, o limiar comum facilita a comparação inicial, mas não representa necessariamente o mesmo volume operacional de alertas para todos. Veja também precisão, F1 e a quantidade de alertas.

### Modelos baseline no limiar padrão (0,5)

Referência inicial, na validação, antes de ajustar o limiar:

| Modelo | Precisão | Recall | F1 | Observação |
|---|---:|---:|---:|---|
| Regressão Logística | 0,88 | 0,64 | 0,74 | AUC-ROC de validação: **0,9900** |
| XGBoost (baseline) | 0,98 | 0,86 | 0,91 | Sem pipeline e sem ajuste de hiperparâmetros |

<table>
<tr>
<td align="center"><b>Curva ROC (Regressão Logística, validação)</b><br><img src="images/roc_validacao_regressao_logistica.png" width="380"></td>
<td align="center"><b>Curva Precision-Recall (Regressão Logística, validação)</b><br><img src="images/pr_validacao_regressao_logistica.png" width="380"></td>
</tr>
</table>

A curva ROC parece quase perfeita, mas a curva Precision-Recall mostra a queda de precisão quando se busca recall mais alto. Por isso, em dados desbalanceados, a PR-AUC é mais informativa que a AUC-ROC.

---

## 🔧 Limiar de decisão e resultado no teste

O limiar **0,3** foi escolhido após comparar os resultados na **validação**, não no teste. Foram comparados dois valores (0,5 e 0,3). Para o XGBoost com SMOTE, reduzir o limiar de 0,5 para 0,3 teve o seguinte efeito:

| Métrica (validação) | Limiar 0,5 | Limiar 0,3 |
|---|---:|---:|
| Recall | 0,91 | **0,96** |
| Precisão | 0,08 | 0,04 |
| F1 (classe fraude) | 0,14 | 0,08 |

### Avaliação final no conjunto de teste (limiar 0,3)

O teste tem **85.443** transações, das quais **148** são fraudes.

| Métrica | Valor |
|---|---:|
| Recall | 0,89 |
| Precisão | 0,04 |
| F1 | 0,07 |
| Average Precision (PR-AUC) | 0,7084 |

**Matriz de confusão** (linhas: classe real; colunas: classe prevista) — `[[81751, 3544], [17, 131]]`:

| | Previsto: legítima | Previsto: fraude |
|---|---:|---:|
| **Real: legítima** | 81.751 (VN) | 3.544 (FP) |
| **Real: fraude** | 17 (FN) | 131 (VP) |

O modelo detectou **131 das 148 fraudes** no teste, mas gerou muitos falsos positivos. A acurácia isolada esconderia esse trade-off.

<div align="center">
<img src="images/pr_teste_xgboost_smote.png" width="480" alt="Curva Precision-Recall no teste">
<br><sub>Curva Precision-Recall no conjunto de teste (XGBoost + SMOTE)</sub>
</div>

<details>
<summary>📐 Métricas derivadas da matriz de confusão (cálculo a partir dos valores acima)</summary>

- Total de alertas gerados: 131 + 3.544 = **3.675**
- Fraudes não detectadas: **17** (de 148)
- Taxa de falsos positivos: 3.544 / (81.751 + 3.544) ≈ **4,2%** das transações legítimas

</details>

---

## 🔍 Explicabilidade com SHAP

> [!NOTE]
> O SHAP foi calculado sobre o modelo `XGBoost + SMOTE` final, com as variáveis já padronizadas pelo `StandardScaler` do pipeline. Os valores estão na escala de log-odds (saída bruta do XGBoost).

### Importância global

O resumo global foi calculado em **100 observações de validação** (as 100 primeiras, `x_val[:100]`), com as maiores médias de valor absoluto SHAP:

| Variável | Média \|SHAP\| |
|---|---:|
| `V14` | 1,2588 |
| `V4` | 1,1833 |
| `V12` | 0,4399 |
| `V10` | 0,4016 |
| `V18` | 0,3300 |

O gráfico de barras mostra ainda `V8`, `V17`, `V11` e `Time`, e o restante das variáveis agrupado em "22 other features".

### Explicação local (gráfico waterfall)

Observação **fraudulenta** da validação (a primeira fraude do conjunto), com probabilidade prevista de **0,9953**. Maiores contribuições locais positivas:

| Variável | Contribuição |
|---|---:|
| `V14` | 2,4857 |
| `V10` | 0,9655 |
| `V17` | 0,8387 |
| `V4` | 0,7481 |
| `V21` | 0,2277 |

<table>
<tr>
<td align="center"><b>Resumo global (média |SHAP|)</b><br><img src="images/shap_resumo_global.png" width="420"></td>
<td align="center"><b>Waterfall de uma fraude da validação</b><br><img src="images/shap_waterfall_fraude.png" width="420"></td>
</tr>
</table>

### Importância das variáveis no XGBoost baseline

O gráfico de `feature_importances_` do XGBoost baseline também destaca `V14` com folga (eixo x: índice da coluna, em que 14 corresponde a `V14`).

<div align="center">
<img src="images/importancia_variaveis_xgboost_baseline.png" width="440" alt="Importância das variáveis no XGBoost baseline">
</div>

> [!IMPORTANT]
> São variáveis anonimizadas da base; portanto, seus nomes não permitem atribuir uma interpretação de negócio direta. SHAP descreve contribuições para a saída do modelo, **não relações causais**.

---

## 🔄 Mudanças em relação às recomendações da Expert

Com base na lista de recomendações apresentada para o projeto:

- ✅ Foram comparados **oversampling com SMOTE** e **undersampling com `RandomUnderSampler`**, usando recall e precisão na validação.
- ✅ O **Random Forest** foi colocado em um `Pipeline` e avaliado com limiar 0,3.
- ✅ A busca de hiperparâmetros foi ampliada para **24 combinações** e selecionada pelo recall.
- ✅ Foram adicionados **Balanced Random Forest** e **HistGradientBoosting** à comparação consolidada de recall, precisão e F1.
- ✅ A preparação foi organizada para separar treino, validação e teste, manter o scaler dentro dos pipelines e não usar o teste para escolher o modelo ou o limiar.
- ⏳ **Features sequenciais por cartão/cliente não foram criadas:** esta base não contém identificador de cartão ou conta. `Time` sozinho não permite agrupar transações da mesma pessoa. Para implementar essas variáveis sem misturar clientes ou usar informação futura, é necessária uma base com identificador anonimizado e timestamp; as variáveis devem usar somente eventos passados e a avaliação deve respeitar a ordem temporal.

---

## 🚧 Limitações

- **Precisão baixa no modelo final:** com limiar 0,3, a precisão no teste é de 0,04, o que gera alto volume de falsos positivos.
- **Limiar comum entre modelos:** as probabilidades não são necessariamente calibradas da mesma forma, então o mesmo limiar numérico não implica o mesmo volume operacional de alertas. A comparação não otimiza o limiar individualmente para cada modelo.
- **Limiar escolhido entre dois valores:** foram comparados apenas 0,5 e 0,3; não houve varredura completa da curva Precision-Recall.
- **SMOTE vs. undersampling:** a comparação usa os hiperparâmetros escolhidos pela busca com SMOTE, portanto não é uma otimização independente de cada estratégia.
- **Teste usado apenas para o modelo final:** somente o XGBoost + SMOTE foi avaliado no teste; as comparações entre modelos são todas de validação.
- **Poucas fraudes na validação:** com 69 fraudes, cada fraude a mais ou a menos altera o recall em cerca de 1,4 ponto percentual (no teste, com 148, cerca de 0,7).
- **Divisão aleatória, não temporal:** a separação é estratificada, não cronológica, e `Time` permanece como variável preditora.
- **SHAP em amostra pequena:** o resumo global usa as 100 primeiras observações da validação; com fraude em ~0,17% dos registros, essa amostra tende a ter poucas fraudes. As variáveis são anonimizadas e a interpretação não indica causalidade.
- **Sem features sequenciais:** a base não possui identificador de cartão ou conta, o que impede a criação de variáveis por cliente.

---

## 📜 Histórico de decisões

<details>
<summary><b>Resumo organizado (clique para expandir)</b></summary>

1. **Revisão do Random Forest:** a recomendação foi acompanhar `fit` e `predict` de métricas da classe fraude, em vez de avaliar somente pela acurácia.
2. **Auditoria do notebook:** foram encontrados riscos de vazamento (*data leakage*): scaler ajustado antes da divisão, SMOTE aplicado à base completa e limiar 0,30 aplicado às probabilidades da Regressão Logística em vez das do XGBoost. O fluxo foi reorganizado em treino, validação e teste estratificados; transformações e amostragem passaram a ocorrer somente no treino.
3. **Organização das etapas:** o notebook passou a seguir exploração dos dados, preparação, modelos baseline, avaliação, ajuste de limiar e hiperparâmetros e explicabilidade com SHAP.
4. **Recomendações adicionais:** SMOTE e undersampling foram comparados; o Random Forest foi colocado em um Pipeline com limiar; a busca do GridSearchCV foi ampliada; e modelos adicionais foram avaliados pelas métricas da classe fraude.
5. **Features temporais:** a sugestão de criar sequências por cliente foi mantida como pendência documentada, porque os dados não têm identificador de cartão ou conta. Criá-las usando somente `Time` misturaria transações de pessoas diferentes.
6. **Documentação:** as conclusões foram atualizadas com os resultados da validação e do teste, e este README reúne a descrição do projeto e o registro consolidado das decisões.

</details>

---

## 🚀 Como reproduzir

### Estrutura do repositório

```
.
├── README.md                         # documentação principal do projeto
├── LICENSE                           # licença do repositório
├── requirements.txt                  # dependências Python
├── base-de-conhecimento/
│   └── RESUMO.md                     # fundamentos teóricos e metodologia
├── images/
│   ├── importancia_variaveis_xgboost_baseline.png
│   ├── pr_teste_xgboost_smote.png
│   ├── pr_validacao_regressao_logistica.png
│   ├── roc_validacao_regressao_logistica.png
│   ├── shap_resumo_global.png
│   └── shap_waterfall_fraude.png
└── notebook/
    └── deteccao_fraude.ipynb         # análise, modelos e avaliação
```

### Passo a passo

1. Clone o repositório e crie um ambiente virtual (o notebook foi executado em **Python 3.14**).
2. Instale as dependências: `pip install -r requirements.txt`.
3. Abra o notebook [`deteccao_fraude.ipynb`](./notebook/deteccao_fraude.ipynb) e execute as células **em ordem**. O notebook carrega a base pelo URL definido nele, então é necessário acesso à internet.

**Bibliotecas utilizadas:** Pandas, NumPy, Scikit-learn, Imbalanced-learn, XGBoost, SHAP e Matplotlib.
