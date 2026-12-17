# Base de Conhecimento: Detecção de Anomalias em Transações Financeiras com Python

Documento consolidado de suporte teórico, metodológico e prático para o desenvolvimento, interpretação e avaliação de modelos de Aprendizado de Máquina aplicados à detecção de fraudes em cartões de crédito. Esta base de conhecimento fundamenta as decisões técnicas adotadas no projeto **Detecção de Anomalias em Transações com Python**, desenvolvido no âmbito do bootcamp **Santander - Dados com Python e IA** em parceria com a **Digital Innovation One (DIO)** e instruído pela especialista Dra. Isadora Garcia Ferrão.

## Sumário

1. [1. Fundamentos Tecnológicos: Da Regra Fixa à IA Preditiva em Finanças](#1-fundamentos-tecnológicos-da-regra-fixa-à-ia-preditiva-em-finanças)
2. [2. O Desafio do Desbalanceamento Severo: A Armadilha da Acurácia de 99,8%](#2-o-desafio-do-desbalanceamento-severo-a-armadilha-da-acurácia-de-998)
   1. [A Ilusão da Acurácia Simples](#a-ilusão-da-acurácia-simples)
   2. [Estratégias de Reamostragem e Ponderação: Combinações Integradas no Pipeline](#estratégias-de-reamostragem-e-ponderação-combinações-integradas-no-pipeline)
3. [3. Pré-Processamento de Dados e Prevenção de Vazamento (*Data Leakage*)](#3-pré-processamento-de-dados-e-prevenção-de-vazamento-data-leakage)
   1. [Tratamento das Variáveis Contínuas (`Amount` e `Time`)](#tratamento-das-variáveis-contínuas-amount-e-time)
   2. [Divisão dos Dados e Arquitetura de Pipelines](#divisão-dos-dados-e-arquitetura-de-pipelines)
4. [4. Algoritmos e Famílias de Modelos para Detecção de Anomalias](#4-algoritmos-e-famílias-de-modelos-para-detecção-de-anomalias)
   1. [Abordagens Não-Supervisionadas e Semi-Supervisionadas](#abordagens-não-supervisionadas-e-semi-supervisionadas)
   2. [Abordagens Supervisionadas e Modelos de Ensemble](#abordagens-supervisionadas-e-modelos-de-ensemble)
5. [5. Mapeamento de Métricas: Curva Precision-Recall vs. Curva ROC e o Conceito de AUC](#5-mapeamento-de-métricas-curva-precision-recall-vs-curva-roc-e-o-conceito-de-auc)
   1. [Clarificação Conceitual: Curva vs. AUC (Area Under the Curve)](#clarificação-conceitual-curva-vs-auc-area-under-the-curve)
   2. [Matriz de Confusão em Prevenção a Fraudes](#matriz-de-confusão-em-prevenção-a-fraudes)
   3. [Formulação Matemática das Métricas de Interesse](#formulação-matemática-das-métricas-de-interesse)
   4. [Superioridade da Área PR-AUC (Average Precision) sobre a ROC-AUC em Fraude](#superioridade-da-área-pr-auc-average-precision-sobre-a-roc-auc-em-fraude)
   5. [Calibração do Limiar de Decisão (*Decision Threshold*)](#calibração-do-limiar-de-decisão-decision-threshold)
6. [6. Explicabilidade dos Modelos (XAI) com SHAP em Sistemas Financeiros](#6-explicabilidade-dos-modelos-xai-com-shap-em-sistemas-financeiros)
   1. [Visualizações Globais de Importância: Gráfico de Barras vs. Gráfico Beeswarm](#visualizações-globais-de-importância-gráfico-de-barras-vs-gráfico-beeswarm)
   2. [Explicabilidade Local e Conversão de Log-Odds para Probabilidade (Gráfico Waterfall)](#explicabilidade-local-e-conversão-de-log-odds-para-probabilidade-gráfico-waterfall)
      1. [Exemplo Prático de Conversão de Log-Odds para Probabilidade:](#exemplo-prático-de-conversão-de-log-odds-para-probabilidade)
7. [7. Da Teoria à Prática: O Pipeline de Referência do Repositório](#7-da-teoria-à-prática-o-pipeline-de-referência-do-repositório)
   1. [Resultados Obtidos na Etapa de Validação (Limiar de Decisão 0,3)](#resultados-obtidos-na-etapa-de-validação-limiar-de-decisão-03)
   2. [Escolha do Modelo e Avaliação no Conjunto de Teste](#escolha-do-modelo-e-avaliação-no-conjunto-de-teste)
   3. [Recomendações e Monitoramento de Data Drift](#recomendações-e-monitoramento-de-data-drift)

---

## 1. Fundamentos Tecnológicos: Da Regra Fixa à IA Preditiva em Finanças

A transformação digital no setor bancário e de meios de pagamento exigiu uma transição fundamental na arquitetura de prevenção a fraudes: a substituição de motores baseados em regras estáticas de negócio por arquiteturas de Inteligência Artificial Preditiva fundamentadas em aprendizado estatístico.

Para estruturar corretamente um pipeline analítico, é essencial compreender a hierarquia conceitual que organiza essa disciplina:

*   **Inteligência Artificial (IA)**: O campo abrangente da ciência da computação voltado para o desenvolvimento de sistemas capazes de simular a tomada de decisão humana, incluindo lógica simbólica, sistemas especialistas e algoritmos de aprendizado.
*   **Machine Learning (ML)**: Subconjunto da Inteligência Artificial composto por métodos estatísticos que aprendem padrões diretamente a partir de dados históricos, aprimorando seu desempenho em tarefas específicas sem a necessidade de programação explícita de regras.
*   **Deep Learning (DL)**: Subconjunto do Machine Learning baseado em redes neurais artificiais profundas com múltiplas camadas ocultas, projetado para extrair automaticamente representações abstratas de dados de alta dimensão ou não estruturados.

No contexto bancário, a **IA Preditiva** atua identificando padrões em dados históricos e aplicando esses padrões para inferir a probabilidade de eventos futuros ou anômalos. Enquanto os sistemas tradicionais dependiam de regras rígidas (como a rejeição automática de qualquer transação acima de um valor fixo), a IA Preditiva analisa o perfil comportamental contínuo do cliente. Ela consegue identificar que uma compra de valor moderado realizada em um horário atípico ou em uma localização geográfica inconsistente representa um desvio estatístico significativo para aquele perfil específico.

---

## 2. O Desafio do Desbalanceamento Severo: A Armadilha da Acurácia de 99,8%

O principal obstáculo na modelagem de detecção de fraudes financeiras é a assimetria extrema entre a classe legítima e a classe fraudulenta. Em bases reais de cartões de crédito, como o conjunto de dados `creditcard.csv`, as transações fraudulentas representam uma fração minúscula do volume total — aproximadamente **0,17%** dos registros (492 fraudes em 284.807 transações).

### A Ilusão da Acurácia Simples

Em cenários com desbalanceamento extremo, a métrica tradicional de acurácia torna-se completamente enganosa. Um modelo ingênuo que simplesmente classifique **todas** as transações como legítimas alcançaria uma acurácia aparente de **99,83%**. No entanto, esse sistema seria totalmente inútil em ambiente operacional, pois falharia em capturar **100%** das fraudes ocorridas, resultando em prejuízos financeiros diretos. Por essa razão, a acurácia é descartada como critério de avaliação em projetos de anomalias financeiras.

### Estratégias de Reamostragem e Ponderação: Combinações Integradas no Pipeline

É fundamental ressaltar que as técnicas de amostragem e ajuste de pesos não são soluções mutuamente exclusivas que substituem a engenharia de atributos ou o algoritmo, mas sim **combinações integradas** dentro do pipeline de modelagem.

| Estratégia | Mecanismo de Ação | Vantagens Práticas | Riscos e Cuidados |
| :--- | :--- | :--- | :--- |
| **Oversampling (SMOTE)** | Sintetiza novas instâncias da classe minoritária via interpolação espacial entre vizinhos mais próximos (*Synthetic Minority Over-sampling Technique*). | Preserva a totalidade dos dados da classe legítima e expande a fronteira de decisão da classe fraude. | Pode elevar o tempo de processamento e gerar falsos positivos se criar amostras sintéticas sobre zonas de ruído. |
| **Undersampling (RandomUnderSampler)** | Remove aleatoriamente instâncias da classe majoritária até aproximar as proporções desejadas. | Reduz significativamente o volume de dados, acelerando o treinamento de modelos complexos. | Risco de descartar informações valiosas da classe legítima, degradando a precisão geral do classificador. |
| **Ponderação de Classe (`Class Weighting`)** | Ajusta a função de perda (ex: `scale_pos_weight` no XGBoost ou `class_weight='balanced'` no Random Forest), atribuindo penalidade superior aos erros na classe minoritária. | Mantém a distribuição original dos dados sem gerar instâncias sintéticas ou descartar amostras reais. | Exige sintonia fina dos hiperparâmetros de ponderação para evitar alarmes excessivos. |

---

## 3. Pré-Processamento de Dados e Prevenção de Vazamento (*Data Leakage*)

A integridade do pipeline de dados condiciona a validade estatística e a capacidade de generalização dos modelos preditivos em ambiente de produção.

### Tratamento das Variáveis Contínuas (`Amount` e `Time`)

Variáveis monetárias e temporais em bases transacionais frequentemente exibem distribuição com forte assimetria à direita (*positive skewness*) e a presença de valores discrepantes (*outliers*) de grande magnitude.

1.  **Transformação Logarítmica (`np.log1p`)**: A aplicação da transformação $f(x) = \ln(1 + x)$ comprime a escala das transações de alto valor e aproxima a distribuição de uma curva normal, facilitando a convergência dos estimadores estatísticos.
2.  **Padronização (`StandardScaler` / `RobustScaler`)**: Centraliza as variáveis na média zero e escala para variância unitária (ou utiliza a mediana e o intervalo interquartil no caso do `RobustScaler`). Esse processo é indispensável para algoritmos sensíveis à magnitude dos atributos, garantindo que variáveis contínuas não dominem a computação de gradientes ou distâncias.

### Divisão dos Dados e Arquitetura de Pipelines

Para garantir uma medição imparcial do desempenho e eliminar qualquer risco de vazamento de informações, a estruturação da partição dos dados e do pré-processamento deve seguir critérios bem definidos:

*   **Divisão Aleatória Estratificada (Projeto)**: O projeto utiliza uma divisão aleatória estratificada (`train_test_split` com preservação de classe), mantendo a proporção exata de 0,17% de fraudes em todas as partições (Treino, Validação e Teste). O conjunto de teste é isolado no início do processo e permanece intocado até a avaliação final.
*   **Divisão Temporal (*Temporal Train-Test Split*) — A Título de Informação**: Em sistemas de produção onde os dados possuem carimbo de data/hora (*timestamps*) sequenciais, a boa prática recomendada é a divisão temporal (treinar com o passado e testar com o futuro) para evitar vazamento de dados do futuro para o passado. Esta informação é apresentada **a título de diretriz conceitual** para evolução de projetos em séries temporais reais.
*   **Encapsulamento em Pipelines (`ImbPipeline`)**: O escalonador (`StandardScaler`) e os estimadores de amostragem (`SMOTE` ou `RandomUnderSampler`) devem ser combinados dentro de um pipeline e ajustados exclusivamente com os dados de treino de cada *fold*. Isso impede que estatísticas das bases de validação ou teste contaminem a fase de treinamento.

---

## 4. Algoritmos e Famílias de Modelos para Detecção de Anomalias

O ecossistema de modelagem para detecção de anomalias engloba abordagens não-supervisionadas (focadas na identificação de desvios populacionais) e supervisionadas (focadas na discriminação explícita de instâncias).

### Abordagens Não-Supervisionadas e Semi-Supervisionadas

Estas técnicas são indicadas quando não há disponibilidade de rótulos históricos confiáveis ou quando o objetivo é identificar novos vetores de fraude não catalogados:

*   **Isolation Forest**: Algoritmo baseado em árvores que isola observações realizando particionamentos aleatórios dos atributos. Como as anomalias são raras e possuem valores atípicos, elas exigem um número menor de divisões na estrutura da árvore para serem isoladas em comparação com instâncias normais.
*   **One-Class SVM**: Constrói uma fronteira delimitadora (hiperplano) em torno da região de maior densidade das instâncias normais em um espaço de alta dimensão. Qualquer ponto localizado fora dessa fronteira é rotulado como anomalia.
*   **Local Outlier Factor (LOF)**: Computa a densidade local de uma observação em relação à densidade de seus k-vizinhos mais próximos. Padrões com densidade significativamente menor do que a de seus vizinhos são identificados como desvios locais.
*   **Autoencoders (Redes Neurais Profundas)**: Arquiteturas de Deep Learning treinadas exclusivamente para reconstruir a entrada original a partir de uma representação de baixa dimensão. Durante a inferência, transações anômalas geram um erro de reconstrução elevado, pois a rede não aprendeu a codificar esse padrão atípico.

### Abordagens Supervisionadas e Modelos de Ensemble

Quando há dados históricos rotulados, os algoritmos de aprendizado supervisionado combinados com estratégias de amostragem oferecem elevada capacidade discriminativa:

*   **Regressão Logística**: Atua como modelo de linha de base (*baseline*) linear e interpretável, mapeando a combinação linear dos atributos em probabilidade via função sigmoide.
*   **Random Forest & Balanced Random Forest**: Ensembles baseados no empacotamento (*bagging*) de árvores de decisão. A versão *Balanced* realiza a subamostragem automática do bootstrap para cada árvore da floresta.
*   **XGBoost (Extreme Gradient Boosting)**: Algoritmo de aumento de gradiente (*boosting*) altamente eficiente que constrói árvores sequenciais corrigindo os erros dos estimadores anteriores.
*   **HistGradientBoosting**: Variante otimizada para grandes volumes de dados que realiza a discretização (*binning*) prévia das variáveis contínuas, reduzindo a complexidade computacional do treinamento.

---

## 5. Mapeamento de Métricas: Curva Precision-Recall vs. Curva ROC e o Conceito de AUC

A escolha das métricas de avaliação em sistemas de prevenção à fraude deve refletir os impactos operacionais e financeiros das decisões do modelo.

### Clarificação Conceitual: Curva vs. AUC (Area Under the Curve)

Existe uma distinção técnica fundamental que deve ser mantida:
*   **Curva**: Refere-se à representação gráfica da variação do desempenho do modelo ao longo de diferentes limiares de decisão (ex: **Curva Precision-Recall** ou **Curva ROC**).
*   **AUC (Area Under the Curve)**: É a mensuração escalar numérica da **área localizada sob essa curva** (ex: **PR-AUC** ou **ROC-AUC**). Portanto, a AUC é um valor quantitativo (entre 0 e 1) resultante da integração da curva, e não a curva propriamente dita.

### Matriz de Confusão em Prevenção a Fraudes

A matriz de confusão mapeia os acertos e erros do classificador em relação ao cenário real:

| Categoria | Previsto: Legítima (0) | Previsto: Fraude (1) |
| :--- | :--- | :--- |
| **Real: Legítima (0)** | **Verdadeiro Negativo (VN)**: Transação normal aprovada sem fricção para o cliente. | **Falso Positivo (FP)**: Alarme falso; gera bloqueio indevido ou envio para análise manual. |
| **Real: Fraude (1)** | **Falso Negativo (FN)**: Fraude não capturada; resulta em prejuízo financeiro direto e chargeback. | **Verdadeiro Positivo (VP)**: Fraude detectada e bloqueada com sucesso pelo sistema. |

### Formulação Matemática das Métricas de Interesse

$$\text{Recall (Sensibilidade)} = \frac{\text{VP}}{\text{VP} + \text{FN}}$$

$$\text{Precisão} = \frac{\text{VP}}{\text{VP} + \text{FP}}$$

$$\text{F1-Score} = 2 \cdot \frac{\text{Precisão} \cdot \text{Recall}}{\text{Precisão} + \text{Recall}}$$

*   **Recall (Sensibilidade)**: Mede a porcentagem de fraudes reais que o modelo conseguiu capturar. Em cenários de fraude bancária, o Recall é priorizado para minimizar o prejuízo financeiro provocado por Falsos Negativos.
*   **Precisão**: Indica a proporção de transações rotuladas como fraude que realmente eram fraudulentas. Uma precisão reduzida implica em alto custo operacional devido ao volume de alarmes falsos.
*   **F1-Score**: Média harmônica entre Precisão e Recall, utilizada para resumir o equilíbrio entre a captura de fraudes e a geração de alarmes.

### Superioridade da Área PR-AUC (Average Precision) sobre a ROC-AUC em Fraude

A **Curva ROC** plota a Taxa de Verdadeiros Positivos contra a Taxa de Falsos Positivos. Como o denominador da Taxa de Falsos Positivos inclui a totalidade dos negativos reais — que em bases altamente desbalanceadas é gigantesco —, a curva ROC tende a apresentar uma área **ROC-AUC** artificialmente elevada (ex: 0,98 ou 0,99), mascarando milhares de Falsos Positivos.

A **Curva Precision-Recall** plota a Precisão diretamente em função do Recall. A métrica **PR-AUC** (ou *Average Precision* - AP) computa a área sob a curva PR. Por não incluir o volume total de Verdadeiros Negativos em sua formulation, a PR-AUC expõe com clareza a queda de precisão associada ao aumento do Recall, tornando-se o indicador quantitativo mais confiável para problemas com desbalanceamento severo.

### Calibração do Limiar de Decisão (*Decision Threshold*)

Os classificadores utilizam por padrão o limiar de probabilidade de 0,5. No entanto, ajustar esse limiar altera o perfil operacional:

*   **Redução do Limiar (ex: de 0,5 para 0,3)**: Aumenta a sensibilidade do modelo, elevando o **Recall** (captura-se mais fraudes) ao custo de reduzir a **Precisão** (gerando mais alertas falsos para investigação).
*   **Elevação do Limiar (ex: de 0,5 para 0,7)**: Exige maior certeza do modelo para disparar o alerta, aumentando a **Precisão** e reduzindo o impacto na experiência do cliente, porém elevando o risco de Falsos Negativos.

---

## 6. Explicabilidade dos Modelos (XAI) com SHAP em Sistemas Financeiros

No setor bancário e de pagamentos, exigências regulatórias e de compliance demandam que decisões automatizadas ofereçam transparência e auditabilidade.

O método **SHAP (Shapley Additive exPlanations)** fundamenta-se na Teoria dos Jogos Cooperativos para calcular a contribuição individual de cada atributo preditivo no resultado final gerado pelo modelo.

### Visualizações Globais de Importância: Gráfico de Barras vs. Gráfico Beeswarm

Existem duas formas principais de visualizar a importância global dos atributos via SHAP:

1.  **Gráfico de Barras (Bar Plot) — Utilizado no Projeto**: Apresenta a média dos valores absolutos dos SHAP values ($\text{média } |\text{SHAP}|$) para cada variável. No projeto de referência, este gráfico identifica as variáveis de maior relevância global, ordenando atributos como `V14` (média |SHAP| de 1,2588), `V4` (1,1833), `V12` (0,4399) e `V10` (0,4016). O gráfico de barras indica a magnitude do impacto global, mas não mostra a direção da relação (se valores altos ou baixos da variável aumentam o risco).
2.  **Gráfico Beeswarm (Summary Plot) — A Título de Informação**: Exibe todos os pontos de dados da amostra, onde a posição no eixo horizontal representa o valor SHAP (impacto na probabilidade) e a cor do ponto representa o valor original do atributo (azul para valores baixos, vermelho para valores altos). Isso permite realizar a **Análise de Magnitude e Direção** (por exemplo, verificar que valores muito baixos de `V14` elevam o risco de fraude). Esta explicação é apresentada **a título de informação** sobre técnicas avançadas de XAI.

### Explicabilidade Local e Conversão de Log-Odds para Probabilidade (Gráfico Waterfall)

A explicabilidade local analisa individualmente uma transação específica. Em modelos como XGBoost e Regressão Logística, o cálculo interno dos SHAP values ocorre no espaço de **log-odds** (a margem de decisão linear antes da transformação logística).

Para interpretar a pontuação final da transação em termos de probabilidade perceptível (de 0 a 1 ou 0% a 100%), utiliza-se a conversão matemática pela **Função Sigmoide (Logística)**:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

#### Exemplo Prático de Conversão de Log-Odds para Probabilidade:

1.  **Valor Base em Log-Odds ($E[f(x)]$)**: O ponto de partida do modelo no espaço de log-odds representa o risco médio da população. No projeto, o valor base é $z_{\text{base}} = -6{,}907$, o que corresponde à probabilidade base da proporção de fraudes de aproximadamente $0{,}001$ ($0{,}1\%$), pois:
    $$\sigma(-6{,}907) = \frac{1}{1 + e^{6{,}907}} \approx 0{,}001005 \quad (0{,}1\%)$$

2.  **Acúmulo das Contribuições SHAP**: Para uma transação altamente suspeita, as contribuições individuais dos atributos (ex: `V14`, `V4`, `V12`) somam valores SHAP positivos expressivos ao log-odds base, resultando no valor final em log-odds de:
    $$f(x) = 5{,}352$$

3.  **Conversão para Probabilidade Final**: Aplicando a função sigmoide ao log-odds final $z = 5{,}352$:
    $$\sigma(5{,}352) = \frac{1}{1 + e^{-5{,}352}} = \frac{1}{1 + 0{,}004738} \approx 0{,}99528 \quad \mathbf{(99{,}53\%)}$$

O gráfico *waterfall* ilustra exatamente essa trajetória: inicia no valor base de log-odds ($-6{,}907$), soma o impacto de cada atributo até atingir $5{,}352$, e a função sigmoide converte o resultado final na probabilidade de fraude de **99,53%**.

---

## 7. Da Teoria à Prática: O Pipeline de Referência do Repositório

O repositório de referência aplica de forma integrada os conceitos discutidos nesta base de conhecimento sobre a base de cartões de crédito `creditcard.csv` (composta por 284.807 transações e 31 variáveis preditoras).

### Resultados Obtidos na Etapa de Validação (Limiar de Decisão 0,3)

A avaliação dos modelos conduzida na partição de validação (39.873 transações, contendo 69 fraudes reais) posicionou a combinação **XGBoost + SMOTE** entre os **top modelos em resultados**, conforme atualizado nas informações do repositório:

| Modelo Avaliado | Pipeline e Amostragem | Recall (%) | Precisão (%) | F1-Score (%) | Total de Alertas | Fraudes Capturadas (de 69) | Falsos Positivos |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **XGBoost + SMOTE** | ImbPipeline com StandardScaler e SMOTE | **95,65%** | **4,00%** | **7,69%** | **1.648** | **66** | **1.582** |
| Balanced Random Forest | Reamostragem em Bootstrap | 95,65% | 2,98% | 5,77% | 2.217 | 66 | 2.151 |
| XGBoost + Undersampling | ImbPipeline com RandomUnderSampler | 95,65% | 2,68% | 5,22% | 2.460 | 66 | 2.394 |
| HistGradientBoosting | Class Weight (`balanced`) | 88,41% | 23,55% | 37,20% | 259 | 61 | 198 |
| XGBoost Baseline | `scale_pos_weight=10` | 85,51% | 96,72% | 90,77% | 61 | 59 | 2 |
| Random Forest (Pipeline) | Pipeline com `class_weight="balanced"` | 85,51% | 54,13% | 66,29% | 109 | 59 | 50 |
| Regressão Logística | Pipeline com StandardScaler | 71,01% | 89,09% | 79,03% | 55 | 49 | 6 |

### Escolha do Modelo e Avaliação no Conjunto de Teste

1.  **Justificativa de Seleção**: O modelo **XGBoost + SMOTE** (com limiar ajustado em 0,3) destacou-se no topo do ranking de validação por alcançar o Recall máximo de **95,65%** (empatado na liderança de captura de 66 fraudes), apresentando a menor quantidade de alarmes falsos entre os modelos de sensibilidade máxima.
2.  **Desempenho no Teste Final (85.443 transações, 148 fraudes reais)**:
    *   **Recall**: **0,89** (detectou 131 das 148 fraudes no conjunto de teste).
    *   **Precisão**: **0,04** (gerou 3.544 falsos positivos para 131 fraudes capturadas).
    *   **F1-Score**: **0,07**.
    *   **Área PR-AUC (Average Precision)**: **0,7084**.

### Recomendações e Monitoramento de Data Drift

Para a evolução contínua da arquitetura do repositório em ambiente de produção, recomendam-se as seguintes diretrizes:

*   **Engenharia de Recursos Sequenciais**: Inclusão de variáveis temporais com janelas móveis por cliente (ex: volume acumulado de transações nas últimas 1, 6 e 24 horas).
*   **Monitoramento de Data Drift com Teste Kolmogorov-Smirnov (KS)**: Implementação de rotinas baseadas no teste estatístico de **Kolmogorov-Smirnov (KS)** para monitorar alterações na distribuição empírica das variáveis de entrada $P(X)$ ao longo do tempo (**Data Drift**). A identificação de Data Drift aciona alertas para reavaliação dos modelos antes que a degradação de desempenho comprometa a operação.
