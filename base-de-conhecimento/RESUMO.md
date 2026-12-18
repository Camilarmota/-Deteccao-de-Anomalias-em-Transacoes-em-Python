# Base de Conhecimento: Detecção de Anomalias em Transações Financeiras com Python

Documento consolidado de suporte teórico, metodológico e prático para o desenvolvimento e interpretação de modelos de Aprendizado de Máquina aplicados à detecção de fraudes em cartões de crédito. Esta base de conhecimento fundamenta as decisões técnicas adotadas no projeto **Detecção de Anomalias em Transações com Python**, desenvolvido no âmbito do bootcamp **Santander - Dados com Python e IA** em parceria com a **Digital Innovation One (DIO)** e instruído pela especialista Dra. Isadora Garcia Ferrão.

| Ficha rápida | |
|---|---|
| **Tema** | Detecção de fraude em cartão de crédito com dados extremamente desbalanceados |
| **Base de dados** | `creditcard.csv` · 284.807 transações · fraude ≈ **0,17%** (492 fraudes) |
| **Modelo final** | XGBoost + SMOTE, limiar de decisão **0,3** |
| **Métricas-chave** | Recall, Precisão, F1, PR-AUC (Average Precision) e matriz de confusão |
| **Ferramentas** | Python · pandas · scikit-learn · imbalanced-learn · XGBoost · SHAP |

---

## 🧭 Como usar esta base

Cada bloco colorido indica a natureza da informação:

> [!NOTE]
> **🔬 No projeto** — conceito aplicado no notebook ou no repositório, com números reais.

> [!IMPORTANT]
> **📚 Informação complementar** — conteúdo correto e relevante para entender o assunto, mas **não aplicado no projeto**.

> [!TIP]
> **💼 Exemplo corporativo** — situação ilustrativa do dia a dia de bancos e empresas de pagamento (valores hipotéticos, quando indicado).

**Trilhas de leitura sugeridas**

| Se você quer... | Leia |
|---|---|
| Entender o problema e o contexto | Seções 1 e 2 |
| Entender como o projeto foi construído sem erros metodológicos | Seções 3 e 4 |
| Saber ler e defender os resultados | Seções 5, 6 e 7 |
| Consultar um termo rapidamente | Seção 8 (Glossário) |
| Tirar dúvidas comuns de entrevista ou apresentação | Seção 9 (FAQ) |

---

## ⚡ Resumo em 60 segundos

| Pergunta | Resposta curta |
|---|---|
| Qual é o problema? | Fraudes são ≈ 0,17% das transações; a classe legítima domina |
| Por que não usar acurácia? | Prever "tudo legítimo" daria 99,83% de acurácia e capturaria 0% das fraudes |
| Como lidar com o desbalanceamento? | Reamostragem (SMOTE, undersampling) ou ponderação de classe, **somente no treino** |
| Como evitar vazamento de dados? | Divisão estratificada, teste isolado e scaler/SMOTE dentro de pipelines |
| Quais métricas importam? | Recall, Precisão, F1 e a curva Precision-Recall (PR-AUC) |
| Qual foi o modelo final? | XGBoost + SMOTE com limiar 0,3 |
| Qual foi o resultado no teste? | Recall 0,89 (131 de 148 fraudes), precisão 0,04, 3.544 falsos positivos |
| Como explicar as decisões? | SHAP: `V14` e `V4` dominam; o waterfall explica uma transação individual |

---

## 📑 Sumário

1. [Fundamentos Tecnológicos: Da Regra Fixa à IA Preditiva em Finanças](#1-fundamentos-tecnológicos-da-regra-fixa-à-ia-preditiva-em-finanças)
2. [O Desafio do Desbalanceamento Severo: A Armadilha da Acurácia de 99,8%](#2-o-desafio-do-desbalanceamento-severo-a-armadilha-da-acurácia-de-998)
3. [Pré-Processamento de Dados e Prevenção de Vazamento (*Data Leakage*)](#3-pré-processamento-de-dados-e-prevenção-de-vazamento-data-leakage)
4. [Algoritmos e Famílias de Modelos para Detecção de Anomalias](#4-algoritmos-e-famílias-de-modelos-para-detecção-de-anomalias)
5. [Mapeamento de Métricas: Por Que a Curva PR (PR-AUC) Supera a Curva ROC (ROC-AUC) em Fraude](#5-mapeamento-de-métricas-por-que-a-curva-pr-pr-auc-supera-a-curva-roc-roc-auc-em-fraude)
6. [Explicabilidade dos Modelos (XAI) com SHAP em Sistemas Financeiros](#6-explicabilidade-dos-modelos-xai-com-shap-em-sistemas-financeiros)
7. [Da Teoria à Prática: O Pipeline de Referência do Repositório](#7-da-teoria-à-prática-o-pipeline-de-referência-do-repositório)
8. [Glossário](#8-glossário)
9. [Perguntas Frequentes (FAQ)](#9-perguntas-frequentes-faq)
10. [Referências para Aprofundamento](#10-referências-para-aprofundamento)

---

## 1. Fundamentos Tecnológicos: Da Regra Fixa à IA Preditiva em Finanças

A transformação digital no setor bancário e de meios de pagamento exigiu uma transição fundamental na arquitetura de prevenção a fraudes: a combinação de motores baseados em regras estáticas de negócio com arquiteturas de Inteligência Artificial Preditiva fundamentadas em aprendizado estatístico.

Para estruturar corretamente um pipeline analítico, é essencial compreender a hierarquia conceitual que organiza essa disciplina:

*   **Inteligência Artificial (IA)**: O campo abrangente da ciência da computação voltado para o desenvolvimento de sistemas capazes de simular a tomada de decisão humana, incluindo lógica simbólica, sistemas especialistas e algoritmos de aprendizado.
*   **Machine Learning (ML)**: Subconjunto da Inteligência Artificial composto por métodos estatísticos que aprendem padrões diretamente a partir de dados históricos, aprimorando seu desempenho em tarefas específicas sem a necessidade de programação explícita de regras.
*   **Deep Learning (DL)**: Subconjunto do Machine Learning baseado em redes neurais artificiais profundas com múltiplas camadas ocultas, projetado para extrair automaticamente representações abstratas de dados de alta dimensão ou não estruturados.

```mermaid
flowchart TB
    subgraph IA["Inteligência Artificial (IA)"]
        direction TB
        S["Lógica simbólica e sistemas especialistas"]
        subgraph ML["Machine Learning (ML)"]
            direction TB
            M["Regressão Logística · Random Forest · XGBoost"]
            subgraph DL["Deep Learning (DL)"]
                D["Redes neurais profundas · Autoencoders"]
            end
        end
    end
```

No contexto bancário, a **IA Preditiva** atua identificando padrões em dados históricos e aplicando esses padrões para inferir a probabilidade de eventos futuros ou anômalos. Enquanto os sistemas tradicionais dependiam de regras rígidas (como a rejeição automática de qualquer transação acima de um valor fixo), a IA Preditiva analisa o perfil comportamental contínuo do cliente. Ela consegue identificar que uma compra de valor moderado realizada em um horário atípico ou em uma localização geográfica inconsistente representa um desvio estatístico significativo para aquele perfil específico.

> [!IMPORTANT]
> **📚 Informação complementar — regras e modelos coexistem.** Na prática, as duas abordagens se combinam: regras costumam cobrir casos claros e determinísticos (por exemplo, um cartão já reportado como roubado), enquanto o modelo preditivo atribui uma pontuação de risco às demais transações.
>
> | Aspecto | Regras estáticas de negócio | IA Preditiva |
> |---|---|---|
> | Lógica | Condições fixas definidas por analistas | Padrões aprendidos de dados históricos |
> | Pontos fortes | Simples, transparente, determinística | Captura combinações sutis de variáveis e se adapta com retreinamento |
> | Limites | Fácil de contornar, rígida, manutenção manual | Exige dados rotulados, monitoramento e explicabilidade |

> [!TIP]
> **💼 Exemplo corporativo (ilustrativo) — fluxo de uma transação em um banco**
>
> ```mermaid
> flowchart LR
>     T["Transação"] --> R{"Regras de negócio<br/>(casos claros)"}
>     R -- "violação clara" --> B["Bloquear"]
>     R -- "passou" --> M["Modelo de IA preditiva<br/>(probabilidade de fraude)"]
>     M -- "probabilidade ≥ limiar" --> A["Alerta: análise manual"]
>     M -- "probabilidade < limiar" --> OK["Aprovar"]
> ```

> [!NOTE]
> **🔬 No projeto:** apenas o bloco do **modelo preditivo** é implementado, sobre transações individuais. A base não possui identificador de cliente ou cartão, então não há perfil comportamental por cliente.

---

## 2. O Desafio do Desbalanceamento Severo: A Armadilha da Acurácia de 99,8%

O principal obstáculo na modelagem de detecção de fraudes financeiras é a assimetria extrema entre a classe legítima e a classe fraudulenta. Em bases reais de cartões de crédito, como o conjunto de dados `creditcard.csv`, as transações fraudulentas representam uma fração minúscula do volume total — aproximadamente **0,17%** dos registros (492 fraudes em 284.807 transações).

> [!TIP]
> **💼 Exemplo corporativo:** em uma carteira de 1 milhão de transações com essa taxa, apenas cerca de **1.700** seriam fraudes. Uma equipe de risco procura essas agulhas em um palheiro de 998 mil transações legítimas.

> [!NOTE]
> **🔬 No projeto:** das 492 fraudes, **69** estão na validação e **148** no teste (valores impressos no notebook); as 275 restantes ficam no treino (valor derivado). O total de 492 é o documentado para a base, mas não aparece impresso no notebook.

### A Ilusão da Acurácia Simples

Em cenários com desbalanceamento extremo, a métrica tradicional de acurácia torna-se completamente enganosa. Um modelo ingênuo que simplesmente classifique **todas** as transações como legítimas alcançaria uma acurácia aparente de **99,83%**. No entanto, esse sistema seria totalmente inútil em ambiente operacional, pois falharia em capturar **100%** das fraudes ocorridas, resultando em prejuízos financeiros diretos. Por essa razão, a acurácia é descartada como critério de avaliação em projetos de anomalias financeiras.

> [!NOTE]
> **🔬 No projeto (conjunto de teste, 85.443 transações e 148 fraudes):**
>
> | Modelo | Acurácia | Recall (fraude) | Fraudes não detectadas |
> |---|---:|---:|---:|
> | Ingênuo ("tudo legítimo") | 99,83% | 0% | 148 |
> | Modelo final (XGBoost + SMOTE, limiar 0,3) | 0,96 | 0,89 | 17 |
>
> O modelo final tem acurácia **menor** e é muito mais útil: a acurácia sozinha premiaria o modelo errado.

### Estratégias de Reamostragem e Ajuste Algorítmico

Para evitar que os algoritmos de aprendizado ignorem a classe minoritária durante a otimização da função de perda, utilizam-se técnicas de amostragem no conjunto de treinamento:

| Estratégia | Mecanismo de Ação | Vantagens Práticas | Riscos e Desvantagens |
| :--- | :--- | :--- | :--- |
| **Oversampling (SMOTE)** | Sintetiza novas instâncias da classe minoritária via interpolação espacial entre vizinhos mais próximos (*Synthetic Minority Over-sampling Technique*). | Preserva a totalidade dos dados da classe legítima e expande a fronteira de decisão da classe fraude. | Aumenta o tempo de processamento e pode elevar o volume de falsos positivos se criar amostras em zonas de ruído. |
| **Undersampling (RandomUnderSampler)** | Remove aleatoriamente instâncias da classe majoritária até igualar as proporções entre as classes. | Reduz significativamente o volume de dados, acelerando o treinamento de modelos complexos. | Risco de descartar informações valiosas da classe legítima, degradando a precisão do modelo. |
| **Ponderação de Classe (`Class Weighting`)** | Ajusta a função de perda (ex: `scale_pos_weight` no XGBoost ou `class_weight='balanced'`), atribuindo uma penalidade superior aos erros na classe minoritária. | Mantém a distribuição original dos dados sem gerar instâncias sintéticas ou descartar amostras reais. | Exige sintonia fina dos hiperparâmetros de ponderação para evitar alarmes excessivos. |

> [!IMPORTANT]
> **📚 Informação complementar:** as técnicas de amostragem e de ajuste de pesos não substituem a engenharia de atributos nem a escolha do algoritmo. São **combinações integradas** dentro do pipeline de modelagem: cada modelo combina um algoritmo com uma estratégia de balanceamento.

> [!NOTE]
> **🔬 No projeto**, cada estratégia aparece em modelos diferentes:
>
> | Estratégia | Modelos que a utilizam |
> |---|---|
> | SMOTE | XGBoost + SMOTE (modelo final) |
> | Undersampling (`RandomUnderSampler`) | XGBoost + undersampling |
> | Ponderação de classe | XGBoost baseline (`scale_pos_weight=10`), Random Forest e HistGradientBoosting (`class_weight="balanced"`) |
> | Reamostragem interna ao algoritmo | Balanced Random Forest |

---

## 3. Pré-Processamento de Dados e Prevenção de Vazamento (*Data Leakage*)

A integridade do pipeline de dados condiciona a validade estatística e a capacidade de generalização dos modelos preditivos em ambiente de produção.

### Tratamento da Variável Monetária (`Amount`)

Variáveis monetárias em bases transacionais frequentemente exibem distribuição com forte assimetria à direita (*positive skewness*) e a presença de valores discrepantes (*outliers*) de grande magnitude.

1.  **Transformação Logarítmica (`np.log1p`)**: A aplicação da transformação $f(x) = \ln(1 + x)$ comprime a escala das transações de alto valor e aproxima a distribuição de uma curva normal, facilitando a convergência dos estimadores estatísticos.
2.  **Padronização (`StandardScaler`)**: Centraliza as variáveis na média zero e escala para variância unitária. Esse processo é indispensável para algoritmos sensíveis à magnitude dos atributos, garantindo que variáveis contínuas não dominem a computação de gradientes ou distâncias.

> [!TIP]
> **💼 Exemplo ilustrativo de compressão de escala com `np.log1p`:**
>
> | Valor da transação | 10 | 100 | 1.000 | 10.000 |
> |---|---:|---:|---:|---:|
> | `log1p(valor)` | 2,40 | 4,62 | 6,91 | 9,21 |
>
> Uma transação 1.000 vezes maior (10.000 contra 10) passa a ser apenas ≈ 3,8 vezes maior na escala logarítmica (9,21 contra 2,40), o que reduz o peso dos valores extremos.

> [!NOTE]
> **🔬 No projeto:** `Amount_log` é **adicionada** à base e a coluna `Amount` original é mantida. As 31 variáveis preditoras são `Time`, `V1` a `V28`, `Amount` e `Amount_log`.

> [!IMPORTANT]
> **📚 Informação complementar:** modelos baseados em árvores (Random Forest, XGBoost, HistGradientBoosting) não dependem da escala das variáveis; a padronização é essencial sobretudo para modelos como a Regressão Logística, que usam gradientes ou distâncias.

> [!IMPORTANT]
> **📚 Informação complementar — `RobustScaler`:** alternativa ao `StandardScaler` que centraliza os dados pela **mediana** e escala pelo **intervalo interquartil (IQR)**, o que o torna menos sensível a *outliers*. O projeto utiliza apenas o `StandardScaler`.

### Divisão Estratificada e Arquitetura de Pipelines

Para garantir uma medição imparcial do desempenho e eliminar o risco de vazamento de informações das partições de validação e teste para o treinamento, a divisão dos dados e o pré-processamento devem seguir diretrizes rígidas:

*   **Divisão Estratificada (56% Treino / 14% Validação / 30% Teste)**: A separação do conjunto de dados mantém a proporção praticamente idêntica de 0,17% de fraudes em todas as partições. O conjunto de teste é isolado no início do processo e permanece intocado até a avaliação final.
*   **Encapsulamento em Pipelines (`ImbPipeline`)**: O escalonador (`StandardScaler`) e os estimadores de amostragem (`SMOTE` ou `RandomUnderSampler`) devem ser ajustados exclusivamente com os dados de treino dentro de cada *fold* de validação cruzada. Isso impede que estatísticas da base de teste ou de validação contaminem a fase de treinamento.

```mermaid
flowchart LR
    A["Base completa"] --> B{"Split estratificado<br/>random_state=42"}
    B --> C["Treino · 56%"]
    B --> D["Validação · 14%"]
    B --> E["Teste · 30%<br/>(isolado até o fim)"]
    C --> F["Pipeline por fold:<br/>StandardScaler → SMOTE → modelo"]
    F --> G["Comparação de modelos<br/>e escolha do limiar"]
    D --> G
    G --> H["Avaliação final"]
    E --> H
```

> [!NOTE]
> **🔬 No projeto**, a divisão ocorre em duas etapas (70/30 para isolar o teste; depois 80/20 do restante para treino e validação). Proporção de fraudes por partição: validação 69/39.873 ≈ 0,173% e teste 148/85.443 ≈ 0,173%. O pipeline do modelo final é:
>
> ```python
> from imblearn.pipeline import Pipeline as ImbPipeline
>
> pipe = ImbPipeline([
>     ("scaler", StandardScaler()),
>     ("smote", SMOTE(random_state=42)),
>     ("model", XGBClassifier(eval_metric="logloss", random_state=42)),
> ])
> ```

> [!NOTE]
> **🔬 No projeto — erros evitados.** A auditoria do notebook encontrou e corrigiu estas falhas:
>
> | Prática incorreta | Por que é um problema | Correção aplicada |
> |---|---|---|
> | `StandardScaler` ajustado **antes** da divisão | Média e desvio padrão do teste influenciam o treino | Scaler dentro do pipeline, ajustado só no treino |
> | SMOTE aplicado à **base completa** | Amostras sintéticas são geradas a partir de vizinhos que depois caem na validação/teste | SMOTE somente nos dados de treino de cada *fold* |
> | Limiar 0,30 aplicado às probabilidades da Regressão Logística | Métricas do XGBoost calculadas com as probabilidades do modelo errado | Limiar aplicado às probabilidades do próprio modelo avaliado |

> [!IMPORTANT]
> **📚 Informação complementar — vazamento temporal e Divisão Temporal (*Temporal Train-Test Split*).** A divisão deste projeto é **aleatória estratificada**, não cronológica, e a variável `Time` permanece como preditora. Em sistemas de produção cujos dados possuem carimbo de data/hora (*timestamps*) sequencial, a boa prática é a **divisão temporal**: treinar com o passado e testar com o futuro, para evitar vazamento de dados do futuro para o passado. Esta informação é apresentada a título de diretriz conceitual, especialmente quando houver variáveis sequenciais por cliente.

---

## 4. Algoritmos e Famílias de Modelos para Detecção de Anomalias

O ecossistema de modelagem para detecção de anomalias engloba abordagens não-supervisionadas (focadas na identificação de desvios populacionais) e supervisionadas (focadas na discriminação explícita de instâncias).

```mermaid
flowchart TD
    Q{"Existem rótulos históricos<br/>confiáveis de fraude?"}
    Q -- "Sim" --> S["Aprendizado supervisionado<br/>+ reamostragem ou ponderação"]
    Q -- "Não ou poucos" --> U["Não/semi-supervisionado<br/>(detecção de desvios)"]
    S --> S1["Regressão Logística · Random Forest<br/>XGBoost · HistGradientBoosting"]
    U --> U1["Isolation Forest · One-Class SVM<br/>LOF · Autoencoders"]
```

### Abordagens Não-Supervisionadas e Semi-Supervisionadas

Estas técnicas são indicadas quando não há disponibilidade de rótulos históricos confiáveis ou quando o objetivo é identificar novos vetores de fraude não catalogados:

*   **Isolation Forest**: Algoritmo baseado em árvores que isola observações realizando particionamentos aleatórios dos atributos. Como as anomalias são raras e possuem valores atípicos, elas exigem um número menor de divisões na estrutura da árvore para serem isoladas em comparação com instâncias normais.
*   **One-Class SVM**: Constrói uma fronteira delimitadora (hiperplano) em torno da região de maior densidade das instâncias normais em um espaço de alta dimensão. Qualquer ponto localizado fora dessa fronteira é rotulado como anomalia.
*   **Local Outlier Factor (LOF)**: Computa a densidade local de uma observação em relação à densidade de seus k-vizinhos mais próximos. Padrões com densidade significativamente menor do que a de seus vizinhos são identificados como desvios locais.
*   **Autoencoders (Redes Neurais Profundas)**: Arquiteturas de Deep Learning treinadas exclusivamente para reconstruir a entrada original a partir de uma representação de baixa dimensão. Durante a inferência, transações anômalas geram um erro de reconstrução elevado, pois a rede não aprendeu a codificar esse padrão atípico.

> [!IMPORTANT]
> **📚 Informação complementar:** nenhuma das quatro técnicas acima foi usada neste projeto, que dispõe de rótulos históricos (`Class`) e, portanto, adota a abordagem supervisionada.

### Abordagens Supervisionadas e Modelos de Ensemble

Quando há dados históricos rotulados, os algoritmos de aprendizado supervisionado combinados com técnicas de reamostragem oferecem elevada capacidade discriminativa:

*   **Regressão Logística**: Atua como modelo de linha de base (*baseline*) linear e interpretável, mapeando a combinação linear dos atributos em probabilidade via função sigmoide.
*   **Random Forest & Balanced Random Forest**: Ensembles baseados no empacotamento (*bagging*) de árvores de decisão. A versão *Balanced* realiza a subamostragem automática do bootstrap para cada árvore da floresta.
*   **XGBoost (Extreme Gradient Boosting)**: Algoritmo de aumento de gradiente (*boosting*) altamente eficiente que constrói árvores sequenciais corrigindo os erros dos estimadores anteriores.
*   **HistGradientBoosting**: Variante otimizada para grandes volumes de dados que realiza a discretização (*binning*) prévia das variáveis contínuas, reduzindo a complexidade computacional do treinamento.

| Modelo | Família | Usado no projeto? |
|---|---|:---:|
| Isolation Forest · One-Class SVM · LOF · Autoencoders | Não/semi-supervisionada | ❌ |
| Regressão Logística | Supervisionada (linear) | ✅ |
| Random Forest · Balanced Random Forest | Supervisionada (*bagging*) | ✅ |
| XGBoost · HistGradientBoosting | Supervisionada (*boosting*) | ✅ |

---

## 5. Mapeamento de Métricas: Por Que a Curva PR (PR-AUC) Supera a Curva ROC (ROC-AUC) em Fraude

A escolha das métricas de avaliação em sistemas de prevenção à fraude deve refletir os impactos operacionais e financeiros das decisões do modelo.

### Clarificação Conceitual: Curva vs. AUC (*Area Under the Curve*)

Existe uma distinção técnica fundamental que deve ser mantida:

*   **Curva**: representação gráfica da variação do desempenho do modelo ao longo de diferentes limiares de decisão (ex: **Curva Precision-Recall** ou **Curva ROC**).
*   **AUC (*Area Under the Curve*)**: medida numérica da **área sob essa curva** (ex: **PR-AUC** ou **ROC-AUC**). A AUC é, portanto, um valor escalar entre 0 e 1 resultante da integração da curva, e não a curva propriamente dita.

### Matriz de Confusão em Prevenção a Fraudes

A matriz de confusão mapeia os acertos e erros do classificador em relação ao cenário real:

| Categoria | Previsto: Legítima (0) | Previsto: Fraude (1) |
| :--- | :--- | :--- |
| **Real: Legítima (0)** | **Verdadeiro Negativo (VN)**: Transação normal aprovada sem fricção para o cliente. | **Falso Positivo (FP)**: Alarme falso; gera bloqueio indevido ou envio para análise manual. |
| **Real: Fraude (1)** | **Falso Negativo (FN)**: Fraude não capturada; resulta em prejuízo financeiro direto e chargeback. | **Verdadeiro Positivo (VP)**: Fraude detectada e bloqueada com sucesso pelo sistema. |

### Formulação Matemática das Métricas de Interesse

A avaliação foca no desempenho relativo à classe minoritária (Classe 1):

$$\text{Recall (Sensibilidade)} = \frac{\text{VP}}{\text{VP} + \text{FN}}$$

$$\text{Precisão} = \frac{\text{VP}}{\text{VP} + \text{FP}}$$

$$\text{F1-Score} = 2 \cdot \frac{\text{Precisão} \cdot \text{Recall}}{\text{Precisão} + \text{Recall}}$$

*   **Recall (Sensibilidade)**: Mede a porcentagem de fraudes reais que o modelo conseguiu capturar. Em cenários de fraude bancária, o Recall é priorizado para minimizar o prejuízo financeiro causado por Falsos Negativos.
*   **Precisão**: Indica a proporção de transações rotuladas como fraude que realmente eram fraudulentas. Uma precisão reduzida implica em um custo operacional elevado devido ao volume de alertas falsos gerados.
*   **F1-Score**: Média harmônica entre Precisão e Recall, utilizada para sintetizar o equilíbrio entre a captura de fraudes e a geração de alarmes.

> [!NOTE]
> **🔬 No projeto — cálculo passo a passo com a matriz de confusão do teste** `[[81751, 3544], [17, 131]]`:
>
> | | Previsto: legítima | Previsto: fraude |
> |---|---:|---:|
> | **Real: legítima** | 81.751 (VN) | 3.544 (FP) |
> | **Real: fraude** | 17 (FN) | 131 (VP) |
>
> $$\text{Recall} = \frac{131}{131 + 17} \approx 0{,}885 \qquad \text{Precisão} = \frac{131}{131 + 3544} \approx 0{,}036 \qquad \text{F1} \approx 0{,}069$$
>
> Arredondados, esses valores são os 0,89 / 0,04 / 0,07 reportados pelo notebook.

> [!TIP]
> **💼 Exemplo corporativo (valores hipotéticos) — o custo decide o limiar.** Suponha que cada fraude não detectada custe **R$ 800** (perda + *chargeback*) e que cada alerta analisado manualmente custe **R$ 6**. Com a matriz do teste (17 FN e 3.675 alertas):
>
> | Cenário | Cálculo | Custo |
> |---|---|---:|
> | Com o modelo | 17 × R$ 800 + 3.675 × R$ 6 | R$ 35.650 |
> | Sem detecção alguma | 148 × R$ 800 | R$ 118.400 |
>
> (Simplificação: ignora regras já existentes e outros custos.) A razão de custos (800 : 6 ≈ 133 : 1) é o que justifica priorizar o Recall: quanto mais cara a fraude em relação ao alerta, mais vale baixar o limiar.

### Superioridade da Curva PR (PR-AUC) sobre a Curva ROC (ROC-AUC)

A **curva ROC** plota a Taxa de Verdadeiros Positivos contra a Taxa de Falsos Positivos, e a área sob essa curva é a **ROC-AUC**. No entanto, o denominador da Taxa de Falsos Positivos inclui o total de negativos reais — que em bases desbalanceadas é gigantesco. Isso faz com que a curva ROC pareça quase perfeita (ex: ROC-AUC de 0,9900), mascarando um número elevado de alarmes falsos.

A **curva Precision-Recall (PR)** plota a Precisão diretamente em função do Recall; a área sob ela é a **PR-AUC** (resumida pela *Average Precision*). Ao eliminar o volume total de verdadeiros negativos da equação, a curva PR expõe claramente a perda de precisão associada ao ganho de Recall, tornando-se o instrumento gráfico padrão para avaliação de fraudes.

> [!NOTE]
> **🔬 No projeto — dois exemplos que mostram o efeito:**
>
> 1. **Regressão Logística (validação):** a ROC-AUC é **0,9900**, mas a curva PR do mesmo modelo cai de forma acentuada quando o Recall ultrapassa ≈ 0,8 (veja os gráficos abaixo).
> 2. **Modelo final (teste):** os 3.544 falsos positivos equivalem a apenas ≈ **4,2%** dos 85.295 negativos reais, que é o valor que a curva ROC colocaria no eixo X (3.544 / 85.295). Mesmo assim, eles derrubam a precisão para **0,04**.

<table>
<tr>
<td align="center"><b>Curva ROC<br>(Regressão Logística, validação)</b><br><img src="images/roc_validacao_regressao_logistica.png" width="380" alt="Curva ROC da Regressão Logística na validação"></td>
<td align="center"><b>Curva Precision-Recall<br>(Regressão Logística, validação)</b><br><img src="images/pr_validacao_regressao_logistica.png" width="380" alt="Curva Precision-Recall da Regressão Logística na validação"></td>
</tr>
</table>

> [!IMPORTANT]
> **📚 Informação complementar:** no scikit-learn, `average_precision_score` resume a curva PR em um único número (aproxima a área sob ela). Em dados desbalanceados, o valor de referência de um classificador sem poder discriminativo é a própria taxa de fraude (≈ 0,0017), não 0,5 como na ROC-AUC.

### Calibração do Limiar de Decisão (*Decision Threshold*)

Os classificadores utilizam por padrão o limiar de probabilidade de 0,5. Contudo, ajustar esse limiar altera drasticamente o comportamento operacional:

*   **Redução do Limiar (ex: de 0,5 para 0,3)**: Aumenta a sensibilidade do modelo, elevando o **Recall** (mais fraudes são capturadas) ao custo de reduzir a **Precisão** (maior volume de falsos alarmes para a equipe de investigação).
*   **Elevação do Limiar (ex: de 0,5 para 0,7)**: Exige maior certeza do modelo para disparar o alerta, aumentando a **Precisão** e reduzindo o impacto na experiência do cliente, porém elevando o risco de Falsos Negativos.

> [!NOTE]
> **🔬 No projeto — efeito do limiar no XGBoost + SMOTE (validação):**
>
> | Métrica | Limiar 0,5 | Limiar 0,3 |
> |---|---:|---:|
> | Recall | 0,91 | **0,96** |
> | Precisão | 0,08 | 0,04 |
> | F1 (classe fraude) | 0,14 | 0,08 |
>
> Foram comparados apenas esses dois valores de limiar, sempre na validação; o teste não participou da escolha.

<div align="center">
<img src="images/pr_teste_xgboost_smote.png" width="460" alt="Curva Precision-Recall no teste, XGBoost + SMOTE">
<br><sub>Curva Precision-Recall no conjunto de teste (XGBoost + SMOTE). Average Precision: 0,7084.</sub>
</div>

---

## 6. Explicabilidade dos Modelos (XAI) com SHAP em Sistemas Financeiros

No setor bancário e de pagamentos, o cumprimento de normas regulatórias e de compliance exige que as decisões automatizadas de crédito e fraude ofereçam transparência e auditabilidade.

O método **SHAP (Shapley Additive exPlanations)** fundamenta-se na Teoria dos Jogos Cooperativos para calcular a contribuição individual de cada atributo preditivo no resultado final do modelo (no XGBoost, expresso em *log-odds* e convertível em probabilidade).

A decomposição é aditiva: o valor final da saída do modelo é o valor base mais a soma das contribuições de cada variável.

$$f(x) = E[f(X)] + \sum_{i} \phi_i$$

### Importância Global de Atributos

A análise global calcula a média dos valores absolutos dos SHAP values ($\text{média } |\text{SHAP}|$) em uma amostra do conjunto de validação, ordenando os fatores de maior influência:

*   **Variáveis Dominantes**: No projeto de referência, as variáveis anonimizadas de maior impacto global identificadas foram `V14` (média |SHAP| de 1,2588), `V4` (1,1833), `V12` (0,4399) e `V10` (0,4016).
*   **Análise de Magnitude (gráfico de barras, usado no projeto)**: o gráfico de barras da média |SHAP| mostra **o quanto** cada variável influencia as previsões, ordenando-as por impacto. Ele não indica a direção do efeito, porque usa valores absolutos.
*   **Análise de Magnitude e Direção (gráfico *beeswarm* ou *Summary Plot*, informação complementar)**: Permite identificar se valores extremamente baixos ou elevados de uma determinada variável aumentam a margem de risco da operação. Cada ponto é uma observação; a posição no eixo horizontal é o SHAP value (à direita, empurra a previsão para fraude; à esquerda, para legítima) e a cor representa o valor original da variável (azul para valores baixos, vermelho para valores altos).

> [!IMPORTANT]
> **📚 Informação complementar:** o gráfico *beeswarm* (`shap.plots.beeswarm`) **não foi gerado neste projeto**; está descrito aqui para completar o entendimento da leitura global dos SHAP values.
>
> Um exemplo de leitura de direção, em uma única observação: no waterfall do projeto, `V14` com valor padronizado muito baixo (−14,855) contribui com **+2,49** na direção de fraude. O beeswarm faz esse tipo de leitura para toda a amostra.

> [!NOTE]
> **🔬 No projeto:** a amostra global foram as **100 primeiras observações da validação**. Além das quatro variáveis acima, o top 5 inclui `V18` (0,3300), e o gráfico mostra ainda `V8`, `V17`, `V11` e `Time`. O XGBoost baseline também destaca `V14` com folga no gráfico de `feature_importances_`.

### Explicabilidade Local via Decomposição Waterfall

A explicabilidade local analisa individualmente uma transação específica rotulada como anômala. Por meio do gráfico *waterfall*, o sistema parte do valor base do modelo e adiciona ou subtrai os valores SHAP de cada variável até atingir o valor final da saída do modelo. No XGBoost, essa soma acontece em *log-odds*, e a conversão para probabilidade usa a função sigmoide (por exemplo, `0,9953`):

$$p = \frac{1}{1 + e^{-f(x)}}$$

Esse detalhamento viabiliza que analistas de risco compreendam exatamente quais parâmetros justificaram a interrupção de uma operação financeira em tempo real.

> [!NOTE]
> **🔬 No projeto — a transação explicada no waterfall (primeira fraude da validação):**
>
> | Etapa | Valor |
> |---|---:|
> | Valor base, $E[f(X)]$ (log-odds) | 0,001 |
> | Valor final, $f(x)$ (log-odds) | 5,352 |
> | Probabilidade: $\frac{1}{1 + e^{-5{,}352}}$ | **0,9953** |
>
> **Conversão passo a passo** (função sigmoide $\sigma(z)$):
>
> $$\sigma(5{,}352) = \frac{1}{1 + e^{-5{,}352}} = \frac{1}{1 + 0{,}004739} \approx 0{,}99528 \quad (99{,}53\%)$$
>
> **Verificação:** a soma das contribuições mostradas no gráfico é ≈ 5,36; somada ao valor base (0,001), resulta em um valor compatível com $f(x) = 5{,}352$ (diferenças de arredondamento). A probabilidade correspondente ao valor base é $\sigma(0{,}001) \approx 0{,}5$.
>
> Maiores contribuições positivas: `V14` (2,4857), `V10` (0,9655), `V17` (0,8387), `V4` (0,7481) e `V21` (0,2277).
>
> O valor base próximo de 0 (probabilidade ≈ 0,5) é coerente com um modelo treinado em dados balanceados pelo SMOTE, e não com a taxa real de fraude de 0,17%.

<table>
<tr>
<td align="center"><b>Resumo global (média |SHAP|)</b><br><img src="images/shap_resumo_global.png" width="420" alt="Gráfico de barras SHAP global"></td>
<td align="center"><b>Waterfall de uma fraude da validação</b><br><img src="images/shap_waterfall_fraude.png" width="420" alt="Gráfico waterfall SHAP de uma fraude"></td>
</tr>
</table>

> [!WARNING]
> As variáveis `V1` a `V28` são anonimizadas, então seus nomes não permitem atribuir uma interpretação de negócio direta. SHAP descreve contribuições para a saída do modelo, **não relações causais**.

---

## 7. Da Teoria à Prática: O Pipeline de Referência do Repositório

O repositório de referência aplica de forma integrada os conceitos discutidos nesta base de conhecimento sobre a base de cartões de crédito `creditcard.csv` (composta por 284.807 transações e 31 variáveis preditoras).

> [!NOTE]
> **🔬 Sobre as 31 variáveis preditoras:** são 30 colunas originais (`Time`, `V1` a `V28` e `Amount`) mais a variável criada `Amount_log`. A coluna `Class` é o alvo.

### Resultados Obtidos na Etapa de Validação (Limiar de Decisão 0,3)

A avaliação dos modelos conduzida na partição de validação (39.873 transações, contendo 69 fraudes reais) produziu os seguintes resultados orientadores:

| Modelo Avaliado | Pipeline e Amostragem | Recall (%) | Precisão (%) | F1-Score (%) | Total de Alertas | Fraudes Capturadas (de 69) | Falsos Positivos |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **XGBoost + SMOTE** | ImbPipeline com StandardScaler e SMOTE | **95,65%** | **4,00%** | **7,69%** | **1.648** | **66** | **1.582** |
| Balanced Random Forest | Reamostragem em Bootstrap | 95,65% | 2,98% | 5,77% | 2.217 | 66 | 2.151 |
| XGBoost + Undersampling | ImbPipeline com RandomUnderSampler | 95,65% | 2,68% | 5,22% | 2.460 | 66 | 2.394 |
| HistGradientBoosting | Class Weight (`balanced`) | 88,41% | 23,55% | 37,20% | 259 | 61 | 198 |
| XGBoost Baseline | `scale_pos_weight=10` | 85,51% | 96,72% | 90,77% | 61 | 59 | 2 |
| Random Forest (Pipeline) | Pipeline com `class_weight="balanced"` | 85,51% | 54,13% | 66,29% | 109 | 59 | 50 |
| Regressão Logística | Pipeline com StandardScaler | 71,01% | 89,09% | 79,03% | 55 | 49 | 6 |

> [!NOTE]
> **🔬 Hiperparâmetros do XGBoost + SMOTE.** O `GridSearchCV` avaliou **24 combinações** (3 × 2 × 2 × 2) em validação cruzada de 3 *folds*, selecionando pelo **recall**.
>
> | Hiperparâmetro | Valores testados | Melhor valor |
> |---|---|---:|
> | `max_depth` | 3, 5, 7 | 3 |
> | `n_estimators` | 50, 100 | 100 |
> | `learning_rate` | 0.05, 0.1 | 0.05 |
> | `min_child_weight` | 1, 3 | 1 |
>
> Recall médio da busca: **0,8945**.

### Escolha do Modelo e Avaliação no Conjunto de Teste

1.  **Justificativa de Seleção**: O modelo **XGBoost combinado com SMOTE** e limiar `0,3` foi selecionado porque alcançou o Recall máximo (**95,65%**) gerando o menor volume de alertas (1.648) entre os modelos empatados na liderança de captura.
2.  **Desempenho no Teste Final (85.443 transações, 148 fraudes reais)**:
    *   **Recall**: **0,89** (detectou 131 das 148 fraudes no conjunto de teste).
    *   **Precisão**: **0,04** (gerou 3.544 falsos positivos para 131 fraudes capturadas).
    *   **F1-Score**: **0,07**.
    *   **PR-AUC (Average Precision)**: **0,7084**.
3.  **Trade-off Operacional**: A solução aceita uma taxa de falsos alarmes de aproximadamente **4,2%** das transações legítimas para garantir a contenção de **89%** dos eventos de fraude.

> [!IMPORTANT]
> **📚 Informação complementar — alternativas conforme a prioridade operacional.** O critério adotado foi o Recall. Se a prioridade fosse reduzir o volume de alertas, a tabela de validação mostra outros pontos de equilíbrio:
>
> | Prioridade | Modelo | Resultado na validação |
> |---|---|---|
> | Máxima captura de fraudes | XGBoost + SMOTE | 66 de 69 fraudes, 1.648 alertas |
> | Equilíbrio entre captura e alertas | HistGradientBoosting | 61 de 69 fraudes, 259 alertas |
> | Mínimo de alertas | XGBoost Baseline | 59 de 69 fraudes, 61 alertas (2 falsos positivos) |

<div align="center">
<img src="images/importancia_variaveis_xgboost_baseline.png" width="420" alt="Importância das variáveis no XGBoost baseline">
<br><sub>Importância das variáveis no XGBoost baseline (eixo x: índice da coluna; 14 corresponde a <code>V14</code>).</sub>
</div>

> [!WARNING]
> **Limitações do projeto (para leitura crítica dos resultados):**
> - **Precisão baixa no modelo final:** 0,04 no teste, o que gera alto volume de falsos positivos.
> - **Limiar escolhido entre dois valores:** foram comparados apenas 0,5 e 0,3, sem varredura da curva Precision-Recall; o mesmo limiar numérico para todos os modelos não implica o mesmo volume de alertas, porque as probabilidades podem estar calibradas de formas diferentes.
> - **SMOTE vs. undersampling:** usam os hiperparâmetros escolhidos na busca com SMOTE, portanto não é uma otimização independente de cada estratégia.
> - **Teste só para o modelo final:** as comparações entre modelos são todas de validação.
> - **Poucas fraudes na validação:** com 69 fraudes, uma fraude a mais ou a menos altera o Recall em cerca de 1,4 ponto percentual (no teste, com 148, cerca de 0,7).
> - **Divisão aleatória e `Time` como preditora:** não há validação cronológica.
> - **SHAP em amostra pequena:** 100 observações, com poucas fraudes esperadas, e variáveis anonimizadas.

### Recomendações e Próximos Passos para Produção

Para a evolução contínua da arquitetura do repositório, recomendam-se as seguintes melhorias técnicas:

> [!IMPORTANT]
> **📚 Informação complementar:** as três recomendações abaixo **não foram implementadas no projeto**. A primeira depende de uma base com identificador de conta/cartão, que o `creditcard.csv` não possui.

*   **Engenharia de Recursos Sequenciais por Cliente**: A inclusão de identificadores anonimizados de conta/cartão permitirá a criação de variáveis temporais com janelas móveis (ex: contagem e soma de valores transacionados nas últimas 1, 6 e 24 horas), o que amplia substancialmente a precisão sem degradar o Recall.
*   **Otimização de Limiares Específicos por Modelo**: Realizar a varredura contínua da curva Precision-Recall (PR) individualmente para cada algoritmo, permitindo uma comparação justa entre modelos em pontos de sensibilidade equivalentes.
*   **Implementação de Monitoramento de Drift (Data Drift e Concept Drift)**: Implementar testes estatísticos de distribuição (como a estatística Kolmogorov-Smirnov) para monitorar alterações na distribuição das variáveis de entrada (*data drift*) e acionar rotinas de retreinamento automatizado do pipeline. O *concept drift*, que é a mudança na relação entre as variáveis e a fraude (por exemplo, novos golpes), é acompanhado pelo desempenho do modelo ao longo do tempo (Recall e Precisão com rótulos confirmados, como os *chargebacks*, que chegam com atraso).

> [!IMPORTANT]
> **📚 Informação complementar — como o drift é monitorado na prática:**
>
> | Tipo | O que muda | Como detectar |
> |---|---|---|
> | *Data drift* | A distribuição das variáveis de entrada $P(X)$ em produção diverge da do treino | Teste Kolmogorov-Smirnov (KS), PSI (*Population Stability Index*) |
> | *Concept drift* | A relação entre as variáveis e a fraude, $P(y \mid X)$, muda (novos golpes) | Queda de Recall/Precisão ao longo do tempo, medida com rótulos confirmados |

---

## 8. Glossário

| Termo | Definição |
|---|---|
| **Acurácia** | Proporção total de acertos. Enganosa quando uma classe domina os dados |
| **Alerta** | Transação que o modelo marca como possível fraude (VP + FP) |
| **Average Precision** | Resumo da curva Precision-Recall em um único número (aproxima a PR-AUC) |
| **Baseline** | Modelo simples usado como ponto de comparação |
| **Chargeback** | Contestação de uma compra pelo titular do cartão, que gera estorno e prejuízo |
| **Concept drift** | Mudança na relação entre as variáveis e o alvo ao longo do tempo |
| **Data drift** | Mudança na distribuição das variáveis de entrada em relação ao treino |
| **Data leakage** | Vazamento de informação de validação/teste para o treino, que infla as métricas |
| **Divisão temporal** | Separação em que o treino usa períodos anteriores e o teste, períodos posteriores (*Temporal Train-Test Split*) |
| **Ensemble** | Combinação de vários modelos (ex.: *bagging* e *boosting*) |
| **F1-Score** | Média harmônica entre Precisão e Recall |
| **Fold** | Cada partição usada na validação cruzada |
| **Limiar (*threshold*)** | Probabilidade mínima para classificar uma transação como fraude |
| **Log-odds** | Logaritmo da razão de chances; escala bruta da saída do XGBoost, convertida em probabilidade pela sigmoide |
| **Pipeline** | Sequência encadeada de etapas (pré-processamento, amostragem, modelo) ajustada junta |
| **PR-AUC / ROC-AUC** | Áreas sob a curva Precision-Recall / sob a curva ROC |
| **PSI** | *Population Stability Index*: medida de estabilidade de distribuição, comum em monitoramento de modelos |
| **Precisão** | Das transações marcadas como fraude, quantas realmente eram |
| **Recall** | Das fraudes reais, quantas o modelo capturou |
| **RobustScaler** | Escalonador que usa mediana e intervalo interquartil, menos sensível a *outliers* que o `StandardScaler` |
| **SHAP** | Método que atribui a cada variável sua contribuição para a previsão |
| **Sigmoide** | Função que converte log-odds em probabilidade entre 0 e 1 |
| **SMOTE** | Oversampling que cria exemplos sintéticos da classe minoritária por interpolação |
| **Estratificação** | Divisão que preserva a proporção das classes em cada partição |

---

## 9. Perguntas Frequentes (FAQ)

<details>
<summary><b>Por que o modelo final tem precisão de apenas 0,04 e ainda assim é considerado bom?</b></summary>

Porque o critério adotado foi o Recall: o modelo captura 131 de 148 fraudes. A precisão baixa é o custo operacional (3.544 falsos positivos para análise). Se esse custo for alto demais para o negócio, o limiar pode ser elevado ou outro modelo escolhido (veja as alternativas na Seção 7).

</details>

<details>
<summary><b>Por que não avaliar tudo no conjunto de teste?</b></summary>

O teste deve simular dados nunca vistos. Se for usado para escolher modelo ou limiar, deixa de ser imparcial. No projeto, a validação orienta todas as escolhas e o teste é usado uma única vez, no modelo final.

</details>

<details>
<summary><b>Por que usar SMOTE só no treino?</b></summary>

Porque as amostras sintéticas não existem no mundo real. Se aparecessem na validação ou no teste, as métricas seriam artificialmente otimistas. Dentro de cada *fold*, o SMOTE só atua nos dados de treino daquele *fold*.

</details>

<details>
<summary><b>Se as variáveis são anonimizadas, o SHAP ainda serve?</b></summary>

Sim, para mostrar quais variáveis pesam mais na decisão e auditar transações individuais. O que não é possível é atribuir um significado de negócio ao nome da variável (`V14`, por exemplo) nem concluir causalidade.

</details>

<details>
<summary><b>Por que não usar Isolation Forest ou Autoencoders?</b></summary>

Essas técnicas são indicadas quando faltam rótulos confiáveis. Como a base tem o rótulo `Class`, o aprendizado supervisionado aproveita melhor a informação disponível. Elas continuam úteis para detectar novos tipos de fraude ainda não catalogados.

</details>

<details>
<summary><b>O que fazer se o volume de alertas for inviável para a equipe de análise?</b></summary>

Elevar o limiar, escolher um modelo mais preciso (como o HistGradientBoosting ou o XGBoost baseline na validação) ou combinar o modelo com regras para priorizar a fila de análise. A decisão depende da razão entre o custo de uma fraude e o custo de um alerta (veja o exemplo da Seção 5).

</details>

---

## 10. Referências para Aprofundamento

> [!IMPORTANT]
> **📚 Informação complementar:** referências adicionadas para quem quer se aprofundar. Não constavam na versão anterior deste documento.

**Artigos originais**

- Chawla, N. V.; Bowyer, K. W.; Hall, L. O.; Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* Journal of Artificial Intelligence Research, 16, 321–357.
- Liu, F. T.; Ting, K. M.; Zhou, Z.-H. (2008). *Isolation Forest.* IEEE International Conference on Data Mining (ICDM).
- Schölkopf, B. et al. (2001). *Estimating the Support of a High-Dimensional Distribution.* Neural Computation, 13(7). (One-Class SVM)
- Breunig, M. M. et al. (2000). *LOF: Identifying Density-Based Local Outliers.* ACM SIGMOD.
- Chen, T.; Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* ACM KDD.
- Lundberg, S. M.; Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* Advances in Neural Information Processing Systems (NeurIPS).
- Saito, T.; Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLOS ONE, 10(7).
- Dal Pozzolo, A. et al. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE Symposium Series on Computational Intelligence. (artigo associado à base de cartões de crédito)

**Documentação oficial**

- [scikit-learn](https://scikit-learn.org)
- [imbalanced-learn](https://imbalanced-learn.org)
- [XGBoost](https://xgboost.readthedocs.io)
- [SHAP](https://shap.readthedocs.io)
