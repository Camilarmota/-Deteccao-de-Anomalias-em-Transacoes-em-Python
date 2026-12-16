# Registro consolidado — detecção de fraudes

Este documento reúne as solicitações, decisões e resultados discutidos durante o trabalho no projeto de detecção de fraudes. É um registro organizado do histórico, não uma transcrição literal de cada mensagem.

## Objetivo do projeto

Analisar transações de cartão de crédito e treinar classificadores para detectar fraudes (`Class = 1`). Como apenas cerca de **0,17%** das transações são fraudes, a acurácia isolada não representa bem a capacidade de detecção. As métricas mais úteis para comparar as alternativas são recall, precisão e F1 da classe fraude.

## Histórico do trabalho

### 1. Revisão do Random Forest e do notebook

A conversa começou com a revisão de um trecho que treinava um `RandomForestClassifier`. A principal recomendação foi não parar em `fit` e `predict`: em um problema tão desbalanceado, é preciso avaliar o relatório de classificação e observar principalmente as métricas da classe fraude.

Na revisão do notebook, também foram identificados problemas no fluxo de preparação:

- O `StandardScaler` não deveria ser ajustado antes da divisão treino/teste.
- O SMOTE não deveria ser aplicado à base toda; o conjunto reamostrado nem era usado nos modelos mostrados.
- O limiar 0,30 estava ligado às probabilidades da Regressão Logística, não às do XGBoost.
- O conjunto de teste não deveria ser usado para selecionar modelo ou limiar.

O fluxo foi reorganizado para usar treino, validação e teste estratificados. O scaler e o SMOTE passaram a ser aplicados dentro de pipelines, e a validação passou a orientar a seleção, deixando o teste para a avaliação final.

### 2. Etapas do notebook

O notebook foi organizado para cobrir as etapas de exploração, preparação, treinamento, avaliação, ajuste e explicabilidade:

1. Carregar os dados com pandas e verificar a proporção de fraudes.
2. Criar `Amount_log` com `np.log1p` e separar os dados com estratificação.
3. Treinar Regressão Logística, Random Forest e XGBoost.
4. Avaliar com relatório de classificação e métricas apropriadas para desbalanceamento, incluindo curvas ROC e Precision-Recall.
5. Usar pipelines, comparar limiares e ampliar o `GridSearchCV`, escolhendo hiperparâmetros pelo recall.
6. Examinar importância de variáveis e explicações locais/globais com SHAP.

### 3. Amostragem, busca e comparação de modelos

Foi feita a comparação entre oversampling com SMOTE e undersampling com `RandomUnderSampler`, usando o mesmo XGBoost, os mesmos hiperparâmetros escolhidos pela busca com SMOTE e o limiar 0,3. O recall final na validação foi **95,65%** para os dois métodos; a precisão foi **4,00%** para SMOTE e **2,68%** para undersampling.

A busca do `GridSearchCV` foi ampliada para **24 combinações**, com validação cruzada de 3 folds e `scoring="recall"`. Os melhores parâmetros foram:

- `learning_rate=0.05`
- `max_depth=3`
- `min_child_weight=1`
- `n_estimators=100`

O recall médio informado pela validação cruzada foi **0,8945**.

Também foram acrescentados **Balanced Random Forest** e **HistGradientBoosting**. O Random Forest passou a ser treinado dentro de um `Pipeline` e suas probabilidades são avaliadas com limiar 0,3.

## Preparação e avaliação

- `Amount_log` é criado com `np.log1p`.
- A divisão estratificada corresponde a 56% treino, 14% validação e 30% teste, com `random_state=42`.
- O scaler é ajustado dentro dos pipelines.
- O SMOTE é aplicado somente aos dados de treino de cada fold da validação cruzada.
- O undersampling também é ajustado somente nos dados de treino.
- O limiar de decisão é comparado na validação; o teste permanece reservado para a avaliação final.

## Comparação consolidada

A tabela abaixo apresenta as métricas da **classe fraude**, na **validação** e com limiar **0,3** para todos os modelos. Os valores são percentuais.

| Modelo | Recall | Precisão | F1 |
|---|---:|---:|---:|
| XGBoost + SMOTE | 95,65% | 4,00% | 7,69% |
| Balanced Random Forest | 95,65% | 2,98% | 5,77% |
| XGBoost + undersampling | 95,65% | 2,68% | 5,22% |
| HistGradientBoosting | 88,41% | 23,55% | 37,20% |
| XGBoost (baseline) | 85,51% | 96,72% | 90,77% |
| Random Forest (Pipeline) | 85,51% | 54,13% | 66,29% |
| Regressão Logística | 71,01% | 89,09% | 79,03% |

O XGBoost com SMOTE, o Balanced Random Forest e o XGBoost com undersampling empataram no maior recall. Entre esses três, SMOTE produziu menos alertas (**1.648**, contra 2.217 e 2.460) e teve a melhor precisão. O HistGradientBoosting teve recall menor, mas precisão maior (**23,55%**) e **259** alertas.

O limiar numérico de 0,3 é igual para todos nesta comparação, mas as probabilidades dos modelos não são necessariamente calibradas da mesma maneira. Portanto, recall, precisão e volume de alertas devem ser considerados em conjunto.

## Limiar escolhido e resultado final no teste

O limiar **0,3** foi escolhido após comparação na validação. Para o XGBoost com SMOTE:

- Na validação, reduzir o limiar de 0,5 para 0,3 elevou o recall de **0,91** para **0,96**.
- Nesse mesmo ajuste, a precisão caiu de **0,08** para **0,04**, e o F1 de fraude passou de **0,14** para **0,08**.
- No teste, com limiar 0,3, foram obtidos precisão **0,04**, recall **0,89**, F1 **0,07** e Average Precision (PR-AUC) **0,7084**.
- A matriz de confusão no teste foi `[[81751, 3544], [17, 131]]` (linhas: classe real; colunas: classe prevista).

O modelo detectou 131 das 148 fraudes no teste, mas gerou muitos falsos positivos. A escolha de um limiar de maior recall tem, portanto, um custo operacional que precisa ser considerado.

## Explicabilidade com SHAP

O resumo global foi calculado em 100 observações de validação. As maiores médias de valor absoluto SHAP foram:

| Variável | Média de \|SHAP\| |
|---|---:|
| V14 | 1,2588 |
| V4 | 1,1833 |
| V12 | 0,4399 |
| V10 | 0,4016 |
| V18 | 0,3300 |

Para uma observação fraudulenta da validação, a probabilidade prevista foi **0,9953**. As maiores contribuições locais positivas foram `V14` (2,4857), `V10` (0,9655), `V17` (0,8387), `V4` (0,7481) e `V21` (0,2277). As variáveis `V1`–`V28` são anonimizadas; SHAP descreve contribuições para a saída do modelo, não relações causais nem significados de negócio conhecidos.

## Comparação com as recomendações da Expert

Com base na lista de recomendações apresentada na conversa:

- **Undersampling e oversampling:** implementados e comparados por recall e precisão.
- **Random Forest em Pipeline com ajuste de limiar:** implementado; avaliação pela probabilidade com limiar 0,3.
- **Busca de hiperparâmetros ampliada:** implementada com 24 combinações e seleção por recall.
- **Outros modelos:** implementados e comparados por recall, precisão e F1.
- **Variáveis sequenciais por cartão/cliente:** não implementadas. A base não contém identificador de cartão ou conta; `Time` sozinho não permite agrupar transações da mesma pessoa. Para fazer essa etapa com segurança, é necessária uma base com identificador anonimizado e timestamp. As variáveis devem usar apenas eventos passados e a avaliação deve respeitar a ordem temporal.

## Arquivos do projeto

- [Notebook de análise](./deteccao_fraude.ipynb)
- [README do projeto](./README.md)
