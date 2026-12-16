# Detecção de anomalias em transações com Python

Projeto criado pela DIO e instruído pela especialista Isadora Ferrão no curso **Santander - Dados com Python e IA**. A análise completa está no notebook [`deteccao_fraude.ipynb`](./deteccao_fraude.ipynb).

## Problema

O objetivo é identificar transações fraudulentas (`Class = 1`) em uma base de cartões de crédito. Fraudes representam aproximadamente **0,17%** dos registros, então a classe legítima domina os dados. Nesse cenário, um classificador que marque todas as transações como legítimas teria acurácia alta, mas não detectaria fraude alguma.

Por isso, a comparação prioriza as métricas da classe fraude:

- **Recall:** proporção das fraudes reais detectadas;
- **Precisão:** proporção dos alertas que realmente são fraudes;
- **F1:** equilíbrio entre precisão e recall.

Recall alto é importante para não deixar fraudes passar, mas pode produzir muitos falsos alertas. A precisão, o F1 e a quantidade de alertas ajudam a avaliar esse custo.

## Preparação dos dados

- A base é carregada com pandas e o valor da transação é transformado com `np.log1p` (`Amount_log`).
- Os dados são divididos de forma estratificada em treino, validação e teste: **56% / 14% / 30%**, com `random_state=42`.
- O `StandardScaler` é ajustado dentro dos pipelines, após a divisão, evitando que estatísticas do conjunto de teste influenciem o treino.
- O SMOTE é aplicado somente aos dados de treino de cada fold da validação cruzada. O undersampling também é ajustado somente no treino.
- A validação orienta a comparação dos modelos e a escolha do limiar. O conjunto de teste fica reservado à avaliação final.

## Comparação dos modelos

Resultados na **validação**, com limiar de decisão **0,3** para todos os modelos. As métricas são percentuais e referem-se à classe fraude.

| Modelo | Recall | Precisão | F1 |
|---|---:|---:|---:|
| XGBoost + SMOTE | 95,65% | 4,00% | 7,69% |
| Balanced Random Forest | 95,65% | 2,98% | 5,77% |
| XGBoost + undersampling | 95,65% | 2,68% | 5,22% |
| HistGradientBoosting | 88,41% | 23,55% | 37,20% |
| XGBoost (baseline) | 85,51% | 96,72% | 90,77% |
| Random Forest (Pipeline) | 85,51% | 54,13% | 66,29% |
| Regressão Logística | 71,01% | 89,09% | 79,03% |

SMOTE, Balanced Random Forest e undersampling empataram no maior recall, mas o XGBoost com SMOTE produziu menos alertas entre esses três: **1.648**, contra 2.217 e 2.460, respectivamente. O HistGradientBoosting teve recall menor, porém precisão maior (**23,55%**) e **259** alertas. A escolha depende do equilíbrio desejado entre fraudes detectadas e volume de alertas para análise.

O `GridSearchCV` avaliou **24 combinações** em validação cruzada de 3 folds, selecionando pelo recall. A melhor configuração foi `learning_rate=0.05`, `max_depth=3`, `min_child_weight=1` e `n_estimators=100`; o recall médio da busca foi **0,8945**.

Os resultados da tabela usam o mesmo limiar numérico, mas as probabilidades dos modelos não são necessariamente calibradas da mesma forma. Portanto, o limiar comum facilita a comparação inicial, mas não representa necessariamente o mesmo volume operacional de alertas para todos — veja também precisão e F1.

## Limiar de decisão e resultado no teste

O limiar **0,3** foi escolhido após comparar os resultados na validação, não no teste. Para o XGBoost com SMOTE, reduzir o limiar de 0,5 para 0,3 na validação elevou o recall de **0,91** para **0,96**; a precisão caiu de **0,08** para **0,04**, e o F1 da classe fraude de **0,14** para **0,08**.

Com o limiar 0,3, a avaliação final do conjunto de teste obteve:

- **Recall:** 0,89
- **Precisão:** 0,04
- **F1:** 0,07
- **Average Precision (PR-AUC):** 0,7084
- **Matriz de confusão:** `[[81751, 3544], [17, 131]]` (linhas: classe real; colunas: classe prevista)

O modelo detectou 131 das 148 fraudes no teste, mas gerou muitos falsos positivos. A acurácia isolada esconderia esse trade-off.

## O que o SHAP mostrou

O resumo global foi calculado em 100 observações de validação. As maiores médias de valor absoluto SHAP foram para `V14` (1,2588), `V4` (1,1833), `V12` (0,4399), `V10` (0,4016) e `V18` (0,3300). São variáveis anonimizadas da base; portanto, seus nomes não permitem atribuir uma interpretação de negócio direta.

O gráfico waterfall explica uma observação fraudulenta da validação, cuja probabilidade prevista foi **0,9953**. Nessa observação, as maiores contribuições locais positivas foram `V14` (2,4857), `V10` (0,9655), `V17` (0,8387), `V4` (0,7481) e `V21` (0,2277). SHAP descreve contribuições para a saída do modelo, não relações causais.

## Mudanças em relação às recomendações da Expert

Com base na lista de recomendações apresentada para o projeto:

- Foram comparados oversampling com SMOTE e undersampling com `RandomUnderSampler`, usando recall e precisão na validação.
- O Random Forest foi colocado em um `Pipeline` e avaliado com limiar 0,3.
- A busca de hiperparâmetros foi ampliada para 24 combinações e selecionada pelo recall.
- Foram adicionados Balanced Random Forest e HistGradientBoosting à comparação consolidada de recall, precisão e F1.
- A preparação foi organizada para separar treino, validação e teste, manter o scaler dentro dos pipelines e não usar o teste para escolher o modelo ou o limiar.
- **Features sequenciais por cartão/cliente não foram criadas:** esta base não contém identificador de cartão ou conta. `Time` sozinho não permite agrupar transações da mesma pessoa. Para implementar essas variáveis sem misturar clientes ou usar informação futura, é necessária uma base com identificador anonimizado e timestamp; a avaliação deve então respeitar a ordem temporal.

## Histórico da conversa e decisões

Este README também consolida o histórico do trabalho realizado no notebook; é um resumo organizado, não uma transcrição literal das mensagens.

1. **Revisão do Random Forest:** a conversa começou com a dúvida sobre o trecho de treino e previsão. A recomendação foi acompanhar `fit` e `predict` de métricas da classe fraude, em vez de avaliar somente pela acurácia.
2. **Auditoria do notebook:** foram encontrados riscos de vazamento: scaler ajustado antes da divisão, SMOTE aplicado à base completa e limiar 0,30 aplicado às probabilidades da Regressão Logística em vez das do XGBoost. O fluxo foi reorganizado em treino, validação e teste estratificados; transformações e amostragem passaram a ocorrer somente no treino.
3. **Organização das etapas:** o notebook passou a seguir exploração dos dados, preparação, modelos baseline, avaliação, ajuste de limiar e hiperparâmetros e explicabilidade com SHAP.
4. **Recomendações adicionais:** SMOTE e undersampling foram comparados; o Random Forest foi colocado em um Pipeline com limiar; a busca do GridSearchCV foi ampliada; e modelos adicionais foram avaliados pelas métricas da classe fraude.
5. **Features temporais:** a sugestão de criar sequências por cliente foi mantida como pendência documentada, porque os dados não têm identificador de cartão ou conta. Criá-las usando somente `Time` misturaria transações de pessoas diferentes.
6. **Documentação:** as conclusões foram atualizadas com os resultados da validação e do teste, e este README reúne a descrição do projeto e o registro consolidado das decisões.

## Como reproduzir

Abra e execute [`deteccao_fraude.ipynb`](./deteccao_fraude.ipynb) em ordem. O notebook carrega a base pelo URL definido nele e utiliza pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, SHAP e Matplotlib.
